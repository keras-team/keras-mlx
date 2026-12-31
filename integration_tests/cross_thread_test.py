"""Tests arrays that cross threads, as in data pipeline workers."""

import sys
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
import pytest
from absl.testing import parameterized

import keras
from keras.src import testing
from keras.src.utils.module_utils import grain

# Asymmetric, so a flipped image differs from the original.
X = np.random.default_rng(0).random((16, 4, 4, 3), "float32")
Y = np.ones((16, 1), "float32")


def _model():
    model = keras.Sequential(
        [
            keras.Input((4, 4, 3)),
            keras.layers.Flatten(),
            keras.layers.Dense(1),
        ]
    )
    model.compile("sgd", "mse")
    return model


class _Dataset(keras.utils.PyDataset):
    def __init__(self, fn):
        super().__init__(workers=2)
        self.fn = fn

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return self.fn(X[i * 4 : (i + 1) * 4]), Y[i * 4 : (i + 1) * 4]


def _grain_dataset(fn):
    # Grain runs the map on its prefetch threads.
    return (
        grain.MapDataset.source(list(range(16)))
        .map(lambda i: (fn(X[i]), Y[i]))
        .to_iter_dataset(grain.ReadOptions(num_threads=4))
        .batch(4)
    )


def _flip_to_numpy(calls):
    flip = keras.layers.RandomFlip(seed=1)

    def fn(x):
        output = keras.ops.convert_to_numpy(flip(x))
        calls.append((x, output))
        return output

    return flip, fn


class CrossThreadTest(testing.TestCase):
    def assertFlips(self, calls):
        # Each call flips each image or leaves it.
        flips = set()
        for x, output in calls:
            axes = (-3, -2, -1)
            flipped = np.all(output == np.flip(x, axis=(-3, -2)), axis=axes)
            self.assertTrue(np.all(flipped | np.all(output == x, axis=axes)))
            flips.add(tuple(np.ravel(flipped)))
        self.assertGreater(len(flips), 1)

    @parameterized.named_parameters(("workers_only", 0), ("main_first", 1))
    def test_random_layer_in_workers(self, main_draws):
        calls = []
        flip, fn = _flip_to_numpy(calls)
        for _ in range(main_draws):
            # A preview of the data draws a seed on this thread first.
            flip(X[:1])
        _model().fit(_Dataset(fn), epochs=2, verbose=0)
        self.assertFlips(calls)
        self.assertAllEqual(flip.generator.state, [1, len(calls) + main_draws])

    @pytest.mark.skipif(not grain.available, reason="Needs grain.")
    def test_random_layer_in_grain_map(self):
        calls = []
        _, fn = _flip_to_numpy(calls)
        # Keras runs the layer on the CPU here, and overlapping device scopes
        # can leave that as the default for the process.
        self.addCleanup(mx.set_default_device, mx.default_device())
        _model().fit(_grain_dataset(fn), epochs=2, verbose=0)
        self.assertFlips(calls)

    def test_threads_share_a_seed_generator(self):
        # Switch threads often, so draws overlap without the lock.
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(1e-6)
        seed_generator = keras.random.SeedGenerator(1)

        def draw(_):
            x = keras.random.uniform((2,), seed=seed_generator)
            return tuple(keras.ops.convert_to_numpy(x))

        with ThreadPoolExecutor(8) as executor:
            samples = list(executor.map(draw, range(200)))
        self.assertLen(set(samples), 200)
        self.assertAllEqual(seed_generator.state, [1, 200])

    def test_draw_after_the_drawing_thread_exits(self):
        seed_generator = keras.random.SeedGenerator(1)

        def draw():
            return keras.random.uniform((2,), seed=seed_generator)

        for _ in range(10):
            with ThreadPoolExecutor(1) as executor:
                executor.submit(draw).result()
            draw()
        self.assertAllEqual(seed_generator.state, [1, 20])

    def test_traced_draws(self):
        # The trainer traces its step in a StatelessScope.
        seed_generator = keras.random.SeedGenerator(5)

        def draw(state):
            mapping = [(seed_generator.state, state)]
            with keras.StatelessScope(state_mapping=mapping) as scope:
                keras.random.uniform((1,), seed=seed_generator)
            return scope.get_current_value(seed_generator.state)

        state = mx.array([5, 0], dtype=mx.uint32)
        self.assertAllEqual(mx.compile(draw)(state), [5, 1])
        states = mx.vmap(draw)(mx.array([[5, 0], [5, 7]], dtype=mx.uint32))
        self.assertAllEqual(states, [[5, 1], [5, 8]])

        # vectorized_map runs mx.vmap outside a scope, which can evaluate
        # an untraced state.
        x = keras.ops.vectorized_map(
            lambda x: x * keras.random.uniform((2,), seed=seed_generator),
            np.ones((3, 2), "float32"),
        )
        self.assertEqual(x.shape, (3, 2))
        self.assertAllEqual(seed_generator.state, [5, 1])
        keras.random.uniform((1,), seed=seed_generator)
        self.assertAllEqual(seed_generator.state, [5, 2])

    def test_draw_from_a_traced_state(self):
        seed_generator = keras.random.SeedGenerator(5)

        def draw(state):
            seed_generator.state.assign(state)
            return keras.random.uniform((2,), seed=seed_generator)

        states = mx.array([[1, 0], [2, 0]], dtype=mx.uint32)
        samples = mx.vmap(draw)(states)
        for state, sample in zip(states, samples):
            self.assertAllClose(sample, draw(state))
