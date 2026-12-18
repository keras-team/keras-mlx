"""Tests arrays that cross threads, as in data pipeline workers."""

import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from absl.testing import parameterized

import keras
from keras.src import testing
from keras.src.utils.module_utils import grain
from keras_mlx.src import random as mlx_random

# Asymmetric, so a flipped image differs from the original.
X = np.random.default_rng(0).random((16, 4, 4, 3), "float32")
Y = np.ones((16, 1), "float32")


def _run_in_thread(fn):
    with ThreadPoolExecutor(1) as executor:
        return executor.submit(fn).result()


def _model(*layers):
    model = keras.Sequential(
        [
            keras.Input((4, 4, 3)),
            *layers,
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


class _PausingSeedGenerator(keras.random.SeedGenerator):
    # The first draw in a worker waits after it assigns the new state.
    def __init__(self):
        super().__init__(1)
        self.paused = threading.Event()
        self.resume = threading.Event()

    def next(self, ordered=True):
        seed = super().next(ordered)
        in_worker = threading.current_thread() is not threading.main_thread()
        if in_worker and not self.paused.is_set():
            self.paused.set()
            self.resume.wait(timeout=10)
        return seed


class _ResumingLock:
    # Resumes the paused draw once another thread waits for the lock.
    def __init__(self, resume):
        self.lock = threading.Lock()
        self.resume = resume

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.resume.set()
            self.lock.acquire()

    def __exit__(self, *args):
        self.lock.release()


class _Noise(keras.layers.Layer):
    def __init__(self, seed_generator):
        super().__init__()
        self.seed_generator = seed_generator

    def call(self, x):
        shape = keras.ops.shape(x)
        return x + keras.random.uniform(shape, seed=self.seed_generator)


class _DrawsOnceTrainingStarts(_Dataset):
    # Only the first batch draws, later ones would find the state held by fit.
    def __init__(self, fn):
        super().__init__(fn)
        self.training = threading.Event()

    def __getitem__(self, i):
        if self.training.is_set() and i == 0:
            return super().__getitem__(i)
        return X[i * 4 : (i + 1) * 4], Y[i * 4 : (i + 1) * 4]


class _DrawsAfterFirstStep(_Dataset):
    def __init__(self, fn):
        super().__init__(fn)
        self.training = threading.Event()
        self.stepped = threading.Event()

    def __getitem__(self, i):
        if i > 0 and self.training.is_set():
            self.stepped.wait(timeout=10)
        return super().__getitem__(i)


class CrossThreadTest(testing.TestCase):
    def assertFlips(self, flip, calls, other_draws=0):
        # Each call draws one seed and flips each image or leaves it.
        flips = set()
        for x, output in calls:
            axes = (-3, -2, -1)
            flipped = np.all(output == np.flip(x, axis=(-3, -2)), axis=axes)
            self.assertTrue(np.all(flipped | np.all(output == x, axis=axes)))
            flips.add(tuple(np.ravel(flipped)))
        self.assertGreater(len(flips), 1)
        self.assertAllEqual(flip.generator.state, [1, len(calls) + other_draws])

    def test_random_layer_in_workers(self):
        calls = []
        flip, fn = _flip_to_numpy(calls)
        _model().fit(_Dataset(fn), epochs=2, verbose=0)
        self.assertFlips(flip, calls)

    def test_random_layer_on_main_then_in_workers(self):
        calls = []
        flip, fn = _flip_to_numpy(calls)
        # A preview of the data draws a seed on this thread first.
        flip(X[:1])
        _model().fit(_Dataset(fn), epochs=2, verbose=0)
        self.assertFlips(flip, calls, other_draws=1)

    @pytest.mark.skipif(not grain.available, reason="Needs grain.")
    def test_random_layer_in_grain_map(self):
        calls = []
        flip, fn = _flip_to_numpy(calls)
        _model().fit(_grain_dataset(fn), epochs=2, verbose=0)
        self.assertFlips(flip, calls)

    @parameterized.named_parameters(
        ("random_flip", lambda: keras.layers.RandomFlip(seed=1)),
        ("batch_normalization", keras.layers.BatchNormalization),
    )
    def test_layer_of_the_model_in_workers_raises(self, make_layer):
        layer = make_layer()
        dataset = _DrawsAfterFirstStep(
            lambda x: keras.ops.convert_to_numpy(layer(x))
        )
        callback = keras.callbacks.LambdaCallback(
            on_train_begin=lambda logs: dataset.training.set(),
            on_train_batch_end=lambda batch, logs: dataset.stepped.set(),
        )
        with self.assertRaisesRegex(RuntimeError, "holds the model.s vari"):
            _model(layer).fit(dataset, callbacks=[callback], verbose=0)

    def test_fit_waits_for_a_draw_in_a_worker(self):
        seed_generator = _PausingSeedGenerator()
        noise = _Noise(seed_generator)
        dataset = _DrawsOnceTrainingStarts(
            lambda x: keras.ops.convert_to_numpy(noise(x))
        )
        # fit takes the state after this callback, so the draw pauses first.
        callback = keras.callbacks.LambdaCallback(
            on_train_begin=lambda logs: dataset.training.set(),
            on_train_batch_begin=lambda batch, logs: seed_generator.paused.wait(
                timeout=10
            ),
        )
        lock = _ResumingLock(seed_generator.resume)
        with mock.patch.object(mlx_random, "_DRAW_SEED_LOCK", lock):
            # Without the lock fit reads the paused draw's lazy state.
            _model(noise).fit(
                dataset, shuffle=False, callbacks=[callback], verbose=0
            )
        self.assertTrue(seed_generator.resume.is_set())
        self.assertAllEqual(seed_generator.state, [1, 5])

    def test_deferred_initializer_draws_while_the_trainer_reads(self):
        seed = keras.random.SeedGenerator(1)
        initializer = keras.initializers.RandomNormal(seed=seed)
        model = keras.Sequential(
            [keras.layers.Dense(2, kernel_initializer=initializer)]
        )
        with keras.StatelessScope():
            y = model.predict_on_batch(np.ones((1, 4), "float32"))
        self.assertEqual(y.shape, (1, 2))

    def test_sync_keeps_a_deferred_initializer(self):
        model = keras.Sequential([keras.layers.BatchNormalization()])
        with keras.StatelessScope():
            model.predict_on_batch(np.ones((1, 4), "float32"))
        self.assertLen(model.weights, 4)

    def test_purge_keeps_a_deferred_initializer(self):
        model = keras.Sequential([keras.layers.BatchNormalization()])
        with keras.StatelessScope():
            model.predict(np.ones((1, 4), "float32"), verbose=0)
        self.assertLen(model.weights, 4)

    def test_draw_waits_for_another_thread_to_evaluate(self):
        seed_generator = _PausingSeedGenerator()

        def draw():
            x = keras.random.uniform((1,), seed=seed_generator)
            return keras.ops.convert_to_numpy(x)[0]

        lock = _ResumingLock(seed_generator.resume)
        with (
            mock.patch.object(mlx_random, "_DRAW_SEED_LOCK", lock),
            ThreadPoolExecutor(2) as executor,
        ):
            first = executor.submit(draw)
            self.assertTrue(seed_generator.paused.wait(timeout=10))
            # Without the lock this draw reads the paused draw's lazy state.
            second = executor.submit(draw)
            samples = [first.result(timeout=30), second.result(timeout=30)]
        self.assertNotEqual(samples[0], samples[1])
        self.assertAllEqual(seed_generator.state, [1, 2])

    def test_draw_that_raises_evaluates_the_state(self):
        class Generator(keras.random.SeedGenerator):
            def next(self, ordered=True):
                super().next(ordered)
                raise ValueError("Bad seed")

        seed_generator = Generator(1)
        with self.assertRaisesRegex(ValueError, "Bad seed"):
            keras.random.uniform((1,), seed=seed_generator)
        # Another thread can only evaluate an evaluated state.
        _run_in_thread(lambda: mx.eval(seed_generator.state.value))
        self.assertAllEqual(seed_generator.state, [1, 1])

    def test_scope_leaves_state_lazy(self):
        seed_generator = keras.random.SeedGenerator(1)
        with keras.StatelessScope() as scope:
            keras.random.uniform((1,), seed=seed_generator)
        state = scope.get_current_value(seed_generator.state)
        with self.assertRaisesRegex(RuntimeError, "no Stream"):
            _run_in_thread(lambda: mx.eval(state))
        keras.random.uniform((1,), seed=seed_generator)
        _run_in_thread(lambda: mx.eval(seed_generator.state.value))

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
