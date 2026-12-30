"""Tests for the KerasHub `generate()` hook on the MLX backend."""

import os
import types

import mlx.core as mx
import pytest
from absl.testing import parameterized

import keras
from keras import ops
from keras.src import testing
from keras_mlx.src import keras_hub as hook

_needs_compile = pytest.mark.skipif(
    "MLX_DISABLE_COMPILE" in os.environ,
    reason="Nothing is traced with compilation turned off.",
)


class _Noise(keras.layers.Layer):
    """Adds noise from a seed that it creates on its first call."""

    def build(self, input_shape):
        self.seed = keras.random.SeedGenerator(3)

    def call(self, x):
        return x + keras.random.uniform(ops.shape(x), seed=self.seed)


def _model_with(generate_step, eager=False):
    # A model whose `generate` runs `generate_step(model, ...)`.
    model = keras.Model()
    model.run_eagerly = eager
    model.body_calls = 0
    model.dense = keras.layers.Dense(3, kernel_initializer="ones")
    model.dense.build((1, 3))
    seed = keras.random.SeedGenerator(7)
    model.sampler = types.SimpleNamespace(seed=seed, variables=[seed.state])
    model.generate = hook.make_generate_function(
        model, lambda *args: generate_step(model, *args)
    )
    return model


def _sample(model, x, limit=10.0):
    # Stands in for a KerasHub `generate_step` with a seeded sampler.
    offset = ops.full((3,), limit / 100.0)

    def body(i, x):
        model.body_calls += 1
        noise = keras.random.uniform((3,), seed=model.sampler.seed)
        return i + 1, model.dense(x[None])[0] / 3.0 + noise + offset

    return ops.while_loop(
        lambda i, x: ops.sum(x) < limit, body, (0, x), maximum_iterations=8
    )


class GenerateFunctionTest(testing.TestCase):
    def assertSameAsEager(self, generate_step, *args):
        eager_model = _model_with(generate_step, eager=True)
        expected = keras.tree.flatten(eager_model.generate(*args))
        model = _model_with(generate_step)
        outputs = keras.tree.flatten(model.generate(*args))
        self.assertLen(outputs, len(expected))
        for output, value in zip(outputs, expected):
            # Exact, since the compiled loop should match the eager one.
            self.assertDType(output, ops.convert_to_tensor(value).dtype)
            self.assertAllEqual(output, value)
        self.assertAllEqual(
            model.sampler.seed.state, eager_model.sampler.seed.state
        )
        return model

    @parameterized.named_parameters(
        ("stops_early", 10.0),
        ("runs_every_iteration", 1000.0),
        ("one_iteration", 0.5),
        ("no_iteration", -1.0),
    )
    def test_same_as_eager(self, limit):
        self.assertSameAsEager(_sample, ops.zeros((3,)), limit)

    @_needs_compile
    def test_traces_the_second_iteration(self):
        model = _model_with(_sample)
        iterations, _ = model.generate(ops.zeros((3,)))
        self.assertGreater(int(iterations), 2)
        # The first iteration runs eagerly.
        self.assertEqual(model.body_calls, 2)

    @_needs_compile
    @parameterized.named_parameters(("bounded", 9, 1), ("unbounded", None, 0))
    def test_iterations_run_ahead(self, maximum_iterations, dropped):
        model = _model_with(
            lambda model: ops.while_loop(
                lambda i: i < 4,
                lambda i: i + 1,
                0,
                maximum_iterations=maximum_iterations,
            )
        )
        calls = []
        mx_compile = model._mx_compile

        def counting_compile(function):
            compiled = mx_compile(function)
            return lambda *args: calls.append(1) or compiled(*args)

        model._mx_compile = counting_compile
        self.assertEqual(int(model.generate()), 4)
        # The first of the four iterations runs eagerly.
        self.assertLen(calls, 3 + dropped)

    @parameterized.named_parameters(
        ("grad", mx.grad, 2.0), ("vmap", mx.vmap, [1.0, 2.0])
    )
    def test_inside_a_transformation(self, transform, x):
        # `cond` does not depend on `x`, so its value can be read.
        def generate_step(model, x):
            return ops.while_loop(
                lambda i, y: i < 5,
                lambda i, y: (i + 1, y * x),
                (0, ops.ones(())),
                maximum_iterations=9,
            )[1]

        def run(eager):
            model = _model_with(generate_step, eager=eager)
            return transform(model.generate)(mx.array(x))

        self.assertAllEqual(run(eager=False), run(eager=True))

    def test_body_returning_a_python_number(self):
        def generate_step(model, x):
            return ops.while_loop(
                lambda i, n: i < 4,
                lambda i, n: (i + 1, ops.shape(x)[0]),
                (0, 0),
                maximum_iterations=9,
            )

        self.assertSameAsEager(generate_step, ops.zeros((3,)))

    @_needs_compile
    def test_dropped_iteration_is_not_traced(self):
        # The iteration after the last one would take the max of nothing.
        def generate_step(model, x):
            return ops.while_loop(
                lambda i, x, y: i < 3,
                lambda i, x, y: (i + 1, x[1:], ops.max(x)),
                (0, x, 0.0),
                maximum_iterations=9,
            )

        self.assertSameAsEager(generate_step, ops.arange(3.0))

    @parameterized.named_parameters(
        ("run_eagerly", "run_eagerly", True),
        ("no_jit_compile", "jit_compile", False),
    )
    def test_not_compiled(self, name, value):
        model = _model_with(_sample)
        setattr(model, name, value)
        iterations, _ = model.generate(ops.zeros((3,)))
        self.assertEqual(model.body_calls, int(iterations))

    def test_untraceable_body_raises(self):
        def generate_step(model):
            def body(i, x):
                return i + 1, x + keras.random.uniform(())

            return ops.while_loop(lambda i, x: i < 3, body, (0, 0.0))

        with self.assertRaisesRegex(ValueError, "seeded random ops"):
            _model_with(generate_step).generate()

    @_needs_compile
    def test_assigning_an_unlisted_variable_raises(self):
        seed = keras.random.SeedGenerator(5)

        def generate_step(model):
            def body(i, x):
                return i + 1, x + keras.random.uniform((), seed=seed)

            return ops.while_loop(lambda i, x: i < 3, body, (0, 0.0))

        with self.assertRaisesRegex(ValueError, "lists in `variables`"):
            _model_with(generate_step).generate()

    def test_layer_built_in_the_first_iteration(self):
        def generate_step(model, x):
            model.noise = _Noise()
            return ops.while_loop(
                lambda i, x: i < 4, lambda i, x: (i + 1, model.noise(x)), (0, x)
            )

        model = self.assertSameAsEager(generate_step, ops.zeros((3,)))
        self.assertAllEqual(model.noise.seed.state, [3, 4])

    @_needs_compile
    def test_unbounded_inner_loop_runs_eagerly(self):
        def generate_step(model, x):
            def body(i, x):
                x = ops.while_loop(lambda x: ops.sum(x) < i, lambda x: x + 1, x)
                return i + 1, x

            return ops.while_loop(lambda i, x: i < 4, body, (0, x))

        with self.assertWarnsRegex(UserWarning, "maximum_iterations"):
            self.assertSameAsEager(generate_step, ops.zeros((3,)))

    def test_step_function_closing_over_a_lazy_array(self):
        # As in a seq2seq `generate_step`, the step function closes over
        # lazy encoder outputs, which the first iteration evaluates.
        def generate_step(model, x):
            encoded = model.dense(x[None])[0]

            def step(y):
                return y + encoded

            def body(i, y):
                return i + 1, step(y)

            return ops.while_loop(
                lambda i, y: i < 3, body, (0, ops.zeros((3,)))
            )

        self.assertSameAsEager(generate_step, ops.arange(3.0))

    def test_body_closing_over_a_loop_variable(self):
        # As in a KerasHub `generate_step` whose step function reads the
        # padding mask that the sampler also passes as a loop variable.
        def generate_step(model, mask):
            def body(i, y, loop_mask):
                return i + 1, y + mask, loop_mask

            return ops.while_loop(
                lambda i, y, loop_mask: i < 3,
                body,
                (0, ops.zeros((3,)), mask),
            )

        self.assertSameAsEager(generate_step, ops.arange(3.0))

    def test_body_closing_over_a_variable_value(self):
        def generate_step(model):
            kernel = ops.convert_to_tensor(model.dense.kernel)

            def body(i, y):
                return i + 1, y + kernel[0]

            return ops.while_loop(
                lambda i, y: i < 3, body, (0, ops.zeros((3,)))
            )

        self.assertSameAsEager(generate_step)

    def test_inner_loop(self):
        def generate_step(model):
            def body(i, x):
                inner = ops.while_loop(
                    lambda j: j < 3, lambda j: j + 1, 0, maximum_iterations=3
                )
                return i + 1, x + inner

            return ops.while_loop(lambda i, x: i < 3, body, (0, 0))

        self.assertSameAsEager(generate_step)

    @parameterized.named_parameters(("eager_inner", True), ("inner", False))
    def test_generate_inside_generate_step(self, inner_eager):
        def generate_step(model, x):
            inner = _model_with(_sample, eager=inner_eager)
            _, x = inner.generate(x)
            model.inner_seed = inner.sampler.seed
            return _sample(model, x, 1000.0)

        model = self.assertSameAsEager(generate_step, ops.zeros((3,)))
        expected = _model_with(_sample, eager=True)
        expected.generate(ops.zeros((3,)))
        self.assertAllEqual(model.inner_seed.state, expected.sampler.seed.state)

    @_needs_compile
    def test_generate_inside_a_loop_body_raises(self):
        def generate_step(model, x):
            inner = _model_with(_sample)

            def body(i, x):
                return i + 1, inner.generate(x)[1]

            return ops.while_loop(lambda i, x: i < 3, body, (0, x))

        with self.assertRaisesRegex(ValueError, "cannot run inside"):
            _model_with(generate_step).generate(ops.zeros((3,)))
