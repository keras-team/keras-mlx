"""Tests that a variable's initial value is evaluated on creation."""

import io

import mlx.core as mx

import keras
from keras.src import testing
from keras.src.backend.common.stateless_scope import StatelessScope


def _graph(x):
    buffer = io.StringIO()
    mx.export_to_dot(buffer, x)
    return buffer.getvalue()


def _variable_from_input(x):
    variable = keras.Variable(lambda shape, dtype: x * x, shape=x.shape)
    return variable.value + 1


def _deferred_variable_from_input(x):
    with StatelessScope():
        variable = keras.Variable(lambda shape, dtype: x * x, shape=x.shape)
    return variable.value + 1


class InitialValueTest(testing.TestCase):
    def test_initializer_value_is_evaluated(self):
        variable = keras.Variable("glorot_uniform", shape=(4, 3))
        # An evaluated array has no graph edges.
        self.assertNotIn("->", _graph(variable.value))

    def test_cast_initializer_value_is_evaluated(self):
        def float32_ones(shape, dtype):
            return mx.ones(shape, dtype=mx.float32)

        variable = keras.Variable(float32_ones, shape=(4, 3), dtype="float16")
        self.assertNotIn("->", _graph(variable.value))

    def test_compiled_layer_does_not_rerun_initializer(self):
        layer = keras.layers.Dense(3)
        layer.build((2, 4))
        y = mx.compile(lambda x: layer(x))(mx.ones((2, 4)))
        self.assertNotIn("RandomBits", _graph(y))

    def test_initializer_from_traced_input(self):
        x = mx.array([1.0, 2.0, 3.0])
        expected = [2.0, 5.0, 10.0]
        for transform in (mx.compile, mx.vmap):
            with self.subTest(transform=transform.__name__):
                f = transform(_variable_from_input)
                self.assertAllClose(f(x), expected)
                deferred = transform(_deferred_variable_from_input)
                self.assertAllClose(deferred(x), expected)
                # Initialized when the scope exits, after the trace.
                with StatelessScope():
                    y = transform(_variable_from_input)(x)
                self.assertAllClose(y, expected)

    def test_initializer_error_is_raised(self):
        def singular(shape, dtype):
            return mx.linalg.inv(mx.zeros(shape), stream=mx.cpu)

        with self.assertRaisesRegex(RuntimeError, "LU factorization failed"):
            keras.Variable(singular, shape=(2, 2))
