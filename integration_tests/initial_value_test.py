"""Tests that a variable's initial value is evaluated on creation."""

import io

import mlx.core as mx

import keras
from keras.src import testing


def _graph(x):
    buffer = io.StringIO()
    mx.export_to_dot(buffer, x)
    return buffer.getvalue()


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

    def test_initializer_error_is_raised(self):
        def singular(shape, dtype):
            return mx.linalg.inv(mx.zeros(shape), stream=mx.cpu)

        with self.assertRaises(RuntimeError):
            keras.Variable(singular, shape=(2, 2))
