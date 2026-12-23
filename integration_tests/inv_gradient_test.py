"""Tests for the gradient of `ops.inv` on the MLX backend."""

import mlx.core as mx
import numpy as np
from absl.testing import parameterized

import keras
from keras import ops
from keras.src import testing


def well_conditioned(shape):
    noise = np.random.RandomState(0).uniform(-1.0, 1.0, shape)
    return noise + 3.0 * np.eye(shape[-1])


def finite_differences(fn, x, eps=1e-6):
    grad = np.zeros_like(x)
    for index in np.ndindex(*x.shape):
        step = np.zeros_like(x)
        step[index] = eps
        grad[index] = (fn(x + step) - fn(x - step)) / (2 * eps)
    return grad


class InvLayer(keras.layers.Layer):
    def build(self, input_shape):
        size = input_shape[-1]
        self.kernel = self.add_weight(
            shape=(size, size), initializer="identity"
        )

    def call(self, x):
        return ops.matmul(x, ops.inv(self.kernel))


class InvGradientTest(testing.TestCase):
    @parameterized.named_parameters(
        ("one_by_one", (1, 1)),
        ("matrix", (4, 4)),
        ("batch", (2, 3, 3)),
    )
    def test_matches_finite_differences(self, shape):
        a = well_conditioned(shape)
        # Uneven weights, so a missing transpose would show.
        w = np.arange(1.0, a.size + 1).reshape(shape)
        expected = finite_differences(lambda x: np.sum(w * np.linalg.inv(x)), a)

        def loss(x):
            return mx.sum(mx.array(w, mx.float32) * ops.inv(x))

        x = mx.array(a, mx.float32)
        self.assertAllClose(mx.grad(loss)(x), expected, rtol=1e-3, atol=1e-3)
        self.assertAllClose(
            mx.compile(mx.grad(loss))(x), expected, rtol=1e-3, atol=1e-3
        )

    def test_negative_matrix_power(self):
        a = well_conditioned((3, 3))
        expected = finite_differences(
            lambda x: np.sum(np.linalg.matrix_power(x, -2)), a
        )
        grad = mx.grad(lambda x: mx.sum(ops.matrix_power(x, -2)))
        self.assertAllClose(
            grad(mx.array(a, mx.float32)), expected, rtol=1e-3, atol=1e-3
        )

    def test_fit(self):
        keras.utils.set_random_seed(0)
        x = np.random.normal(size=(64, 3)).astype("float32")
        kernel = np.array([[2, 0, 0], [0.5, 1, 0], [0, 0, 1.5]], "float32")
        y = x @ np.linalg.inv(kernel)
        model = keras.Sequential([keras.Input((3,)), InvLayer()])
        model.compile(keras.optimizers.Adam(0.05), "mse")
        model.fit(x, y, epochs=100, verbose=0)
        self.assertAllClose(model.get_weights()[0], kernel, atol=0.05)
