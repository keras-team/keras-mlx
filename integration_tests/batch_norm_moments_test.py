"""The Metal kernel for the moments of batch norm in training."""

import sys
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from absl.testing import parameterized

import keras
from keras import layers
from keras import ops
from keras.src import testing
from keras_mlx.src.ops import nn

requires_metal = pytest.mark.skipif(not nn._on_metal(), reason="Needs Metal")


def moments(x):
    return ops.moments(x, tuple(range(x.ndim - 1)), keepdims=True)


def grad(x):
    def loss(x):
        mean, variance = moments(x)
        return mx.sin(mean).sum() + (variance**2).sum()

    return mx.grad(loss)(x)


def second_order_grad(x):
    return mx.grad(lambda x: (grad(x) ** 2).sum())(x)


def forward_mode_grad(x):
    return mx.jvp(moments, [x], [mx.cos(x)])[1]


def run(function, x, uses_kernel):
    with mock.patch.object(
        nn, "_uses_channel_moments", return_value=uses_kernel
    ):
        outputs = function(mx.array(x))
        mx.eval(outputs)
    return outputs


class BatchNormMomentsTest(testing.TestCase):
    @parameterized.product(
        shape=((300, 7), (2, 3), (4, 64, 5), (3, 17, 13, 40), (2, 3, 9, 5, 4)),
        function=(
            moments,
            grad,
            second_order_grad,
            forward_mode_grad,
            mx.vmap(grad),
        ),
        compiled=(False, True),
    )
    @requires_metal
    def test_same_as_mlx(self, shape, function, compiled):
        x = np.random.default_rng(0).normal(0.5, 2, size=(2, *shape))
        x = x.astype("float32")
        # Compile once per run, a second run would reuse the first graph.
        actual, expected = (
            run(mx.compile(function) if compiled else function, x, uses_kernel)
            for uses_kernel in (True, False)
        )
        self.assertAllClose(actual, expected, rtol=1e-3, atol=1e-5)

    @parameterized.parameters(61, 64)
    @requires_metal
    def test_hard_to_sum(self, images):
        x = np.random.default_rng(0).normal(size=(images, 224, 224, 4))
        x = x.astype("float32")
        x[..., 0] += 1000
        # The first rows are nothing like the others.
        x[0, 0, :100, 1] = 1000
        x[..., 2] = 0.1
        # The same pixel of every image stands out.
        x[..., 3] = 0
        x[:, 0, 0, 3] = 255
        _, variance = run(moments, x, True)
        expected = x.astype("float64").var(axis=(0, 1, 2), keepdims=True)
        self.assertAllClose(variance, expected, rtol=1e-4, atol=1e-6)
        self.assertGreaterEqual(variance.min().item(), 0)

    @requires_metal
    def test_nan_reaches_the_moments(self):
        x = np.ones((100, 2), dtype="float32")
        x[70, 1] = np.nan
        for output in run(moments, x, True):
            self.assertEqual(mx.isnan(output).tolist(), [[False, True]])

    @parameterized.parameters(
        ((64, 32, 32, 8), (0, 1, 2), True),
        ((64, 32, 32, 8), (-2, 0, 1), True),
        ((256, 256), np.int64(0), True),
        ((64, 32, 32, 8), (0, 2, 3), False),
        ((64, 32, 32, 8), (1, 2), False),
        ((64, 32, 32, 8), None, False),
        ((4, 8, 8, 8), (0, 1, 2), False),
    )
    def test_which_inputs_use_the_kernel(self, shape, axes, expected):
        x = mx.zeros(shape)
        with mock.patch.object(nn, "_on_metal", return_value=True):
            self.assertFalse(nn._uses_channel_moments(x, axes))
            with nn.fast_kernel_grads():
                uses_kernel = nn._uses_channel_moments(x, axes)
                self.assertEqual(bool(uses_kernel), expected)

    @requires_metal
    def test_training_matches(self):
        x = np.random.default_rng(0).normal(size=(16, 32, 32, 8))
        y = np.arange(16) % 4
        weights = []
        for min_size in (0, sys.maxsize):
            keras.utils.set_random_seed(0)
            model = keras.Sequential(
                [
                    layers.Conv2D(16, 3),
                    layers.BatchNormalization(),
                    layers.GlobalAveragePooling2D(),
                    layers.Dense(4),
                ]
            )
            model.compile("sgd", "mse")
            with (
                mock.patch.object(nn, "_MIN_CHANNEL_MOMENTS_SIZE", min_size),
                mock.patch.object(
                    nn, "_channel_moments", wraps=nn._channel_moments
                ) as kernel,
            ):
                model.fit(x, np.eye(4)[y], batch_size=8, epochs=2, verbose=0)
            self.assertEqual(kernel.called, min_size == 0)
            weights.append(model.get_weights())
        for x, y in zip(*weights, strict=True):
            self.assertAllClose(x, y, atol=1e-4)
