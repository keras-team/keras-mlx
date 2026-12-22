"""The kernel gradient that replaces the slow mlx one for dilated convs."""

import functools
import sys
from unittest import mock

import mlx.core as mx
import numpy as np
from absl.testing import parameterized

import keras
from keras import layers
from keras import ops
from keras.src import testing
from keras_mlx.src.ops import nn

strided_conv = functools.partial(ops.conv, strides=2)


def conv_grads(uses_dilated_conv, transform, *args, **conv_args):
    """Gradients of a conv, with the replacement forced on or off."""

    def loss(inputs, kernel):
        return (mx.sin(ops.conv(inputs, kernel, **conv_args)) ** 2).sum()

    with mock.patch.object(
        nn, "_uses_dilated_conv", return_value=uses_dilated_conv
    ):
        grads = transform(mx.grad(loss, argnums=(0, 1)))(*args)
        mx.eval(grads)
    return grads


def second_order(grad):
    def loss(inputs, kernel):
        return sum((g**2).sum() for g in grad(inputs, kernel))

    return mx.grad(loss, argnums=(0, 1))


def per_example(grad):
    batched = mx.vmap(grad, in_axes=(0, None))
    return lambda inputs, kernel: batched(inputs[:, None], kernel)


class DilatedConvKernelGradTest(testing.TestCase):
    def assert_same_grads(self, *args, transform=lambda f: f, **conv_args):
        actual = conv_grads(True, transform, *args, **conv_args)
        expected = conv_grads(False, transform, *args, **conv_args)
        for x, y in zip(actual, expected):
            self.assertEqual(x.dtype, y.dtype)
            atol = 1e-2 if y.dtype == mx.float16 else 1e-4
            x, y = ops.convert_to_numpy(x), ops.convert_to_numpy(y)
            self.assertAllClose(x, y, rtol=0, atol=atol * np.abs(y).max())

    def random(self, *shape, dtype="float32"):
        rng = np.random.default_rng(len(shape))
        return ops.convert_to_tensor(rng.normal(size=shape), dtype=dtype)

    @parameterized.product(
        case=(
            ((2, 40, 3), (3, 3, 5), 1, 4),
            ((2, 13, 11, 3), (3, 2, 3, 5), 1, (2, 1)),
            ((2, 13, 11, 3), (3, 3, 3, 5), (2, 3), 2),
            ((2, 9, 8, 7, 3), (2, 3, 2, 3, 4), 1, 2),
        ),
        padding=("valid", "same"),
        transform=(lambda f: f, mx.compile),
    )
    def test_shapes(self, case, padding, transform):
        input_shape, kernel_shape, strides, dilation_rate = case
        self.assert_same_grads(
            self.random(*input_shape),
            self.random(*kernel_shape),
            transform=transform,
            strides=strides,
            padding=padding,
            dilation_rate=dilation_rate,
        )

    @parameterized.parameters(
        second_order,
        per_example,
        lambda grad: per_example(second_order(grad)),
    )
    def test_transforms(self, transform):
        self.assert_same_grads(
            self.random(2, 13, 11, 3),
            self.random(3, 2, 3, 5),
            transform=transform,
            strides=2,
            padding="same",
            dilation_rate=2,
        )

    def test_half_precision(self):
        self.assert_same_grads(
            self.random(2, 13, 11, 3, dtype="float16"),
            self.random(3, 2, 3, 5, dtype="float16"),
            dilation_rate=2,
        )

    def test_channels_first(self):
        self.assert_same_grads(
            self.random(2, 3, 13, 11),
            self.random(3, 2, 3, 5),
            dilation_rate=2,
            data_format="channels_first",
        )

    @parameterized.named_parameters(
        ("shorter_than_kernel", strided_conv, (2, 4, 1), (3, 1, 1)),
        ("no_filters", ops.conv, (1, 8, 2), (3, 2, 0)),
        ("empty_batch", ops.conv, (0, 8, 2), (3, 2, 4)),
        ("large_kernel", ops.conv, (1, 80, 2), (33, 2, 4)),
        ("groups", ops.conv, (1, 8, 4), (3, 2, 4)),
        ("depthwise", ops.depthwise_conv, (1, 8, 4), (3, 4, 1)),
        ("transpose", ops.conv_transpose, (1, 8, 2), (3, 4, 2)),
    )
    def test_left_to_mlx(self, op, input_shape, kernel_shape):
        inputs, kernel = self.random(*input_shape), self.random(*kernel_shape)
        with (
            mock.patch.object(nn, "_on_metal", return_value=True),
            mock.patch.object(nn, "_dilated_conv") as dilated_conv,
            nn.fast_kernel_grads(),
        ):
            op(inputs, kernel, dilation_rate=2)
        dilated_conv.assert_not_called()

    def test_used_in_metal_training_only(self):
        on_metal = sys.platform == "darwin" and mx.default_device() == mx.gpu
        model = keras.Sequential([layers.Conv1D(4, 3, dilation_rate=2)])
        model.compile("sgd", "mse")
        x, y = np.ones((2, 16, 3), "float32"), np.ones((2, 12, 4), "float32")
        with mock.patch.object(
            nn, "_dilated_conv", wraps=nn._dilated_conv
        ) as dilated_conv:
            model.predict_on_batch(x)
            model.test_on_batch(x, y)
            self.assertFalse(dilated_conv.called)
            model.train_on_batch(x, y)
            self.assertEqual(dilated_conv.called, on_metal)
            dilated_conv.reset_mock()
            model(x)
            self.assertFalse(dilated_conv.called)
