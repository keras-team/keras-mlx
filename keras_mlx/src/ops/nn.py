import builtins
import functools
import math
import operator
from itertools import accumulate

import mlx.core as mx
import mlx.nn as nn

from keras.src.backend import config
from keras.src.backend.common import global_state
from keras.src.backend.common import is_float_dtype
from keras.src.backend.common import result_type
from keras.src.backend.common import standardize_data_format
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import canonicalize_axis
from keras.src.backend.common.backend_utils import (
    compute_adaptive_pooling_window_sizes,
)
from keras.src.backend.common.backend_utils import (
    compute_conv_transpose_padding_args_for_jax,
)
from keras.src.utils.argument_validation import standardize_tuple
from keras_mlx.src.ops.core import cast
from keras_mlx.src.ops.core import convert_to_tensor
from keras_mlx.src.ops.core import promote_to_float
from keras_mlx.src.ops.core import scan
from keras_mlx.src.ops.core import thread_flag
from keras_mlx.src.ops.core import to_mlx_dtype
from keras_mlx.src.ops.numpy import _unique_prepare
from keras_mlx.src.ops.numpy import flip
from keras_mlx.src.ops.numpy import take_along_axis

# Set per thread while the trainer computes gradients.
_FAST_KERNEL_GRADS = "mlx_fast_kernel_grads"

# The mlx reductions are about as fast on a smaller input.
_MIN_CHANNEL_MOMENTS_SIZE = 2**16


def compute_conv_padding_args_for_mlx(
    padding,
    input_spatial_shape,
    kernel_spatial_shape,
    dilation_rate,
    strides,
):
    if padding == "valid":
        return 0
    elif padding == "same":
        start_paddings = []
        end_paddings = []
        for dim_size, k_size, d_rate, s in zip(
            input_spatial_shape, kernel_spatial_shape, dilation_rate, strides
        ):
            out_size = (dim_size + s - 1) // s
            effective_k_size = (k_size - 1) * d_rate + 1
            total_pad = max(0, (out_size - 1) * s + effective_k_size - dim_size)
            pad_start = total_pad // 2
            pad_end = total_pad - pad_start
            start_paddings.append(pad_start)
            end_paddings.append(pad_end)
        return (start_paddings, end_paddings)
    else:
        raise ValueError(f"Invalid padding value: {padding}")


def relu(x):
    x = convert_to_tensor(x)
    return nn.relu(x)


def relu6(x):
    x = convert_to_tensor(x)
    return nn.relu6(x)


def sigmoid(x):
    x = promote_to_float(x)
    return mx.sigmoid(x)


def sparse_sigmoid(x):
    x = convert_to_tensor(x)
    # Ints can't hold the 0.5 midpoint or, if unsigned, the -1 bound.
    x = promote_to_float(x)
    return mx.where(x <= -1, 0, mx.where(x >= 1, 1, 0.5 * (x + 1)))


def tanh(x):
    x = convert_to_tensor(x)
    return mx.tanh(x)


def tanh_shrink(x):
    x = convert_to_tensor(x)
    return x - mx.tanh(x)


def softplus(x):
    x = convert_to_tensor(x)
    return mx.logaddexp(x, 0.0)


def softsign(x):
    x = promote_to_float(x)
    return x / (1 + mx.abs(x))


def soft_shrink(x, threshold=0.5):
    x = promote_to_float(x)
    return mx.where(
        x > threshold,
        x - threshold,
        mx.where(
            x < -threshold,
            x + threshold,
            0.0,
        ),
    )


def sparse_plus(x):
    x = convert_to_tensor(x)
    # Ints can't hold the fractional results or, if unsigned, the -1 bound.
    x = promote_to_float(x)
    return mx.where(
        x <= -1,
        mx.zeros_like(x),
        mx.where(x < 1, (1 / 4) * (x + 1) ** 2, x),
    )


def silu(x):
    x = convert_to_tensor(x)
    return nn.silu(x)


def squareplus(x, b=4):
    x = promote_to_float(x)
    b = convert_to_tensor(b, dtype=x.dtype)
    y = x + mx.sqrt(x**2 + b)
    return y / 2


def log_sigmoid(x):
    x = convert_to_tensor(x)
    return nn.log_sigmoid(x)


def leaky_relu(x, negative_slope=0.2):
    x = promote_to_float(x)
    # nn.leaky_relu takes a maximum, which is wrong for a slope above 1.
    return mx.where(x >= 0, x, negative_slope * x)


def hard_sigmoid(x):
    x = convert_to_tensor(x)
    # mlx promotes ints on its own, but to float32 rather than floatx.
    x = promote_to_float(x)
    # clip sends a tie's gradient to the bound, so it is 0 at +-3 like jax.
    return mx.clip(x / 6 + 0.5, 0, 1)


def hard_silu(x):
    x = convert_to_tensor(x)
    return x * hard_sigmoid(x)


def elu(x, alpha=1.0):
    x = convert_to_tensor(x)
    # mlx gives a tie's gradient to the second operand, so x == 0 takes the
    # exp branch like jax.
    xneg = mx.minimum(0, x)
    xpos = mx.maximum(x, 0)
    return alpha * mx.expm1(xneg) + xpos


def selu(x):
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    x = promote_to_float(x)
    # As in elu, x == 0 takes the exp branch.
    xneg = mx.minimum(0, x)
    xpos = mx.maximum(x, 0)
    return scale * (xpos + alpha * mx.expm1(xneg))


def gelu(x, approximate=True):
    x = convert_to_tensor(x)
    if approximate:
        return nn.gelu_approx(x)
    return nn.gelu(x)


def celu(x, alpha=1.0):
    x = convert_to_tensor(x)
    return nn.celu(x, alpha=alpha)


def glu(x, axis=-1):
    x = convert_to_tensor(x)
    canonicalize_axis(axis, len(x.shape))
    return nn.glu(x, axis=axis)


def hard_tanh(x):
    x = convert_to_tensor(x)
    # nn.hard_tanh casts ints to float.
    return mx.where(x > 1, 1, mx.where(x < -1, -1, x))


def hard_shrink(x, threshold=0.5):
    x = promote_to_float(x)
    return nn.hard_shrink(x, lambd=threshold)


def threshold(x, threshold, default_value):
    x = convert_to_tensor(x)
    return mx.where(x > threshold, x, default_value)


def softmax(x, axis=-1):
    x = convert_to_tensor(x)
    # Ints promote to float like jax.
    x = promote_to_float(x)
    return mx.softmax(x, axis=axis)


def log_softmax(x, axis=-1):
    x = promote_to_float(x)
    # mlx logsumexp rejects empty input and the result is empty as well.
    if x.size == 0:
        return x
    return x - mx.logsumexp(x, axis=axis, keepdims=True)


def sparsemax(x, axis=-1):
    logits = convert_to_tensor(x)
    # Ints can't hold the fractional results or, if unsigned, the -1 bound.
    logits = promote_to_float(logits)
    # mlx gathers out of bounds from an empty axis, a segfault on macOS CPU.
    if logits.size == 0:
        return logits
    logits_sorted = -mx.sort(-logits, axis=axis)
    logits_cumsum = mx.cumsum(logits_sorted, axis=axis)  # find cumulative sum
    r = mx.arange(1, logits.shape[axis] + 1)  # Determine the sparsity
    r_shape = [1] * logits.ndim
    r_shape[axis] = -1  # Broadcast to match the target axis
    r = r.reshape(r_shape)
    support = logits_sorted - (logits_cumsum - 1) / r > 0
    # The threshold comes from the cumulative sum at the LAST supported
    # index, so gather that one element rather than summing the whole
    # support, which overshoots tau as soon as more than one index survives.
    k = mx.sum(support, axis=axis, keepdims=True).astype(mx.int32)
    cumsum_at_k = take_along_axis(logits_cumsum, k - 1, axis=axis)
    tau = (cumsum_at_k - 1) / k
    output = mx.maximum(logits - tau, 0.0)
    return output


def _calculate_padding(input_shape, pool_size, strides):
    ndim = len(input_shape)

    padding = ()
    for d in range(ndim):
        pad = max(0, (pool_size[d] - 1) - ((input_shape[d] - 1) % strides[d]))
        padding = padding + (pad,)

    return [(p // 2, (p + 1) // 2) for p in padding]


def _non_overlapping_sliding_windows(x, shape, window_shape):
    # Compute the intermediate shape
    new_shape = [shape[0]]
    for s, w in zip(shape[1:], window_shape):
        new_shape.append(s // w)
        new_shape.append(w)
    new_shape.append(shape[-1])

    last_axis = len(new_shape) - 1
    axis_order = [
        0,
        *range(1, last_axis, 2),
        *range(2, last_axis, 2),
        last_axis,
    ]

    x = x.reshape(new_shape)
    x = x.transpose(axis_order)
    return x


def _sliding_windows(x, window_shape, window_strides, dilation_rate=None):
    dilation_rate = dilation_rate or (1,) * len(window_shape)
    if x.ndim < 3:
        raise ValueError(
            "To extract sliding windows at least 1 spatial dimension "
            f"(3 total) is needed but the input only has {x.ndim} dimension(s)."
        )

    spatial_dims = x.shape[1:-1]
    if not (len(spatial_dims) == len(window_shape) == len(window_strides)):
        raise ValueError(
            "To extract sliding windows, the lengths of window_shape and "
            "window_strides must be equal to the signal's spatial dimensions. "
            f"However, the signal has spatial_dims={spatial_dims} while "
            f"window_shape={window_shape} and window_strides={window_strides}."
        )

    shape = x.shape
    if all(
        window == stride and size % window == 0 and dilation == 1
        for size, window, stride, dilation in zip(
            spatial_dims, window_shape, window_strides, dilation_rate
        )
    ):
        return _non_overlapping_sliding_windows(x, shape, window_shape)

    strides = list(
        reversed(list(accumulate(reversed(shape + (1,)), operator.mul)))
    )[1:]

    # Compute the output shape
    final_shape = [shape[0]]
    final_shape += [
        (size - (window - 1) * dilation - 1) // stride + 1
        for size, window, stride, dilation in zip(
            spatial_dims, window_shape, window_strides, dilation_rate
        )
    ]
    final_shape += window_shape
    final_shape += [shape[-1]]

    # Compute the output strides
    final_strides = strides[:1]
    final_strides += [
        og_stride * stride
        for og_stride, stride in zip(strides[1:-1], window_strides)
    ]
    final_strides += [
        og_stride * dilation
        for og_stride, dilation in zip(strides[1:-1], dilation_rate)
    ]
    final_strides += strides[-1:]  # should always be [1]

    return mx.as_strided(x, final_shape, final_strides)


def _pool(
    inputs, pool_size, strides, padding, padding_value, data_format, pooling_fn
):
    if padding not in ("same", "valid"):
        raise ValueError(
            f"Invalid padding '{padding}', must be 'same' or 'valid'."
        )

    if data_format == "channels_first":
        # mlx expects channels_last
        inputs = inputs.transpose(0, *range(2, inputs.ndim), 1)

    if padding == "same":
        pads = _calculate_padding(inputs.shape[1:-1], pool_size, strides)

        if any(p[1] > 0 for p in pads):
            inputs = mx.pad(
                inputs,
                [(0, 0)] + pads + [(0, 0)],
                constant_values=padding_value,
            )

    inputs = _sliding_windows(inputs, pool_size, strides)

    axes = tuple(range(-len(pool_size) - 1, -1, 1))
    result = pooling_fn(inputs, axes)

    if data_format == "channels_first":
        result = result.transpose(0, -1, *range(1, result.ndim - 1))
    return result


def max_pool(
    inputs, pool_size, strides=None, padding="valid", data_format=None
):
    inputs = convert_to_tensor(inputs)
    data_format = standardize_data_format(data_format)
    num_spatial_dims = inputs.ndim - 2
    pool_size = standardize_tuple(pool_size, num_spatial_dims, "pool_size")
    strides = pool_size if strides is None else strides
    strides = standardize_tuple(strides, num_spatial_dims, "strides")

    return _pool(
        inputs, pool_size, strides, padding, -mx.inf, data_format, mx.max
    )


def average_pool(
    inputs, pool_size, strides=None, padding="valid", data_format=None
):
    inputs = convert_to_tensor(inputs)
    data_format = standardize_data_format(data_format)
    num_spatial_dims = inputs.ndim - 2
    pool_size = standardize_tuple(pool_size, num_spatial_dims, "pool_size")
    strides = pool_size if strides is None else strides
    strides = standardize_tuple(strides, num_spatial_dims, "strides")

    # Create a pool by applying the sum function in each window
    pooled = _pool(
        inputs, pool_size, strides, padding, 0.0, data_format, mx.sum
    )
    if padding == "valid":
        # No padding needed. Divide by the size of the pool which gives
        # the average
        return pooled / math.prod(pool_size)
    else:
        # The counts do not depend on batch or channels, so pool one of each.
        if data_format == "channels_first":
            ones_shape = (1, 1) + inputs.shape[2:]
        else:
            ones_shape = (1,) + inputs.shape[1:-1] + (1,)
        window_counts = _pool(
            mx.ones(ones_shape, inputs.dtype),
            pool_size,
            strides,
            padding,
            0.0,
            data_format,
            mx.sum,
        )
        return pooled / window_counts


def grouped_conv3d(inputs, kernel, groups, **conv_args):
    # Assume inputs shape: (batch, D, H, W, in_channels)
    # Assume kernel shape: (out_channels, kD, kH, kW, in_channels//groups)

    in_channels = inputs.shape[-1]
    out_channels = kernel.shape[0]

    if in_channels % groups != 0 or out_channels % groups != 0:
        raise ValueError("Channels must be divisible by groups")

    # Split input and kernel channels
    in_splits = mx.split(inputs, groups, axis=-1)
    kernel_splits = mx.split(kernel, groups, axis=0)

    # Perform convolution for each group
    outputs = []
    for in_split, k_split in zip(in_splits, kernel_splits):
        out = mx.conv_general(
            in_split,
            k_split,
            groups=1,  # Each split uses groups=1
            **conv_args,
        )
        outputs.append(out)

    # Concatenate along channel dimension
    return mx.concatenate(outputs, axis=-1)


def _on_metal():
    return mx.metal.is_available() and mx.default_device().type == mx.gpu


def fast_kernel_grads():
    """Use the faster conv kernel gradients and batch norm moments."""
    return thread_flag(_FAST_KERNEL_GRADS)


def _uses_dilated_conv(
    inputs, kernel, padding, dilation_rate, groups, transpose
):
    return (
        global_state.get_global_attribute(_FAST_KERNEL_GRADS)
        and _on_metal()
        and max(dilation_rate) > 1
        and groups == 1
        and not transpose
        and inputs.size > 0
        and kernel.size > 0
        # The patches of a larger kernel take more memory for little speed.
        and math.prod(kernel.shape[1:-1]) <= 32
        # mlx pads an input that is shorter than the kernel.
        and (
            padding != 0
            or all(
                size > (window - 1) * dilation
                for size, window, dilation in zip(
                    inputs.shape[1:-1], kernel.shape[1:-1], dilation_rate
                )
            )
        )
    )


def _dilated_conv(inputs, kernel, strides, padding, dilation_rate):
    """Dilated convolution with a faster kernel gradient than the mlx one."""

    def conv(inputs, kernel):
        return mx.conv_general(
            inputs, kernel, strides, padding, kernel_dilation=dilation_rate
        )

    kernel_shape = kernel.shape
    pad_width = [(0, 0), *zip(*padding), (0, 0)] if padding else 0

    @mx.custom_function
    def kernel_grad(inputs, cotangent):
        patches = _sliding_windows(
            mx.pad(inputs, pad_width),
            tuple(kernel_shape[1:-1]),
            strides,
            dilation_rate,
        )
        cotangent = cotangent.reshape(-1, kernel_shape[0])
        patches = patches.reshape(cotangent.shape[0], -1)
        return (cotangent.T @ patches).reshape(kernel_shape)

    def mlx_kernel_grad(inputs, cotangent):
        conv_kernel = functools.partial(conv, inputs)
        zeros = mx.zeros(kernel_shape, kernel.dtype)
        return mx.vjp(conv_kernel, [zeros], [cotangent])[1][0]

    # Transforms of the gradient use the mlx one, mx.as_strided has no vmap.
    @kernel_grad.vjp
    def kernel_grad_vjp(primals, cotangent, _):
        return tuple(mx.vjp(mlx_kernel_grad, list(primals), [cotangent])[1])

    @kernel_grad.vmap
    def kernel_grad_vmap(args, axes):
        return mx.vmap(mlx_kernel_grad, in_axes=tuple(axes))(*args), 0

    conv_fn = mx.custom_function(conv)

    @conv_fn.vjp
    def conv_vjp(primals, cotangent, _):
        inputs, kernel = primals
        conv_inputs = functools.partial(conv, kernel=kernel)
        _, (inputs_grad,) = mx.vjp(conv_inputs, [inputs], [cotangent])
        return inputs_grad, kernel_grad(inputs, cotangent).astype(kernel.dtype)

    return conv_fn(inputs, kernel)


def _conv_general(
    inputs, kernel, strides, padding, dilation_rate, groups, transpose=False
):
    # Metal depthwise conv1d ignores end padding and reads past the row, and a
    # flipped conv's input grad hits it at lo = K - 1. Remove once mlx fixes it.
    if (
        inputs.ndim == 3
        and padding != 0
        and groups == inputs.shape[-1] == kernel.shape[0]
        and strides == (1,)
        and dilation_rate == (1,)
    ):
        (lo,), (hi,) = padding
        if lo != hi and lo == (kernel.shape[1] - 1 if transpose else 0):
            inputs = mx.pad(inputs, [(0, 0), (lo, hi), (0, 0)])
            padding = 0
    # conv_transpose dilates the input by the strides and flips the kernel.
    conv_args = dict(
        stride=1 if transpose else strides,
        padding=padding,
        kernel_dilation=dilation_rate,
        input_dilation=strides if transpose else 1,
        flip=transpose,
    )
    # mlx only supports groups in 1D and 2D convolutions.
    if inputs.ndim == 5 and groups > 1:
        return grouped_conv3d(inputs, kernel, groups, **conv_args)
    # Remove once mlx uses its fast kernel gradient for dilated convolutions.
    if _uses_dilated_conv(
        inputs, kernel, padding, dilation_rate, groups, transpose
    ):
        return _dilated_conv(inputs, kernel, strides, padding, dilation_rate)
    return mx.conv_general(inputs, kernel, groups=groups, **conv_args)


def conv(
    inputs,
    kernel,
    strides=1,
    padding="valid",
    data_format=None,
    dilation_rate=1,
):
    kernel = convert_to_tensor(kernel)
    # Match jax: the input follows the kernel dtype so mixed dtypes do not
    # silently promote in the convolution.
    inputs = convert_to_tensor(inputs, dtype=kernel.dtype)
    data_format = standardize_data_format(data_format)
    num_spatial_dims = inputs.ndim - 2

    strides = standardize_tuple(strides, num_spatial_dims, "strides")
    dilation_rate = standardize_tuple(
        dilation_rate, num_spatial_dims, "dilation_rate"
    )

    if data_format == "channels_first":
        # mlx expects channels_last
        inputs = inputs.transpose(0, *range(2, inputs.ndim), 1)

    # mlx expects kernel with (out_channels, spatial..., in_channels)
    kernel = kernel.transpose(-1, *range(kernel.ndim - 2), -2)

    kernel_spatial_shape = kernel.shape[1:-1]
    input_spatial_shape = inputs.shape[1:-1]
    mlx_padding = compute_conv_padding_args_for_mlx(
        padding,
        input_spatial_shape,
        kernel_spatial_shape,
        dilation_rate,
        strides,
    )

    channels = inputs.shape[-1]
    kernel_in_channels = kernel.shape[-1]
    if channels % kernel_in_channels > 0:
        raise ValueError(
            "The number of input channels must be evenly divisible by "
            f"kernel's in_channels. Received input channels {channels} and "
            f"kernel in_channels {kernel_in_channels}. "
        )
    groups = channels // kernel_in_channels

    result = _conv_general(
        inputs, kernel, strides, mlx_padding, dilation_rate, groups
    )
    if data_format == "channels_first":
        result = result.transpose(0, -1, *range(1, result.ndim - 1))

    return result


def depthwise_conv(
    inputs,
    kernel,
    strides=1,
    padding="valid",
    data_format=None,
    dilation_rate=1,
):
    inputs = convert_to_tensor(inputs)
    kernel = convert_to_tensor(kernel)
    data_format = standardize_data_format(data_format)
    num_spatial_dims = inputs.ndim - 2

    strides = standardize_tuple(strides, num_spatial_dims, "strides")
    dilation_rate = standardize_tuple(
        dilation_rate, num_spatial_dims, "dilation_rate"
    )

    if data_format == "channels_first":
        # mlx expects channels_last
        inputs = inputs.transpose(0, *range(2, inputs.ndim), 1)

    feature_group_count = inputs.shape[-1]

    # reshape first for depthwise conv, then transpose to expected mlx format
    kernel = kernel.reshape(
        *iter(kernel.shape[:-2]), 1, feature_group_count * kernel.shape[-1]
    )
    # mlx expects kernel with (out_channels, spatial..., in_channels)
    kernel = kernel.transpose(-1, *range(kernel.ndim - 2), -2)

    kernel_spatial_shape = kernel.shape[1:-1]
    input_spatial_shape = inputs.shape[1:-1]
    mlx_padding = compute_conv_padding_args_for_mlx(
        padding,
        input_spatial_shape,
        kernel_spatial_shape,
        dilation_rate,
        strides,
    )

    result = _conv_general(
        inputs,
        kernel,
        strides,
        mlx_padding,
        dilation_rate,
        feature_group_count,
    )
    if data_format == "channels_first":
        result = result.transpose(0, -1, *range(1, result.ndim - 1))

    return result


def separable_conv(
    inputs,
    depthwise_kernel,
    pointwise_kernel,
    strides=1,
    padding="valid",
    data_format=None,
    dilation_rate=1,
):
    data_format = standardize_data_format(data_format)
    depthwise_conv_output = depthwise_conv(
        inputs,
        depthwise_kernel,
        strides,
        padding,
        data_format,
        dilation_rate,
    )
    return conv(
        depthwise_conv_output,
        pointwise_kernel,
        strides=1,
        padding="valid",
        data_format=data_format,
        dilation_rate=dilation_rate,
    )


def conv_transpose(
    inputs,
    kernel,
    strides=1,
    padding="valid",
    output_padding=None,
    data_format=None,
    dilation_rate=1,
):
    inputs = convert_to_tensor(inputs)
    kernel = convert_to_tensor(kernel)
    data_format = standardize_data_format(data_format)
    num_spatial_dims = inputs.ndim - 2

    strides = standardize_tuple(strides, num_spatial_dims, "strides")
    dilation_rate = standardize_tuple(
        dilation_rate, num_spatial_dims, "dilation_rate"
    )
    padding_values = compute_conv_transpose_padding_args_for_jax(
        input_shape=inputs.shape,
        kernel_shape=kernel.shape,
        strides=strides,
        padding=padding,
        output_padding=output_padding,
        dilation_rate=dilation_rate,
    )
    # mlx takes the jax paddings as separate start and end lists.
    mlx_padding = tuple(zip(*padding_values))

    if data_format == "channels_first":
        # mlx expects channels_last
        inputs = inputs.transpose(0, *range(2, inputs.ndim), 1)

    # mlx expects kernel with (out_channels, spatial..., in_channels)
    kernel = kernel.transpose(-2, *range(kernel.ndim - 2), -1)

    channels = inputs.shape[-1]
    kernel_in_channels = kernel.shape[-1]
    if channels % kernel_in_channels > 0:
        raise ValueError(
            "The number of input channels must be evenly divisible by "
            f"kernel's in_channels. Received input channels {channels} and "
            f"kernel in_channels {kernel_in_channels}. "
        )
    groups = channels // kernel_in_channels

    result = _conv_general(
        inputs,
        kernel,
        strides,
        mlx_padding,
        dilation_rate,
        groups,
        transpose=True,
    )

    if data_format == "channels_first":
        result = result.transpose(0, -1, *range(1, result.ndim - 1))

    return result


def one_hot(x, num_classes, axis=-1, dtype=None, sparse=False):
    if sparse:
        raise ValueError("Unsupported value `sparse=True` with mlx backend")
    x = convert_to_tensor(x, dtype=mx.int32)
    dtype = to_mlx_dtype(standardize_dtype(dtype))

    r = mx.arange(num_classes, dtype=mx.int32)

    x_expanded = mx.expand_dims(x, -1)
    output = x_expanded == r
    output = output.astype(dtype)

    if axis != -1 and axis != output.ndim:
        output = mx.moveaxis(output, -1, axis)

    return output


def multi_hot(x, num_classes, axis=-1, dtype=None, sparse=False):
    if sparse:
        raise ValueError("Unsupported value `sparse=True` with mlx backend")
    x = convert_to_tensor(x)
    reduction_axis = 1 if x.ndim > 1 else 0
    return one_hot(x, num_classes, axis=axis, dtype=dtype).max(
        axis=reduction_axis
    )


def categorical_crossentropy(target, output, from_logits=False, axis=-1):
    target = convert_to_tensor(target)
    output = convert_to_tensor(output)
    if not is_float_dtype(output.dtype):
        output = cast(output, config.floatx())
    target = cast(target, output.dtype)

    if target.shape != output.shape:
        raise ValueError(
            "Arguments `target` and `output` must have the same shape. "
            "Received: "
            f"target.shape={target.shape}, output.shape={output.shape}"
        )
    if len(target.shape) < 1:
        raise ValueError(
            "Arguments `target` and `output` must be at least rank 1. "
            "Received: "
            f"target.shape={target.shape}, output.shape={output.shape}"
        )

    if from_logits:
        log_prob = log_softmax(output, axis=axis)
    else:
        output = output / mx.sum(output, axis=axis, keepdims=True)
        output = mx.clip(output, config.epsilon(), 1 - config.epsilon())
        log_prob = mx.log(output)

    return -mx.sum(target * log_prob, axis=axis)


def sparse_categorical_crossentropy(target, output, from_logits=False, axis=-1):
    target = convert_to_tensor(target, dtype=mx.int32)
    output = convert_to_tensor(output)

    # jax and tensorflow only support reducing over the last axis, so match
    # them rather than silently accepting other axes.
    if axis != -1 and axis != output.ndim - 1:
        raise ValueError(
            "Only axis=-1 is supported in sparse_categorical_crossentropy. "
            f"Received: axis={axis}"
        )

    if target.ndim == output.ndim and target.shape[-1] == 1:
        target = target.squeeze(-1)

    if len(output.shape) < 1:
        raise ValueError(
            "Argument `output` must be at least rank 1. "
            "Received: "
            f"output.shape={output.shape}"
        )
    if target.shape != output.shape[:-1]:
        raise ValueError(
            "Arguments `target` and `output` must have the same shape "
            "up until the last dimension: "
            f"target.shape={target.shape}, output.shape={output.shape}"
        )

    # Out of range classes give zero loss, as with a one hot target.
    valid = (target >= 0) & (target < output.shape[-1])
    target = mx.where(valid, target, 0)

    # mx.fast.cross_entropy raises on empty logits.
    if (
        from_logits
        and output.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and output.size > 0
    ):
        loss = mx.fast.cross_entropy(output, target)
        return mx.where(valid, loss, 0).astype(output.dtype)

    if from_logits:
        log_prob = log_softmax(output)
    else:
        output = output / output.sum(axis=-1, keepdims=True)
        output = mx.minimum(
            mx.maximum(output, config.epsilon()), 1 - config.epsilon()
        )
        log_prob = mx.log(output)

    loss = -mx.take_along_axis(log_prob, target[..., None], axis=-1).squeeze(-1)
    return mx.where(valid, loss, 0)


def binary_crossentropy(target, output, from_logits=False):
    target = convert_to_tensor(target)
    output = convert_to_tensor(output)
    if not is_float_dtype(output.dtype):
        output = cast(output, config.floatx())
    target = cast(target, output.dtype)

    if target.shape != output.shape:
        raise ValueError(
            "Arguments `target` and `output` must have the same shape. "
            "Received: "
            f"target.shape={target.shape}, output.shape={output.shape}"
        )

    if from_logits:
        return nn.losses.binary_cross_entropy(output, target, reduction="none")
    else:
        output = mx.minimum(
            mx.maximum(output, config.epsilon()), 1 - config.epsilon()
        )
        return -target * mx.log(output) - (1 - target) * mx.log(1 - output)


def _uses_channel_moments(x, axes):
    return (
        global_state.get_global_attribute(_FAST_KERNEL_GRADS)
        and _on_metal()
        and axes is not None
        and x.dtype == mx.float32
        and x.ndim > 1
        # The kernel has 32-bit indices.
        and _MIN_CHANNEL_MOMENTS_SIZE <= x.size < 2**31
        and _canonical_axes(x, axes) == list(range(x.ndim - 1))
    )


@functools.cache
def _channel_sums_kernel():
    return mx.fast.metal_kernel(
        name="channel_sums",
        input_names=["x", "offset"],
        output_names=["sums", "square_sums"],
        source="""
            uint channel = thread_position_in_grid.x;
            uint block = thread_position_in_grid.y;
            uint channels = x_shape[1];
            uint end = metal::min((block + 1) * 64, uint(x_shape[0]));
            float sum = 0;
            float square_sum = 0;
            for (uint row = block * 64; row < end; row++) {
                float value = x[row * channels + channel] - offset[channel];
                sum += value;
                square_sum += value * value;
            }
            sums[block * channels + channel] = sum;
            square_sums[block * channels + channel] = square_sum;
        """,
    )


def _mlx_channel_moments(x):
    axes = tuple(range(x.ndim - 1))
    return mx.mean(x, axis=axes), mx.var(x, axis=axes)


@mx.custom_function
def _channel_moments(x):
    """Mean and variance per channel, reading `x` only once."""
    x = x.reshape(-1, x.shape[-1])
    rows, channels = x.shape
    # Subtract about the mean, so that the squares don't cancel. This stride
    # doesn't take the same pixel of every image.
    offset = mx.mean(x[:: rows // 61 + 1], axis=0)
    blocks = math.ceil(rows / 64)
    sums, square_sums = _channel_sums_kernel()(
        inputs=[x, offset],
        output_shapes=[(blocks, channels)] * 2,
        output_dtypes=[mx.float32] * 2,
        grid=(channels, blocks, 1),
        threadgroup=(min(channels, 32), 1, 1),
    )
    mean = mx.sum(sums, axis=0) / rows
    variance = mx.sum(square_sums, axis=0) / rows - mx.square(mean)
    return offset + mean, mx.maximum(variance, 0)


# mlx cannot transform a metal_kernel.
@_channel_moments.vjp
def _channel_moments_vjp(x, cotangents, outputs):
    mean_cotangent, variance_cotangent = cotangents
    grad = mean_cotangent + 2 * variance_cotangent * (x - outputs[0])
    return grad / (x.size // x.shape[-1])


@_channel_moments.jvp
def _channel_moments_jvp(x, tangent):
    return tuple(mx.jvp(_mlx_channel_moments, [x], [tangent])[1])


@_channel_moments.vmap
def _channel_moments_vmap(x, axis):
    return mx.vmap(_mlx_channel_moments, in_axes=axis)(x), (0, 0)


def moments(x, axes, keepdims=False, synchronized=False):
    if synchronized:
        raise NotImplementedError(
            "Argument synchronized=True is not supported with MLX."
        )

    x = convert_to_tensor(x)
    # The dynamic range of float16 and bfloat16 is too limited for statistics,
    # so compute on float32 and cast back, matching the jax backend.
    need_cast = False
    ori_dtype = x.dtype
    if ori_dtype in (mx.float16, mx.bfloat16):
        need_cast = True
        x = x.astype(mx.float32)

    if _uses_channel_moments(x, axes):
        mean, variance = _channel_moments(x)
        if keepdims:
            shape = [1] * (x.ndim - 1) + [-1]
            mean, variance = mean.reshape(shape), variance.reshape(shape)
    else:
        mean = mx.mean(x, axis=axes, keepdims=keepdims)
        variance = mx.var(x, axis=axes, keepdims=keepdims)

    if need_cast:
        # float16 has a narrow range, so clip before casting back. bfloat16
        # shares float32's range, so it needs no clipping.
        if ori_dtype == mx.float16:
            fmin = mx.finfo(mx.float16).min
            fmax = mx.finfo(mx.float16).max
            mean = mx.clip(mean, fmin, fmax)
            variance = mx.clip(variance, fmin, fmax)
        mean = mean.astype(ori_dtype)
        variance = variance.astype(ori_dtype)

    return mean, variance


def batch_normalization(
    x, mean, variance, axis, offset=None, scale=None, epsilon=1e-3
):
    x = convert_to_tensor(x)
    mean = convert_to_tensor(mean)
    variance = convert_to_tensor(variance)
    shape = [1] * len(x.shape)
    shape[axis] = mean.shape[0]
    mean = mx.reshape(mean, shape)
    variance = mx.reshape(variance, shape)

    inv = mx.rsqrt(variance + epsilon)
    if scale is not None:
        scale = convert_to_tensor(scale)
        scale = mx.reshape(scale, shape)
        inv = inv * scale

    res = -mean * inv
    if offset is not None:
        offset = convert_to_tensor(offset)
        offset = mx.reshape(offset, shape)
        res = res + offset

    return mx.add(x * inv, res)


def _canonical_axes(x, axis):
    if not isinstance(axis, (list, tuple)):
        axis = [axis]
    return sorted(canonicalize_axis(a, x.ndim) for a in axis)


def _normalization_operands(x, weights, axis):
    # The mlx kernels normalize the last axis with 1-D weights, so the axes
    # are moved to the end and flattened. None falls back to the composed op.
    size = math.prod(x.shape[a] for a in axis)
    flat_weights = []
    for weight in weights:
        if weight is None:
            flat_weights.append(None)
        elif weight.size == size:
            flat_weights.append(mx.reshape(weight, (size,)))
        else:
            return None
    kept = [d for d in range(x.ndim) if d not in axis]
    perm = kept + list(axis)
    x = mx.transpose(x, perm)
    flat_x = mx.reshape(x, x.shape[: len(kept)] + (size,))
    return flat_x, flat_weights, x.shape, perm


def _restore_normalization_output(outputs, shape, perm):
    outputs = mx.reshape(outputs, shape)
    return mx.transpose(outputs, [perm.index(d) for d in range(len(perm))])


def rms_normalization(x, scale=None, axis=-1, epsilon=None):
    if x.ndim == 0:
        # A scalar is normalized as a single element, like the composed op.
        x = mx.expand_dims(x, 0)
    axis = _canonical_axes(x, axis)
    operands = _normalization_operands(x, (scale,), axis) if axis else None
    if operands is None:
        rrms = mx.rsqrt(
            mx.mean(mx.square(x), axis=axis, keepdims=True) + epsilon
        )
        outputs = x * rrms
        if scale is not None:
            outputs = outputs * scale
        return outputs
    flat_x, (scale,), shape, perm = operands
    outputs = mx.fast.rms_norm(flat_x, scale, epsilon)
    return _restore_normalization_output(outputs, shape, perm)


def layer_normalization(x, gamma=None, beta=None, axis=-1, epsilon=None):
    axis = _canonical_axes(x, axis)
    operands = _normalization_operands(x, (gamma, beta), axis) if axis else None
    if operands is None:
        mean = mx.mean(x, axis=axis, keepdims=True)
        variance = mx.var(x, axis=axis, keepdims=True)
        inv = mx.rsqrt(variance + epsilon)
        if gamma is not None:
            inv = inv * gamma
        res = -mean * inv
        if beta is not None:
            res = res + beta
        return x * inv + res
    flat_x, (gamma, beta), shape, perm = operands
    outputs = mx.fast.layer_norm(flat_x, gamma, beta, epsilon)
    return _restore_normalization_output(outputs, shape, perm)


def ctc_loss(target, output, target_length, output_length, mask_index=0):
    # Ref: https://github.com/google-deepmind/optax
    # optax.ctc_loss_with_forward_probs
    target = convert_to_tensor(target, dtype="int32")
    output = convert_to_tensor(output)
    target_length = convert_to_tensor(target_length, "int32")
    output_length = convert_to_tensor(output_length, "int32")
    batch_size, max_input_length, num_classes = output.shape
    batch_size, max_label_length = target.shape
    log_epsilon = -1e5

    # Ensure that the dtype promotion behavior matchs that of `tf.nn.ctc_loss`
    dtype = result_type(output.dtype, "float32")
    dtype = to_mlx_dtype(standardize_dtype(dtype))
    output = cast(output, dtype)

    def _lengths_to_paddings(lengths, max_length):
        indices = mx.arange(max_length).reshape(
            (1,) * lengths.ndim + (max_length,)
        )
        lengths = mx.expand_dims(lengths, axis=-1)
        elem_valid = indices < lengths
        return mx.logical_not(elem_valid)

    target_paddings = _lengths_to_paddings(target_length, max_label_length)
    output_paddings = _lengths_to_paddings(output_length, max_input_length)
    target_paddings = target_paddings.astype(output.dtype)
    output_paddings = output_paddings.astype(output.dtype)

    logprobs = log_softmax(output)
    label_lengths = max_label_length - mx.sum(target_paddings, axis=1).astype(
        mx.int32
    )

    # repeat[b, n] == 1.0 when label[b, n] == label[b, n+1].
    repeat = (target[:, :-1] == target[:, 1:]).astype(mx.float32)
    repeat = mx.pad(repeat, ((0, 0), (0, 1)))

    logprobs_phi = logprobs[:, :, mask_index : mask_index + 1]  # [B, T, 1]
    logprobs_phi = mx.transpose(logprobs_phi, (1, 0, 2))  # [T, B, 1]

    _one_hot = one_hot(target, num_classes=num_classes)  # [B, N, K]
    logprobs_emit = mx.einsum("btk,bnk->btn", logprobs, _one_hot)
    logprobs_emit = mx.transpose(logprobs_emit, (1, 0, 2))  # [T, B, N]

    # [B, N]
    logalpha_phi_init = (
        mx.ones((batch_size, max_label_length + 1), dtype=output.dtype)
        * log_epsilon
    )
    logalpha_phi_init[:, 0] = 0.0
    logalpha_emit_init = (
        mx.ones((batch_size, max_label_length), dtype=output.dtype)
        * log_epsilon
    )

    def update_phi_score(phi, added_score):
        # Update `phi[:, 1:]`` with adding `added_score` in log space.
        return mx.concatenate(
            [phi[:, :1], mx.logaddexp(phi[:, 1:], added_score)], axis=-1
        )

    def loop_body(prev, x):
        prev_phi, prev_emit = prev
        # emit-to-phi epsilon transition, except if the next label is repetition
        prev_phi_orig = prev_phi
        prev_phi = update_phi_score(prev_phi, prev_emit + log_epsilon * repeat)

        logprob_emit, logprob_phi, pad = x

        # phi-to-emit transition
        next_emit = mx.logaddexp(
            prev_phi[:, :-1] + logprob_emit, prev_emit + logprob_emit
        )
        # self-loop transition
        next_phi = prev_phi + logprob_phi
        # emit-to-phi blank transition only when the next label is repetition
        next_phi = update_phi_score(
            next_phi, prev_emit + logprob_phi + log_epsilon * (1.0 - repeat)
        )

        pad = pad.reshape((batch_size, 1))
        next_emit = pad * prev_emit + (1.0 - pad) * next_emit
        next_phi = pad * prev_phi_orig + (1.0 - pad) * next_phi

        return (next_phi, next_emit), (next_phi, next_emit)

    xs = (logprobs_emit, logprobs_phi, output_paddings.transpose((1, 0)))

    _, (logalpha_phi, logalpha_emit) = scan(
        loop_body, (logalpha_phi_init, logalpha_emit_init), xs
    )

    # last row needs to be updated with the last epsilon transition
    logalpha_phi_last = update_phi_score(logalpha_phi[-1], logalpha_emit[-1])
    logalpha_phi[-1] = logalpha_phi_last

    # extract per_seq_loss
    # [B, N+1]
    _one_hot = one_hot(label_lengths, num_classes=max_label_length + 1)
    per_seq_loss = -mx.einsum("bn,bn->b", logalpha_phi_last, _one_hot)
    return per_seq_loss


def _ctc_greedy_decode(
    inputs,
    sequence_lengths,
    merge_repeated=True,
    mask_index=None,
):
    inputs = convert_to_tensor(inputs)
    sequence_lengths = convert_to_tensor(sequence_lengths, dtype="int32")
    batch_size, max_length, num_classes = inputs.shape

    if mask_index is None:
        mask_index = num_classes - 1

    indices = mx.argmax(inputs, axis=-1).astype(
        mx.int32
    )  # mlx argmax outputs uint32
    scores = mx.max(inputs, axis=-1)

    seqlen_mask = mx.arange(max_length)[None, :]
    seqlen_mask = seqlen_mask >= sequence_lengths[:, None]

    indices = mx.where(seqlen_mask, mask_index, indices)
    scores = mx.where(seqlen_mask, 0.0, scores)

    if merge_repeated:
        repeat_mask = indices[:, 1:] == indices[:, :-1]
        repeat_mask = mx.pad(repeat_mask, ((0, 0), (1, 0)))
        indices = mx.where(repeat_mask, mask_index, indices)

    # We set to -1 for blank labels
    invalid_mask = indices == mask_index
    indices = mx.where(invalid_mask, -1, indices)

    # We rearrange the indices by moving `mask_index` to the end of the array
    order = mx.expand_dims(mx.arange(max_length), axis=0)  # [1, N]
    order = mx.tile(order, (batch_size, 1))  # [B, N]
    order = mx.where(invalid_mask, max_length, order)
    order = mx.argsort(order, axis=-1)
    indices = mx.take_along_axis(indices, order, axis=-1)

    scores = -mx.sum(scores, axis=1)[:, None]
    indices = mx.expand_dims(indices, axis=0)
    return indices, scores


def _unique_2d(arr, size=None, fill_value=0, return_inverse=True):
    if arr.ndim != 2:
        raise ValueError(
            f"Invalid dimension: {arr.ndim}"
            "unique_2d only supports 2 dimensional arrays"
        )

    n, width = arr.shape
    if n == 0:
        rows = 0 if size is None else size
        unique_vals = mx.full((rows, width), fill_value, dtype=arr.dtype)
        if return_inverse:
            return unique_vals, mx.zeros((0,), dtype=mx.int32)
        return unique_vals

    # The lexicographic row sort puts equal rows next to each other and marks
    # each group start, which is the same ordering the host side sorted set
    # used to give.
    order, sorted_arr, is_new, new_pos, _ = _unique_prepare(arr, 2)
    unique_vals = mx.take(sorted_arr, new_pos, axis=0)

    if size is not None:
        pad_rows = size - unique_vals.shape[0]
        if pad_rows > 0:
            padding = mx.full(
                (pad_rows, width), fill_value, dtype=unique_vals.dtype
            )
            unique_vals = mx.concatenate([unique_vals, padding])

    if return_inverse:
        # Counting the group starts numbers every sorted row with the row of
        # unique_vals it came from, and order carries those numbers back to
        # the positions the rows had in arr.
        group = mx.cumsum(is_new.astype(mx.int32)) - 1
        inverse = mx.zeros((n,), dtype=mx.int32)
        inverse[order] = group
        return unique_vals, inverse
    return unique_vals


def _ctc_beam_search_decode(
    inputs,
    sequence_lengths,
    beam_width=100,
    top_paths=1,
    mask_index=None,
):
    inputs = convert_to_tensor(inputs)
    sequence_lengths = convert_to_tensor(sequence_lengths)

    batch_size, max_seq_len, num_classes = inputs.shape
    inputs = log_softmax(inputs)
    seqlen_mask = mx.arange(max_seq_len)[None, :] >= sequence_lengths[:, None]

    if mask_index is None:
        mask_index = num_classes - 1

    # mx.argsort has no order parameter to break ties, so flip the inputs and
    # mask_index and flip the classes back, matching the tensorflow backend.
    inputs = flip(inputs, axis=2)
    mask_index = num_classes - mask_index - 1

    _pad = -1

    init_paths = mx.full(
        (batch_size, 2 * beam_width, max_seq_len), _pad, dtype=mx.int32
    )

    num_init_paths = builtins.min(num_classes, beam_width)
    max_classes = mx.argsort(inputs[:, 0], axis=1)[:, -num_init_paths:].astype(
        mx.int32
    )
    init_classes = mx.where(max_classes == mask_index, _pad, max_classes)
    init_paths[:, :num_init_paths, 0] = init_classes

    init_scores = mx.full(
        (batch_size, 2 * beam_width), -mx.inf, dtype=inputs.dtype
    )
    init_scores[:, :num_init_paths] = mx.take_along_axis(
        inputs[:, 0], max_classes, axis=1
    )
    init_masked = init_paths[:, :, 0] == _pad

    def _extend_paths(paths, scores, masked, x):
        paths = mx.repeat(paths, num_classes, axis=0)
        scores = mx.repeat(scores, num_classes)
        masked = mx.repeat(masked, num_classes)

        path_tail_index = mx.argmax(paths == _pad, axis=1).astype(mx.int32)
        paths_arange = mx.arange(2 * beam_width * num_classes)
        path_tails = paths[paths_arange, path_tail_index - 1]
        path_tails = mx.where(path_tail_index == 0, _pad, path_tails)

        classes = mx.arange(num_classes)
        classes[mask_index] = _pad
        classes = mx.tile(classes, 2 * beam_width)

        prev_masked = masked
        masked = classes == _pad

        masked_repeat = ~prev_masked & (path_tails == classes)
        classes = mx.where(masked_repeat, _pad, classes)
        paths = (
            paths.at[paths_arange, path_tail_index]
            .multiply(0)
            .at[paths_arange, path_tail_index]
            .add(classes)
        )

        x = mx.tile(x, 2 * beam_width)
        scores = scores + x

        return paths, scores, masked

    def _merge_scores(unique_inverse, scores):
        scores_max = mx.max(scores)
        scores_exp = mx.exp(scores - scores_max)
        scores = mx.zeros_like(scores).at[unique_inverse].add(scores_exp)
        scores = mx.log(scores) + scores_max
        return scores

    def _prune_paths(paths, scores, masked):
        paths, unique_inverse = _unique_2d(
            paths,
            return_inverse=True,
            size=2 * num_classes * beam_width,
            fill_value=_pad,
        )
        if len(unique_inverse.shape) >= 2:
            unique_inverse = mx.squeeze(unique_inverse, axis=1)

        emit_scores = mx.where(masked, -mx.inf, scores)
        mask_scores = mx.where(masked, scores, -mx.inf)

        emit_scores = _merge_scores(unique_inverse, emit_scores)
        mask_scores = _merge_scores(unique_inverse, mask_scores)

        total_scores = mx.logaddexp(emit_scores, mask_scores)
        top_indices = mx.argsort(total_scores)[-beam_width:]

        paths = paths[top_indices]
        emit_scores = emit_scores[top_indices]
        mask_scores = mask_scores[top_indices]

        paths = mx.tile(paths, (2, 1))
        scores = mx.concatenate([emit_scores, mask_scores])
        masked = mx.concatenate(
            [
                mx.zeros(beam_width, dtype=mx.bool_),
                mx.ones(beam_width, dtype=mx.bool_),
            ]
        )

        return paths, scores, masked

    def _decode_step(paths, scores, masked, x):
        paths, scores, masked = _extend_paths(paths, scores, masked, x)
        paths, scores, masked = _prune_paths(paths, scores, masked)
        return paths, scores, masked

    def _step(prev, x):
        paths, scores, masked = prev
        x, seqlen_mask = x

        new_paths, new_scores, new_masked = _decode_step(
            paths, scores, masked, x
        )

        # Keep old values where seqlen_mask is True
        mask_expanded = (
            seqlen_mask[..., None]
            if seqlen_mask.ndim < paths.ndim
            else seqlen_mask
        )
        paths = mx.where(mask_expanded, paths, new_paths)
        scores = mx.where(mask_expanded, scores, new_scores)
        masked = mx.where(mask_expanded, masked, new_masked)
        return (paths, scores, masked), None

    def _decode_batch(
        init_paths, init_scores, init_masked, inputs, seqlen_mask
    ):
        paths, scores, masked = (init_paths, init_scores, init_masked)
        for i in range(len(inputs) - 1):
            (paths, scores, masked), _ = _step(
                (paths, scores, masked), (inputs[i + 1], seqlen_mask[i + 1])
            )

        paths, unique_inverse = _unique_2d(
            paths,
            return_inverse=True,
            size=2 * num_classes * beam_width,
            fill_value=_pad,
        )
        if len(unique_inverse.shape) >= 2:
            unique_inverse = mx.squeeze(unique_inverse, axis=1)
        scores = _merge_scores(unique_inverse, scores)

        top_indices = mx.argsort(scores)[-top_paths:][::-1]
        paths = paths[top_indices]
        scores = scores[top_indices]

        return paths, scores

    def _decode_batch_loop(
        init_paths, init_scores, init_masked, inputs, seqlen_mask
    ):
        batch_size = init_paths.shape[0]
        all_paths = []
        all_scores = []

        for b in range(batch_size):
            paths, scores = _decode_batch(
                init_paths[b],
                init_scores[b],
                init_masked[b],
                inputs[b],
                seqlen_mask[b],
            )
            all_paths.append(paths)
            all_scores.append(scores)

        return mx.stack(all_paths), mx.stack(all_scores)

    paths, scores = _decode_batch_loop(
        init_paths, init_scores, init_masked, inputs, seqlen_mask
    )

    # convert classes back to the correct indices
    paths = mx.where(paths == _pad, _pad, num_classes - paths - 1)
    paths = mx.transpose(paths, [1, 0, 2])
    return paths, scores


def ctc_decode(
    inputs,
    sequence_lengths,
    strategy="greedy",
    beam_width=100,
    top_paths=1,
    merge_repeated=True,
    mask_index=0,
):
    inputs = convert_to_tensor(inputs)
    dtype = result_type(inputs.dtype, "float32")
    inputs = cast(inputs, dtype)

    if strategy == "greedy":
        return _ctc_greedy_decode(
            inputs,
            sequence_lengths,
            merge_repeated=merge_repeated,
            mask_index=mask_index,
        )
    elif strategy == "beam_search":
        return _ctc_beam_search_decode(
            inputs,
            sequence_lengths,
            beam_width=beam_width,
            top_paths=top_paths,
            mask_index=mask_index,
        )
    else:
        raise ValueError(
            f"Invalid strategy {strategy}. Supported values are "
            "'greedy' and 'beam_search'."
        )


def psnr(x1, x2, max_val):
    x1 = convert_to_tensor(x1)
    x2 = convert_to_tensor(x2)
    if x1.shape != x2.shape:
        raise ValueError(
            f"Input shapes {x1.shape} and {x2.shape} must "
            "match for PSNR calculation. "
        )

    max_val = convert_to_tensor(max_val, dtype=x2.dtype)
    mse = mx.mean(mx.square(x1 - x2))
    psnr = 20 * mx.log10(max_val) - 10 * mx.log10(mse)
    return psnr


def _get_large_negative(dtype):
    return mx.array(-0.7 * mx.finfo(dtype).max, dtype=dtype)


def _apply_masks(logits, mask, is_causal):
    if mask is None and not is_causal:
        return logits

    combined_mask = mx.ones_like(logits).astype(mx.bool_)
    if mask is not None:
        combined_mask = mx.logical_and(combined_mask, mask)

    if is_causal:
        T, S = logits.shape[2], logits.shape[3]
        mask = mx.tril(mx.ones((T, S), dtype=mx.bool_))
        mask = mask[None, None, :, :]
        combined_mask = mx.logical_and(combined_mask, mask)

    padded_logits = mx.where(
        combined_mask, logits, _get_large_negative(logits.dtype)
    )
    return padded_logits


def _dot_product_attention(query, key, value, bias, mask, is_causal, scale):
    # The encoded output follows the keras promotion lattice, e.g. mixing
    # bfloat16 and float16 inputs yields float32.
    original_dtype = to_mlx_dtype(
        result_type(query.dtype, key.dtype, value.dtype)
    )
    # Run the contraction in a single common dtype so mixed-precision inputs do
    # not hit a dtype mismatch in the einsum.
    query = query.astype(original_dtype)
    key = key.astype(original_dtype)
    value = value.astype(original_dtype)
    logits_dtype = mx.float32
    logits = mx.einsum("BTNH,BSNH->BNTS", query, key)
    logits = logits.astype(logits_dtype)
    logits *= mx.array(scale, dtype=logits.dtype)
    if bias is not None:
        logits = (logits + bias).astype(logits.dtype)

    padded_logits = _apply_masks(logits, mask, is_causal)
    # Softmax and it is always carried out in fp32.
    padded_logits = padded_logits.astype(mx.float32)
    probs = softmax(padded_logits, axis=-1).astype(original_dtype)
    encoded = mx.einsum("BNTS,BSNH->BTNH", probs, value)
    encoded = encoded.astype(original_dtype)
    return encoded


# mlx runs queries up to this length on a vector kernel that has no vjp.
_SDPA_VECTOR_MAX_QUERY_LEN = 8


def _flash_attention(query, key, value, bias, mask, is_causal, scale):
    # mlx's fused kernel wants the heads on axis 1, keras carries them on
    # axis 2.
    dtype = to_mlx_dtype(result_type(query.dtype, key.dtype, value.dtype))
    q = mx.swapaxes(query.astype(dtype), 1, 2)
    k = mx.swapaxes(key.astype(dtype), 1, 2)
    v = mx.swapaxes(value.astype(dtype), 1, 2)

    user_mask = mask is not None
    if user_mask:
        mask = convert_to_tensor(mask).astype(mx.bool_)
    # mlx aligns its "causal" mask to the bottom right and keras to the top
    # left, so the string only fits when the query and key lengths match.
    T, S = q.shape[2], k.shape[2]
    if is_causal and (mask is not None or bias is not None or T != S):
        causal = mx.tril(mx.ones((T, S), dtype=mx.bool_))
        mask = causal if mask is None else mx.logical_and(mask, causal)
        is_causal = False

    if bias is not None:
        # The kernel takes one additive mask, so fold the mask into the bias.
        fused_mask = convert_to_tensor(bias).astype(dtype)
        if mask is not None:
            fused_mask = mx.where(mask, fused_mask, _get_large_negative(dtype))
    else:
        fused_mask = "causal" if is_causal else mask
    if T <= _SDPA_VECTOR_MAX_QUERY_LEN and (
        fused_mask is None or isinstance(fused_mask, str)
    ):
        # The maskless vector kernel has no vjp, an explicit mask routes the
        # gradient to a kernel that has one. Remove once mlx adds the vjp.
        fused_mask = mx.ones((T, S), dtype=mx.bool_)
        if is_causal:
            fused_mask = mx.tril(fused_mask)

    encoded = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=fused_mask
    )
    if user_mask:
        # The Metal kernel zeroes or skews a fully masked row where the manual
        # path spreads it evenly, so give such rows the mean of the values.
        mean_v = mx.mean(v.astype(mx.float32), axis=2, keepdims=True)
        mean_v = mx.repeat(mean_v, q.shape[1] // v.shape[1], axis=1)
        attended = mx.any(mask, axis=-1, keepdims=True)
        encoded = mx.where(attended, encoded, mean_v.astype(dtype))
    return mx.swapaxes(encoded, 1, 2).astype(dtype)


def dot_product_attention(
    query,
    key,
    value,
    bias=None,
    mask=None,
    scale=None,
    is_causal=False,
    flash_attention=None,
    attn_logits_soft_cap=None,
):
    query = convert_to_tensor(query)
    key = convert_to_tensor(key)
    value = convert_to_tensor(value)

    if len(query.shape) != 4:
        raise ValueError(
            "`dot_product_attention` only supports 4D inputs. "
            f"Received: query.shape={query.shape}, key.shape={key.shape}, "
            f"value.shape={value.shape}."
        )
    # Grouped-query and multi-query attention. When the query has more heads
    # than the key and value, repeat the key and value heads so each query head
    # is paired with the head of its group. Ref: jax.nn.dot_product_attention.
    num_query_heads = query.shape[2]
    num_kv_heads = key.shape[2]
    if num_query_heads != num_kv_heads:
        if num_kv_heads == 0 or num_query_heads % num_kv_heads != 0:
            raise ValueError(
                "The number of query heads must be a multiple of the number "
                "of key/value heads. Received: "
                f"num_query_heads={num_query_heads}, "
                f"num_key_value_heads={num_kv_heads}."
            )

    H = key.shape[-1]
    # Keep the default a python float, the fused kernel takes a scalar.
    scale = (1.0 / math.sqrt(H)) if scale is None else scale
    if flash_attention is None:
        # A bias would be rounded to the input dtype inside the kernel.
        dtype = result_type(query.dtype, key.dtype, value.dtype)
        flash_attention = (
            bias is None
            and dtype in ("float16", "bfloat16", "float32")
            and not isinstance(scale, mx.array)
        )
    if flash_attention:
        return _flash_attention(
            query, key, value, bias, mask, is_causal, float(scale)
        )
    if num_query_heads != num_kv_heads:
        repeats = num_query_heads // num_kv_heads
        key = mx.repeat(key, repeats, axis=2)
        value = mx.repeat(value, repeats, axis=2)
    return _dot_product_attention(
        query, key, value, bias, mask, is_causal, scale
    )


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    x = convert_to_tensor(input)
    k = standardize_tuple(kernel_size, 2, "kernel_size")
    d = standardize_tuple(dilation, 2, "dilation")
    p = standardize_tuple(padding, 2, "padding", allow_zero=True)
    s = standardize_tuple(stride, 2, "stride")

    N, C, _, _ = x.shape
    if p[0] > 0 or p[1] > 0:
        x = mx.pad(x, ((0, 0), (0, 0), (p[0], p[0]), (p[1], p[1])))

    oH = (x.shape[2] - (k[0] - 1) * d[0] - 1) // s[0] + 1
    oW = (x.shape[3] - (k[1] - 1) * d[1] - 1) // s[1] + 1

    i0 = (mx.arange(oH) * s[0])[:, None]
    j0 = (mx.arange(oW) * s[1])[None, :]
    rows = mx.broadcast_to(i0, (oH, oW)).reshape(-1)
    cols = mx.broadcast_to(j0, (oH, oW)).reshape(-1)

    cols_out = []
    for idx in range(k[0]):
        for jdx in range(k[1]):
            cols_out.append(x[:, :, rows + idx * d[0], cols + jdx * d[1]])
    # (N, C, kH * kW, oH * oW) -> (N, C * kH * kW, oH * oW)
    patches = mx.stack(cols_out, axis=2)
    return patches.reshape(N, C * k[0] * k[1], oH * oW)


def fold(x, output_size, kernel_size, dilation=1, padding=0, stride=1):
    x = convert_to_tensor(x)
    oH, oW = standardize_tuple(output_size, 2, "output_size")
    kH, kW = standardize_tuple(kernel_size, 2, "kernel_size")
    dH, dW = standardize_tuple(dilation, 2, "dilation")
    pH, pW = standardize_tuple(padding, 2, "padding", allow_zero=True)
    sH, sW = standardize_tuple(stride, 2, "stride")

    N, CKK, _ = x.shape
    C = CKK // (kH * kW)
    nH = (oH + 2 * pH - dH * (kH - 1) - 1) // sH + 1
    nW = (oW + 2 * pW - dW * (kW - 1) - 1) // sW + 1

    x = mx.reshape(x, (N, C, kH, kW, nH, nW))
    oH_pad = oH + 2 * pH
    oW_pad = oW + 2 * pW

    # Scatter-add the overlapping patches using flat spatial indices.
    output = mx.zeros((N, C, oH_pad * oW_pad), dtype=x.dtype)
    for i in range(kH):
        for j in range(kW):
            h_idx = i * dH + mx.arange(nH) * sH
            w_idx = j * dW + mx.arange(nW) * sW
            lin = (h_idx[:, None] * oW_pad + w_idx[None, :]).reshape(-1)
            src = x[:, :, i, j, :, :].reshape(N, C, nH * nW)
            output = output.at[:, :, lin].add(src)

    output = output.reshape(N, C, oH_pad, oW_pad)
    if pH > 0 or pW > 0:
        output = output[:, :, pH : oH_pad - pH, pW : oW_pad - pW]
    return output


def depth_to_space(x, block_size, data_format="channels_last"):
    x = convert_to_tensor(x)
    if data_format == "channels_last":
        n, h, w, c = x.shape
        new_c = c // (block_size**2)
        x = mx.reshape(x, (n, h, w, block_size, block_size, new_c))
        x = mx.transpose(x, (0, 1, 3, 2, 4, 5))
        x = mx.reshape(x, (n, h * block_size, w * block_size, new_c))
    else:
        n, c, h, w = x.shape
        new_c = c // (block_size**2)
        x = mx.reshape(x, (n, new_c, block_size, block_size, h, w))
        x = mx.transpose(x, (0, 1, 4, 2, 5, 3))
        x = mx.reshape(x, (n, new_c, h * block_size, w * block_size))
    return x


def space_to_depth(x, block_size, data_format="channels_last"):
    x = convert_to_tensor(x)
    if data_format == "channels_last":
        n, h, w, c = x.shape
        new_h = h // block_size
        new_w = w // block_size
        x = mx.reshape(x, (n, new_h, block_size, new_w, block_size, c))
        x = mx.transpose(x, (0, 1, 3, 2, 4, 5))
        x = mx.reshape(x, (n, new_h, new_w, c * block_size**2))
    else:
        n, c, h, w = x.shape
        new_h = h // block_size
        new_w = w // block_size
        x = mx.reshape(x, (n, c, new_h, block_size, new_w, block_size))
        x = mx.transpose(x, (0, 1, 3, 5, 2, 4))
        x = mx.reshape(x, (n, c * block_size**2, new_h, new_w))
    return x


def _compute_adaptive_pooling_gather_indices(
    input_dim, output_size, big_window
):
    window_starts = mx.floor(
        (mx.arange(output_size) * input_dim) / output_size
    ).astype(mx.int32)
    window_ends = mx.ceil(
        (mx.arange(1, output_size + 1) * input_dim) / output_size
    ).astype(mx.int32)
    window_sizes = window_ends - window_starts
    is_big = window_sizes == big_window

    small_window = big_window - 1
    small_pool_len = input_dim - small_window + 1
    small_indices = window_starts
    big_indices = window_starts + small_pool_len
    return mx.where(is_big, big_indices, small_indices)


def _strided_view_1d(x, window_size):
    # Sliding windows of `window_size` over axis 1, gathered because
    # mx.as_strided has no vmap. Returns (n, out, window_size, c).
    _, length, _ = x.shape
    out = length - window_size + 1
    idx = mx.arange(out)[:, None] + mx.arange(window_size)[None, :]
    return x[:, idx, :]


def _adaptive_pool_axis(x, output_size, mode):
    # Pool the (n, length, c) tensor along axis 1 down to `output_size`.
    length = x.shape[1]
    small, big = compute_adaptive_pooling_window_sizes(length, output_size)
    gather = _compute_adaptive_pooling_gather_indices(length, output_size, big)
    reduce_fn = mx.mean if mode == "average" else mx.max
    small_pool = reduce_fn(_strided_view_1d(x, small), axis=2)
    big_pool = reduce_fn(_strided_view_1d(x, big), axis=2)
    combined = mx.concatenate([small_pool, big_pool], axis=1)
    return combined[:, gather, :]


def _adaptive_pool1d_impl(inputs, output_size, mode, data_format):
    if isinstance(output_size, int):
        output_size = (output_size,)
    if data_format == "channels_first":
        inputs = mx.transpose(inputs, (0, 2, 1))
    out = _adaptive_pool_axis(inputs, output_size[0], mode)
    if data_format == "channels_first":
        out = mx.transpose(out, (0, 2, 1))
    return out


def _adaptive_pool2d_impl(inputs, output_size, mode, data_format):
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    if data_format == "channels_first":
        inputs = mx.transpose(inputs, (0, 2, 3, 1))

    n, h, w, c = inputs.shape
    out_h, out_w = output_size

    x_h = mx.transpose(inputs, (0, 2, 1, 3)).reshape(n * w, h, c)
    pooled_h = _adaptive_pool_axis(x_h, out_h, mode)
    pooled_h = pooled_h.reshape(n, w, out_h, c)
    pooled_h = mx.transpose(pooled_h, (0, 2, 1, 3))

    x_w = pooled_h.reshape(n * out_h, w, c)
    out = _adaptive_pool_axis(x_w, out_w, mode).reshape(n, out_h, out_w, c)

    if data_format == "channels_first":
        out = mx.transpose(out, (0, 3, 1, 2))
    return out


def _adaptive_pool3d_impl(inputs, output_size, mode, data_format):
    if isinstance(output_size, int):
        output_size = (output_size, output_size, output_size)
    if data_format == "channels_first":
        inputs = mx.transpose(inputs, (0, 2, 3, 4, 1))

    n, d, h, w, c = inputs.shape
    out_d, out_h, out_w = output_size

    x_d = mx.transpose(inputs, (0, 2, 3, 1, 4)).reshape(n * h * w, d, c)
    pooled_d = _adaptive_pool_axis(x_d, out_d, mode).reshape(n, h, w, out_d, c)
    pooled_d = mx.transpose(pooled_d, (0, 3, 1, 2, 4))

    x_h = mx.transpose(pooled_d, (0, 1, 3, 2, 4)).reshape(n * out_d * w, h, c)
    pooled_h = _adaptive_pool_axis(x_h, out_h, mode).reshape(
        n, out_d, w, out_h, c
    )
    pooled_h = mx.transpose(pooled_h, (0, 1, 3, 2, 4))

    x_w = pooled_h.reshape(n * out_d * out_h, w, c)
    out = _adaptive_pool_axis(x_w, out_w, mode).reshape(
        n, out_d, out_h, out_w, c
    )

    if data_format == "channels_first":
        out = mx.transpose(out, (0, 4, 1, 2, 3))
    return out


def _adaptive_pool(inputs, output_size, mode, data_format):
    inputs = convert_to_tensor(inputs)
    data_format = standardize_data_format(data_format)
    dims = inputs.ndim - 2
    if dims == 1:
        return _adaptive_pool1d_impl(inputs, output_size, mode, data_format)
    if dims == 2:
        return _adaptive_pool2d_impl(inputs, output_size, mode, data_format)
    if dims == 3:
        return _adaptive_pool3d_impl(inputs, output_size, mode, data_format)
    raise ValueError("adaptive pooling supports only 1D/2D/3D")


def adaptive_average_pool(inputs, output_size, data_format=None):
    return _adaptive_pool(inputs, output_size, "average", data_format)


def adaptive_max_pool(inputs, output_size, data_format=None):
    return _adaptive_pool(inputs, output_size, "max", data_format)
