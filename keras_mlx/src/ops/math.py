import math as python_math

import mlx.core as mx
import numpy as np

from keras.src.backend.common import result_type
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import canonicalize_axis
from keras_mlx.src.ops.core import cast
from keras_mlx.src.ops.core import convert_to_tensor
from keras_mlx.src.ops.core import int_dtype_of_size
from keras_mlx.src.ops.core import promote_to_float
from keras_mlx.src.ops.core import scatter_update
from keras_mlx.src.ops.core import to_mlx_dtype
from keras_mlx.src.ops.numpy import _convert_non_scalars
from keras_mlx.src.ops.numpy import _result_dtype


def _segment_reduction_fn(data, segment_ids, reduction_method, num_segments):
    data = convert_to_tensor(data)
    segment_ids = convert_to_tensor(segment_ids)

    if num_segments is None:
        num_segments = int(mx.max(segment_ids).item()) + 1
    else:
        num_segments = int(num_segments)

    mask = (segment_ids >= 0) & (segment_ids < num_segments)
    # Pack out of range segment_ids into index 0 and then handle below.
    safe_segment_ids = mx.where(mask, segment_ids, 0)

    # expand mask dimensions to match data dimensions
    for i in range(1, len(data.shape)):
        mask = mx.expand_dims(mask, axis=i)

    data_shape = list(data.shape)
    data_shape[0] = num_segments

    is_int = "int" in standardize_dtype(data.dtype)

    ids = safe_segment_ids[:, None]
    if reduction_method == "max":
        # -inf overflows when cast to an integer dtype, so use the dtype min.
        fill = (
            np.iinfo(standardize_dtype(data.dtype)).min if is_int else -mx.inf
        )
        masked_data = mx.where(mask, data, fill)
        result = mx.full(data_shape, fill, dtype=data.dtype)
        result = scatter_update(result, ids, masked_data, "max")
    elif reduction_method == "min":
        fill = np.iinfo(standardize_dtype(data.dtype)).max if is_int else mx.inf
        masked_data = mx.where(mask, data, fill)
        result = mx.full(data_shape, fill, dtype=data.dtype)
        result = scatter_update(result, ids, masked_data, "min")
    elif reduction_method == "prod":
        masked_data = mx.where(mask, data, 1)
        result = mx.ones(data_shape, dtype=data.dtype)
        result = scatter_update(result, ids, masked_data, "mul")
    else:  # sum
        masked_data = mx.where(mask, data, 0)
        result = mx.zeros(data_shape, dtype=data.dtype)
        result = scatter_update(result, ids, masked_data, "add")

    return result


def segment_sum(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduction_fn(data, segment_ids, "sum", num_segments)


def segment_max(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduction_fn(data, segment_ids, "max", num_segments)


def segment_min(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduction_fn(data, segment_ids, "min", num_segments)


def segment_prod(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduction_fn(data, segment_ids, "prod", num_segments)


def cdist(x, y):
    x, y = promote_to_float(x, y)
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError("`cdist` inputs must have rank >= 2")
    if x.shape[-1] != y.shape[-1]:
        raise ValueError("Last dimension of inputs to `cdist` must match")
    diff = mx.expand_dims(x, axis=-2) - mx.expand_dims(y, axis=-3)
    return mx.sqrt(mx.sum(diff * diff, axis=-1))


def erfc(x):
    x = convert_to_tensor(x)
    dtype = result_type(x.dtype, float)
    # Chebyshev approximation from Numerical Recipes with fractional
    # error below 1.2e-7 everywhere, unlike 1 - erf(x), which loses all
    # precision in the tail.
    x = x.astype(mx.float32)
    # mx.abs has a zero subgradient at exactly zero, which would zero the
    # erfc gradient there. The where based absolute value keeps it.
    z = mx.where(x >= 0, x, -x)
    t = 1 / (1 + z / 2)
    poly = -1.26551223 + t * (
        1.00002368
        + t
        * (
            0.37409196
            + t
            * (
                0.09678418
                + t
                * (
                    -0.18628806
                    + t
                    * (
                        0.27886807
                        + t
                        * (
                            -1.13520398
                            + t
                            * (1.48851587 + t * (-0.82215223 + t * 0.17087277))
                        )
                    )
                )
            )
        )
    )
    result = t * mx.exp(-mx.square(z) + poly)
    return mx.where(x >= 0, result, 2 - result).astype(to_mlx_dtype(dtype))


def top_k(x, k, sorted=True, is_stable=True):
    # default to sorted=True to match other backends
    x = convert_to_tensor(x)
    if k > x.shape[-1]:
        raise ValueError(
            "`k` must be less than or equal to the size of the last "
            f"dimension of `x` ({x.shape[-1]}). Received: k={k}"
        )
    if mx.issubdtype(x.dtype, mx.integer):
        # Negation wraps unsigned ints and leaves the signed minimum in place,
        # so rank by bitwise not, which reverses the order without overflow.
        ranked = mx.bitwise_invert(x)
    elif mx.issubdtype(x.dtype, mx.floating):
        # With negative magnitudes flipped, the int view sorts in IEEE
        # total order.
        int_dtype = int_dtype_of_size(x.dtype)
        bits = x.view(int_dtype)
        magnitude = mx.array(mx.iinfo(int_dtype).max, dtype=int_dtype)
        ranked = mx.bitwise_invert(mx.where(bits < 0, bits ^ magnitude, bits))
    else:
        ranked = mx.negative(x)
    if is_stable:
        # mx.argsort is stable, so ranking the whole axis breaks ties by the
        # lower index the way the other backends do. mx.argpartition makes no
        # such promise, which is why it only serves the unstable path.
        indices = mx.argsort(ranked, axis=-1)[..., :k]
    else:
        # argpartition requires kth < size, so clamp when k equals the last
        # dimension.
        kth = min(k, x.shape[-1] - 1)
        indices = mx.argpartition(ranked, kth, axis=-1)[..., :k]
        if sorted:
            order = mx.argsort(
                mx.take_along_axis(ranked, indices, axis=-1), axis=-1
            )
            indices = mx.take_along_axis(indices, order, axis=-1)

    # The indices come from x, keep mlx from differentiating them.
    indices = mx.stop_gradient(indices)
    values = mx.take_along_axis(x, indices, axis=-1)
    return values, indices.astype(mx.int32)


def in_top_k(targets, predictions, k):
    targets = convert_to_tensor(targets, dtype="int32")
    predictions = convert_to_tensor(predictions)
    preds_at_label = mx.take_along_axis(
        predictions, mx.expand_dims(targets, axis=-1), axis=-1
    )
    # nan should not be considered as a large probability.
    preds_at_label = mx.where(
        mx.isnan(preds_at_label), -float("inf"), preds_at_label
    )
    rank = 1 + mx.sum(predictions > preds_at_label, axis=-1)
    return rank <= k


def logsumexp(x, axis=None, keepdims=False):
    x = convert_to_tensor(x)
    # Ints would subtract the max in the int dtype and wrap around.
    x = promote_to_float(x)
    if x.size == 0:
        # mlx rejects empty input, jax reduces it to -inf.
        out_shape = mx.sum(x, axis, keepdims).shape
        return mx.full(out_shape, -mx.inf, dtype=x.dtype)
    return mx.logsumexp(x, axis, keepdims)


def extract_sequences(x, sequence_length, sequence_stride):
    x = convert_to_tensor(x)

    *batch_shape, signal_length = x.shape
    frames = max((signal_length - sequence_length) // sequence_stride + 1, 0)
    N = python_math.prod(batch_shape)
    x = mx.as_strided(
        x,
        shape=(N, frames, sequence_length),
        strides=(signal_length, sequence_stride, 1),
    )
    return x.reshape(*batch_shape, frames, sequence_length)


def _get_complex_tensor_from_tuple(x):
    if not isinstance(x, (tuple, list)) or len(x) != 2:
        raise ValueError(
            "Input `x` should be a tuple of two tensors - real and imaginary."
            f"Received: x={x}"
        )
    real, imag = x
    real = convert_to_tensor(real)
    imag = convert_to_tensor(imag)
    # Check shapes.
    if real.shape != imag.shape:
        raise ValueError(
            "Input `x` should be a tuple of two tensors - real and imaginary."
            "Both the real and imaginary parts should have the same shape. "
            f"Received: x[0].shape = {real.shape}, x[1].shape = {imag.shape}"
        )
    # Ensure dtype is float.
    if not mx.issubdtype(real.dtype, mx.floating) or not mx.issubdtype(
        imag.dtype, mx.floating
    ):
        raise ValueError(
            "At least one tensor in input `x` is not of type float."
            f"Received: x={x}."
        )
    complex_input = mx.add(real, 1j * imag)
    return complex_input


def fft(x):
    x = _get_complex_tensor_from_tuple(x)
    complex_output = mx.fft.fft(x)
    return mx.real(complex_output), mx.imag(complex_output)


def fft2(x):
    x = _get_complex_tensor_from_tuple(x)
    complex_output = mx.fft.fft2(x)
    return mx.real(complex_output), mx.imag(complex_output)


def ifft2(x):
    x = _get_complex_tensor_from_tuple(x)
    complex_output = mx.fft.ifft2(x)
    return mx.real(complex_output), mx.imag(complex_output)


def rfft(x, fft_length=None):
    x = convert_to_tensor(x)
    complex_output = mx.fft.rfft(x, n=fft_length)
    return mx.real(complex_output), mx.imag(complex_output)


def irfft(x, fft_length=None):
    x = _get_complex_tensor_from_tuple(x)
    real_output = mx.fft.irfft(x, n=fft_length)
    return real_output


def _create_sliding_windows(x, window_size, step):
    batch_size, signal_length, _ = x.shape
    num_windows = (signal_length - window_size) // step + 1

    # create indices for all windows
    indices = mx.arange(window_size)
    window_starts = mx.arange(num_windows) * step

    # create a mesh of indices for all windows
    # shape: (num_windows, window_size)
    indices_mesh = indices[None, :] + window_starts[:, None]

    batch_idx = mx.arange(batch_size)[:, None, None]
    indices_mesh = indices_mesh[None, :, :]

    return x[batch_idx, indices_mesh]


def _stft(x, window, nperseg, noverlap, nfft, axis=-1):
    # Ref: jax.scipy.signal.stft
    axis = canonicalize_axis(axis, x.ndim)
    result_dtype = mx.complex64

    if x.size == 0:
        return mx.zeros(x.shape, result_dtype)

    x = mx.moveaxis(x, axis, -1)

    if nfft < nperseg:
        raise ValueError("nfft must be greater than or equal to nperseg.")
    if noverlap >= nperseg:
        raise ValueError("noverlap must be less than nperseg.")

    *batch_shape, signal_length = x.shape
    if nperseg == 1 and noverlap == 0:
        result = x[..., None]
    else:
        step = nperseg - noverlap
        batch_shape = list(batch_shape)
        x = x.reshape((python_math.prod(batch_shape), signal_length, 1))

        result = _create_sliding_windows(x, nperseg, step)
        result = result.reshape(*batch_shape, result.shape[1], result.shape[2])

    win_shape = (1,) * len(batch_shape) + (1, nperseg)
    result = window.reshape(win_shape) * result
    result = mx.fft.rfft(mx.real(result), n=nfft, axis=-1)

    result = result.astype(result_dtype)
    result = mx.moveaxis(result, -1, axis)
    return result


def _padded_window(window, sequence_length, l_pad, r_pad, dtype):
    if window is None:
        return mx.ones(sequence_length + l_pad + r_pad, dtype=dtype)
    if isinstance(window, str):
        if window not in {"hann", "hamming"}:
            raise ValueError(
                "If a string is passed to `window`, it must be one of "
                f'`"hann"`, `"hamming"`. Received: window={window}'
            )
        if sequence_length < 1:
            raise ValueError(
                "`sequence_length` must be at least 1. "
                f"Received: sequence_length={sequence_length}"
            )
        window_fn = np.hanning if window == "hann" else np.hamming
        # Drop the last sample for a periodic window, except at length 1 where
        # that leaves 0 for hann.
        win = np.ones(1)
        if sequence_length > 1:
            win = window_fn(sequence_length + 1)[:-1]
    else:
        win = window
    win = convert_to_tensor(win, dtype=dtype)
    if len(win.shape) != 1 or win.shape[-1] != sequence_length:
        raise ValueError(
            "The shape of `window` must be equal to (sequence_length,). "
            f"Received: window shape={win.shape}"
        )
    return mx.pad(win, [[l_pad, r_pad]])


def stft(
    x, sequence_length, sequence_stride, fft_length, window="hann", center=True
):
    if standardize_dtype(x.dtype) not in {"float32", "float64"}:
        raise TypeError(
            "Invalid input type. Expected `float32` or `float64`. "
            f"Received: input type={x.dtype}"
        )
    if fft_length < sequence_length:
        raise ValueError(
            "`fft_length` must equal or larger than `sequence_length`. "
            f"Received: sequence_length={sequence_length}, "
            f"fft_length={fft_length}"
        )
    x = convert_to_tensor(x)

    if center:
        widths = [(0, 0)] * (x.ndim - 1) + [(fft_length // 2, fft_length // 2)]
        x = mx.pad(x, widths, mode="reflect")

    l_pad = (fft_length - sequence_length) // 2
    r_pad = fft_length - sequence_length - l_pad

    win = _padded_window(window, sequence_length, l_pad, r_pad, x.dtype)

    result = _stft(
        x,
        window=win,
        nperseg=(sequence_length + l_pad + r_pad),
        noverlap=(sequence_length + l_pad + r_pad - sequence_stride),
        nfft=fft_length,
    )
    result = mx.swapaxes(result, -2, -1)
    return mx.real(result), mx.imag(result)


def _overlap_and_add(x, step_size):
    # Ref: jax.scipy.signal.istft. Sums (..., frames, frame_length) frames
    # spaced step_size < frame_length apart into a (..., output_size) signal.
    if x.ndim < 2:
        raise ValueError("Input must have (..., frames, frame_length) shape.")

    *batch_shape, nframes, segment_len = x.shape
    flat_batchsize = python_math.prod(batch_shape)
    x = x.reshape((flat_batchsize, nframes, segment_len))
    output_size = step_size * (nframes - 1) + segment_len
    nstep_per_segment = 1 + (segment_len - 1) // step_size

    # Here, we use shorter notation for axes.
    # B: batch_size, N: nframes, S: nstep_per_segment,
    # T: segment_len divided by S

    padded_segment_len = nstep_per_segment * step_size
    x = mx.pad(x, ((0, 0), (0, 0), (0, padded_segment_len - segment_len)))
    x = x.reshape((flat_batchsize, nframes, nstep_per_segment, step_size))

    # Reinterpret the flattened array with a shrunk axis so padding pushes the
    # last elements of each row to the next row's head, like tf overlap_and_add.
    x = x.transpose((0, 2, 1, 3))  # x: (B, S, N, T)
    x = mx.pad(x, ((0, 0), (0, 0), (0, nframes), (0, 0)))  # x: (B, S, N*2, T)
    shrinked = x.shape[2] - 1
    x = x.reshape((flat_batchsize, -1))
    x = x[:, : (nstep_per_segment * shrinked * step_size)]
    x = x.reshape((flat_batchsize, nstep_per_segment, shrinked * step_size))

    # Finally, sum shifted segments, and truncate results to the output_size.
    x = x.sum(axis=1)[:, :output_size]
    return x.reshape(tuple(batch_shape) + (-1,))


def _istft(
    Zxx,
    window,
    nperseg,
    noverlap,
    nfft,
    time_axis=-1,
    freq_axis=-2,
):
    # Ref: jax.scipy.signal.istft
    if Zxx.ndim < 2:
        raise ValueError("Input stft must be at least 2d!")
    freq_axis = canonicalize_axis(freq_axis, Zxx.ndim)
    time_axis = canonicalize_axis(time_axis, Zxx.ndim)

    if freq_axis == time_axis:
        raise ValueError("Must specify differing time and frequency axes!")
    if nperseg < 1:
        raise ValueError("nperseg must be a positive integer")
    if nfft < nperseg:
        raise ValueError(
            f"FFT length ({nfft}) must be longer than nperseg ({nperseg})."
        )
    if noverlap >= nperseg:
        raise ValueError("noverlap must be less than nperseg.")

    nstep = nperseg - noverlap

    # Rearrange axes if necessary
    if time_axis != Zxx.ndim - 1 or freq_axis != Zxx.ndim - 2:
        outer_idxs = tuple(
            idx for idx in range(Zxx.ndim) if idx not in {time_axis, freq_axis}
        )
        Zxx = mx.transpose(Zxx, outer_idxs + (freq_axis, time_axis))

    # Perform IFFT
    xsubs = mx.fft.irfft(Zxx, axis=-2, n=nfft)[..., :nperseg, :]

    # Assumes window is already an array
    if len(window.shape) != 1:
        raise ValueError("window must be 1-D")
    if window.shape[0] != nperseg:
        raise ValueError(f"window must have length of {nperseg}")
    xsubs *= window.sum()  # This takes care of the 'spectrum' scaling

    # make window broadcastable over xsubs
    window = mx.expand_dims(window, (*range(xsubs.ndim - 2), -1))
    x = _overlap_and_add((xsubs * window).swapaxes(-2, -1), nstep)
    window_squared = mx.repeat((window * window), xsubs.shape[-1], axis=-1)
    norm = _overlap_and_add(window_squared.swapaxes(-2, -1), nstep)

    x /= mx.where(norm > 1e-10, norm, 1.0)

    # Put axes back
    if x.ndim > 1:
        if time_axis != Zxx.ndim - 1:
            if freq_axis < time_axis:
                time_axis -= 1
            x = mx.moveaxis(x, -1, time_axis)

    return x


def istft(
    x,
    sequence_length,
    sequence_stride,
    fft_length,
    length=None,
    window="hann",
    center=True,
):
    x = _get_complex_tensor_from_tuple(x)
    dtype = mx.real(x).dtype

    if len(x.shape) < 2:
        raise ValueError(
            f"Input `x` must have at least 2 dimensions. "
            f"Received shape: {x.shape}"
        )

    expected_output_len = fft_length + sequence_stride * (x.shape[-2] - 1)
    l_pad = (fft_length - sequence_length) // 2
    r_pad = fft_length - sequence_length - l_pad

    win = _padded_window(window, sequence_length, l_pad, r_pad, dtype)

    x = _istft(
        x,
        window=win,
        nperseg=(sequence_length + l_pad + r_pad),
        noverlap=(sequence_length + l_pad + r_pad - sequence_stride),
        nfft=fft_length,
        time_axis=-2,
        freq_axis=-1,
    )

    # scale
    x = x / win.sum() if window is not None else x / sequence_stride

    start = 0 if center is False else fft_length // 2
    if length is not None:
        end = start + length
    elif center is True:
        # Counting back from the expected length rather than from the end of
        # the array. A negative index would be -0 when fft_length is 0 or 1,
        # which empties the slice instead of keeping everything.
        end = expected_output_len - (fft_length // 2)
    else:
        end = expected_output_len
    return x[..., start:end]


def rsqrt(x):
    x = promote_to_float(x)
    return mx.rsqrt(x)


def erf(x):
    x = promote_to_float(x)
    return mx.erf(x)


def erfinv(x):
    x = promote_to_float(x)
    return mx.erfinv(x)


# Lanczos coefficients for g = 7, the standard nine term set. mlx has no
# lgamma primitive, so lgamma and the incomplete gamma below use these.
_LANCZOS_G = 7.0
_LANCZOS_COEFFICIENTS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)
# A traced graph cannot stop once terms stop moving the sum as Numerical Recipes
# does, so use a fixed count. 200 holds float32 accuracy up to a of about 1000.
_GAMMAINC_ITERATIONS = 200
# From this a on, the uniform expansion near x == a is more accurate in
# float32 than the iterations.
_GAMMAINC_EXPANSION_MIN_A = 128.0
# The relative distance of x from a that the series in the expansion cover.
_GAMMAINC_EXPANSION_WIDTH = 0.3
# The order 0 and order 1 terms of the expansion as series in eta.
_GAMMAINC_EXPANSION_C0 = (
    -1 / 3,
    1 / 12,
    -2 / 135,
    1 / 864,
    1 / 2835,
    -139 / 777600,
)
_GAMMAINC_EXPANSION_C1 = (-1 / 540, -1 / 288)
# Where the Stirling series takes over from the direct difference below.
_STIRLING_THRESHOLD = 8.0


def _lgamma(x):
    # Lanczos approximation of log(gamma(x)), valid for x > 0 and well inside
    # what float32 can resolve.
    z = x - 1.0
    series = _LANCZOS_COEFFICIENTS[0]
    for offset, coefficient in enumerate(_LANCZOS_COEFFICIENTS[1:], start=1):
        series = series + coefficient / (z + offset)
    t = z + _LANCZOS_G + 0.5
    log_t = mx.log(t)
    # (z + 0.5) * log_t - t, factored so it does not overflow before x does.
    return (
        0.5 * python_math.log(2.0 * python_math.pi)
        + (z + 0.5 - t / log_t) * log_t
        + mx.log(series)
    )


def lgamma(x):
    x = convert_to_tensor(x)
    dtype = result_type(x.dtype, float)
    x = cast(x, "float32")
    reflect = x < 0.5
    positive = _lgamma(mx.where(reflect, 1.0 - x, x))
    # The distance to the nearest integer keeps sin exact for large |x|. The
    # branch not taken gets 0.5 so its log, and the gradient, stay finite.
    frac = mx.where(reflect, x - mx.round(x), 0.5)
    log_sin = mx.log(mx.abs(mx.sin(python_math.pi * frac)))
    reflected = python_math.log(python_math.pi) - log_sin - positive
    result = mx.where(reflect, reflected, positive)
    result = mx.where(mx.isinf(x), mx.inf, result)
    return cast(result, dtype)


def _log_gamma_prefactor(a, x):
    # Log of x ** a * exp(-x) / gamma(a + 1).
    large = a > _STIRLING_THRESHOLD
    delta = mx.where(large, x, a) - a
    ratio = mx.maximum(delta / a, 2.0**-24 - 1.0)
    scaled = a * mx.log1p(ratio) - delta
    stirling = (
        -0.5 * mx.log(2.0 * python_math.pi * a)
        - 1.0 / (12.0 * a)
        + 1.0 / (360.0 * a**3)
    )
    direct = a * mx.log(x) - x - _lgamma(a + 1.0)
    return mx.where(large, scaled + stirling, direct)


def _lower_gamma_series(a, x):
    # Series for the lower incomplete gamma divided by the prefactor, which
    # converges quickly while x sits below a + 1.
    ap = a
    term = 1.0
    total = term
    for _ in range(_GAMMAINC_ITERATIONS):
        ap = ap + 1.0
        term = term * x / ap
        total = total + term
    return total


def _upper_gamma_fraction(a, x):
    # Modified Lentz evaluation of the continued fraction for the upper
    # incomplete gamma, which takes over once x reaches a + 1. The guards keep
    # a denominator from collapsing to zero mid iteration.
    tiny = 1e-30
    # In this order b stays nonzero when a + 1 rounds to a.
    b = (x - a) + 1.0
    c = mx.zeros_like(b) + 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, _GAMMAINC_ITERATIONS + 1):
        an = -i * (i - a)
        b = b + 2.0
        d = an * d + b
        d = mx.where(mx.abs(d) < tiny, tiny, d)
        c = b + an / c
        c = mx.where(mx.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        h = h * d * c
    return h


def _gammainc_expansion(a, x):
    # Temme's uniform expansion, the first two orders in 1 / a. The series
    # in mu and eta replace closed forms that cancel in float32 near x == a.
    mu = (x - a) / a
    # (mu - log1p(mu)) / mu ** 2 as a series in mu.
    g = mx.zeros_like(mu)
    for k in reversed(range(14)):
        g = (-1.0) ** k / (k + 2) + mu * g
    eta = mu * mx.sqrt(2.0 * g)
    c0 = mx.zeros_like(eta)
    for coefficient in reversed(_GAMMAINC_EXPANSION_C0):
        c0 = coefficient + eta * c0
    c1 = mx.zeros_like(eta)
    for coefficient in reversed(_GAMMAINC_EXPANSION_C1):
        c1 = coefficient + eta * c1
    tail = mx.exp(-a * mu * mu * g) / mx.sqrt(2.0 * python_math.pi * a)
    return 0.5 * erfc(-mu * mx.sqrt(a * g)) - tail * (c0 + c1 / a)


def gammainc(x1, x2):
    x1, x2 = _convert_non_scalars(x1, x2)
    dtype = result_type(_result_dtype(x1, x2), float)
    # mlx has no incomplete gamma primitive. All branches are evaluated for
    # every element because a traced graph cannot take only one of them, and
    # float32 holds the intermediate products each branch needs.
    a = convert_to_tensor(x1, mx.float32)
    x = convert_to_tensor(x2, mx.float32)
    # The branches not taken and the edges patched below get inputs the math
    # is finite on, so they cannot put a nan in the gradient.
    finite_a = mx.where(mx.isinf(a), 1.0, a)
    finite_x = mx.where((x == 0) | mx.isinf(x), 1.0, x)
    use_expansion = (finite_a >= _GAMMAINC_EXPANSION_MIN_A) & (
        mx.abs(finite_x - finite_a) <= _GAMMAINC_EXPANSION_WIDTH * finite_a
    )
    # Only x is replaced, so a scalar a is not broadcast in the iterations.
    safe_a = finite_a
    safe_x = mx.where(use_expansion, finite_a, finite_x)
    prefactor = mx.exp(_log_gamma_prefactor(safe_a, safe_x))
    use_series = safe_x < safe_a + 1.0
    # 1. Below a + 1 the series gives the lower tail directly.
    series_x = mx.where(use_series, safe_x, 0.0)
    series = _lower_gamma_series(safe_a, series_x) * prefactor
    # 2. At or above it the fraction gives the upper tail, so take the
    # complement.
    fraction_x = mx.where(use_series, safe_a + 1.0, safe_x)
    # The prefactor divides by gamma(a + 1), so multiply the fraction by a.
    fraction = (
        1.0 - _upper_gamma_fraction(safe_a, fraction_x) * safe_a * prefactor
    )
    out = mx.where(use_series, series, fraction)
    # 3. For large a near x the fixed iteration count is too short, so use
    # the expansion there.
    expansion = _gammainc_expansion(
        mx.where(use_expansion, finite_a, _GAMMAINC_EXPANSION_MIN_A),
        mx.where(use_expansion, finite_x, _GAMMAINC_EXPANSION_MIN_A),
    )
    out = mx.where(use_expansion, expansion, out)
    # The logarithm above is not finite at the edges of the domain. Later
    # patches take precedence, and the invalid inputs come last.
    out = mx.where(mx.isinf(x) & (a > 0), 1.0, out)
    out = mx.where(mx.isinf(a) & (x < mx.inf), 0.0, out)
    out = mx.where((x == 0) & (a > 0), 0.0, out)
    out = mx.where((a == 0) & (x > 0), 1.0, out)
    invalid = mx.isnan(a) | mx.isnan(x) | (a < 0) | (x < 0)
    invalid = invalid | ((a == 0) & (x == 0)) | (mx.isinf(a) & mx.isinf(x))
    out = mx.where(invalid, mx.nan, out)
    return out.astype(to_mlx_dtype(dtype))


def logdet(x):
    from keras_mlx.src.ops.numpy import slogdet

    # slogdet is more numerically stable than log(det(x)) and avoids NaN for
    # negative determinants.
    return slogdet(x)[1]
