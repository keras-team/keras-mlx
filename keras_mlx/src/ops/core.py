import builtins
import contextlib
import functools
import multiprocessing
import re
import threading
import warnings

import ml_dtypes
import mlx.core as mx
import numpy as np

from keras.src import tree
from keras.src.backend.common import KerasVariable as Variable
from keras.src.backend.common import dtypes
from keras.src.backend.common import global_state
from keras.src.backend.common import result_type
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import slice_along_axis
from keras.src.backend.common.backend_utils import standardize_argnums
from keras.src.backend.common.keras_tensor import KerasTensor
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.backend.common.stateless_scope import get_stateless_scope
from keras.src.backend.common.symbolic_scope import SymbolicScope
from keras.src.utils.backend_utils import in_grain_data_pipeline

try:
    import h5py
except ImportError:
    h5py = None

# Set per thread while a model is traced for `keras_mlx.export`.
_TRACING_EXPORT = "mlx_tracing_export"
# Set per thread once a gradient that an export would replace is computed.
_CUSTOM_GRADIENT_USED = "mlx_custom_gradient_used"

MLX_DTYPES = {
    "float16": mx.float16,
    "float32": mx.float32,
    "uint8": mx.uint8,
    "uint16": mx.uint16,
    "uint32": mx.uint32,
    "int8": mx.int8,
    "int16": mx.int16,
    "int32": mx.int32,
    "bfloat16": mx.bfloat16,
    "bool": mx.bool_,
    "complex64": mx.complex64,
}
# keras only allows x64_mode "off" on mlx, so 64-bit dtypes are capped to
# 32 bits like on jax.
MLX_DTYPES.update(
    {
        dtype: MLX_DTYPES[capped]
        for dtype, capped in dtypes.BIT64_TO_BIT32_DTYPE.items()
    }
)
# The same cap for arrays that are already 64-bit. mlx has no complex128.
_CAPPED_MLX_DTYPES = {
    getattr(mx, dtype): MLX_DTYPES[dtype]
    for dtype in dtypes.BIT64_TO_BIT32_DTYPE
    if hasattr(mx, dtype)
}
_CAPPED_NUMPY_DTYPES = {
    np.dtype(dtype): capped
    for dtype, capped in dtypes.BIT64_TO_BIT32_DTYPE.items()
}
# The numpy dtype to cast a 64-bit numpy array to when a dtype is given.
# mlx casts float32 to bfloat16 itself.
_NUMPY_CAST_DTYPES = {
    mlx_dtype: "float32" if dtype == "bfloat16" else dtype
    for dtype, mlx_dtype in MLX_DTYPES.items()
    if dtype not in dtypes.BIT64_TO_BIT32_DTYPE
}
# Name and limits of the integer dtypes.
_INT_LIMITS = {
    dtype: (name, mx.iinfo(dtype).min, mx.iinfo(dtype).max)
    for name, dtype in MLX_DTYPES.items()
    if "int" in name and name not in dtypes.BIT64_TO_BIT32_DTYPE
}


def to_mlx_dtype(dtype):
    if isinstance(dtype, mx.Dtype):
        return _CAPPED_MLX_DTYPES.get(dtype, dtype)
    standardized_dtype = MLX_DTYPES.get(standardize_dtype(dtype), None)
    if standardized_dtype is None:
        raise ValueError(f"Unsupported dtype for MLX: {dtype}")
    return standardized_dtype


def _is_h5py_dataset(obj):
    return (
        type(obj).__module__.startswith("h5py.")
        and type(obj).__name__ == "Dataset"
    )


def _astype(x, dtype):
    if not mx.issubdtype(x.dtype, mx.inexact) or mx.issubdtype(
        dtype, mx.inexact
    ):
        return x.astype(dtype)
    # mlx sends the gradient through a float to int cast, jax and torch stop
    # it. Remove once mlx stops it too.
    x = mx.stop_gradient(x)
    if dtype not in _INT_LIMITS:
        return x.astype(dtype)
    # The CPU cast wraps floats that are out of range or nan. Saturate and
    # send nan to 0 like Metal and jax. Remove once the mlx CPU cast saturates.
    if mx.issubdtype(x.dtype, mx.complexfloating):
        x = mx.real(x)
    _, low, high = _INT_LIMITS[dtype]
    result = mx.clip(x, low, high).astype(dtype)
    result = mx.where(x >= high, high, result)
    return mx.where(mx.isnan(x), 0, result)


def _int_fits(x, mlx_dtype):
    limits = _INT_LIMITS.get(mlx_dtype)
    return limits is not None and limits[1] <= x <= limits[2]


def _check_python_int(x, mlx_dtype):
    if not _int_fits(x, mlx_dtype):
        name = _INT_LIMITS[mlx_dtype][0]
        raise OverflowError(f"Python integer {x} out of bounds for {name}")


def _wrap_python_int(x, mlx_dtype):
    # Wraps like a cast from a wider integer dtype.
    if mlx_dtype not in _INT_LIMITS or not isinstance(x, int):
        return x
    _, low, high = _INT_LIMITS[mlx_dtype]
    return (x - low) % (high - low + 1) + low


def _python_int_to_tensor(x, mlx_dtype):
    # mlx wraps a Python int that does not fit, jax raises.
    mlx_dtype = mlx_dtype or mx.int32
    if mlx_dtype in _INT_LIMITS:
        _check_python_int(x, mlx_dtype)
        return mx.array(x, dtype=mlx_dtype)
    # mlx cannot read an int past int64, so pass a float.
    return mx.array(float(x), dtype=mlx_dtype)


def _check_list_ints(values, mlx_dtype):
    # Check the Python values. An eval here would hang in a forked process.
    ints = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    if ints and mlx_dtype in _INT_LIMITS:
        _check_python_int(min(ints), mlx_dtype)
        _check_python_int(max(ints), mlx_dtype)


def _list_to_tensor(x, mlx_dtype):
    try:
        result = mx.array(x)
    except (ValueError, RuntimeError):
        values = tree.flatten(x)
        arrays = (np.generic, np.ndarray, mx.array)
        if not any(isinstance(v, arrays) for v in values):
            # mlx raises std::bad_cast for an int past int64.
            target = mlx_dtype or mx.int32
            if target in _INT_LIMITS:
                _check_list_ints(values, target)
                raise
            if not any(type(v) is int for v in values):
                raise
            floats = tree.map_structure(
                lambda v: float(v) if type(v) is int else v, x
            )
            return _list_to_tensor(floats, mlx_dtype)
        # mlx rejects lists that hold numpy values, and float64 arrays on
        # Metal.
        x = np.asarray(x)
        if mlx_dtype is not None or x.dtype.kind in "iuO":
            _check_list_ints(values, mlx_dtype or mx.int32)
        return convert_to_tensor(x, dtype=mlx_dtype)
    target = mlx_dtype or _CAPPED_MLX_DTYPES.get(result.dtype, result.dtype)
    if result.dtype == target:
        return result
    if mx.issubdtype(result.dtype, mx.integer):
        # mlx infers int64 for Python ints past int32.
        _check_list_ints(tree.flatten(x), target)
    return convert_to_tensor(result, dtype=target)


@contextlib.contextmanager
def thread_flag(name):
    """Set the global attribute `name` to `True`, for this thread only."""
    previous = global_state.get_global_attribute(name)
    global_state.set_global_attribute(name, True)
    try:
        yield
    finally:
        global_state.set_global_attribute(name, previous)


def convert_to_tensor(x, dtype=None, sparse=None, ragged=None):
    if sparse:
        raise ValueError("`sparse=True` is not supported with mlx backend")
    if ragged:
        raise ValueError("`ragged=True` is not supported with mlx backend")
    mlx_dtype = to_mlx_dtype(dtype) if dtype is not None else None

    if is_tensor(x):
        if mlx_dtype is None:
            mlx_dtype = _CAPPED_MLX_DTYPES.get(x.dtype)
            if mlx_dtype is None:
                return x
        elif x.dtype == mlx_dtype:
            return x
        if x.dtype == mx.float64:
            # Metal cannot read float64, so cast it on the CPU stream.
            with mx.stream(mx.cpu):
                return _astype(x, mlx_dtype)
        return _astype(x, mlx_dtype)

    if isinstance(x, Variable):
        if dtype and standardize_dtype(dtype) != x.dtype:
            return _astype(x.value, mlx_dtype)
        return x.value

    if isinstance(x, np.ndarray):
        capped = _CAPPED_NUMPY_DTYPES.get(x.dtype)
        if capped is not None:
            # Metal cannot load float64, and a cast to float32 first would
            # round values the dtype can hold. Cast in numpy.
            x = x.astype(_NUMPY_CAST_DTYPES.get(mlx_dtype, capped))
        # mlx 0.32 raises on negative stride numpy views like img[..., ::-1].
        # Remove once mlx copies them instead.
        if any(stride < 0 for stride in x.strides):
            x = np.ascontiguousarray(x)
        try:
            return mx.array(x, dtype=mlx_dtype)
        except RuntimeError:
            # mlx raises a bare std::bad_cast. to_mlx_dtype raises a
            # ValueError naming the dtype when it is not supported.
            to_mlx_dtype(x.dtype)
            raise

    if isinstance(x, (list, tuple)):
        return _list_to_tensor(x, mlx_dtype)

    if _is_h5py_dataset(x):
        if h5py is None:
            raise ImportError(
                "h5py must be installed in order to load HDF5 datasets."
            )
        # load h5py._hl.dataset.Dataset object with numpy
        x = np.array(x)

    if x is None:
        # this is needed for tracking
        # mlx.array returns a TypeError when called with None
        raise ValueError("mlx cannot convert `None` to array")

    if hasattr(x, "__array__"):
        # Framework tensors and variables such as a tf.Tensor or a tf
        # ResourceVariable cannot be passed to mx.array directly. Route them
        # through numpy so the float64 and bfloat16 handling above applies.
        return convert_to_tensor(np.asarray(x), dtype=dtype)

    if isinstance(x, int) and not isinstance(x, bool):
        return _python_int_to_tensor(x, mlx_dtype)
    return mx.array(x, dtype=mlx_dtype)


def convert_operand(x, dtype):
    # Like jax, a Python int that fits int32 but not the int dtype wraps into
    # it. One past int32 raises.
    if dtype is None or not isinstance(x, int) or isinstance(x, bool):
        return convert_to_tensor(x, dtype)
    mlx_dtype = to_mlx_dtype(dtype)
    if mlx_dtype in _INT_LIMITS and not _int_fits(x, mlx_dtype):
        _check_python_int(x, mx.int32)
        x = _wrap_python_int(x, mlx_dtype)
    return _python_int_to_tensor(x, mlx_dtype)


def convert_to_tensors(*xs):
    ys = [None] * len(xs)
    dtype = None
    for i, x in enumerate(xs):
        if not isinstance(x, (int, float, bool)):
            ys[i] = convert_to_tensor(x)
            dtype = ys[i].dtype
    # Floating point wins so scalars promote to dtype
    if dtype in (mx.float32, mx.float16, mx.bfloat16):
        for i, x in enumerate(xs):
            if ys[i] is None:
                ys[i] = convert_operand(x, dtype)
    # Bool loses against everything so scalars keep their type
    elif dtype == mx.bool_:
        for i, x in enumerate(xs):
            if ys[i] is None:
                ys[i] = convert_to_tensor(x)
    # Integral types keep their type except if the scalar is a float
    else:
        for i, x in enumerate(xs):
            if ys[i] is None:
                if isinstance(x, float):
                    ys[i] = convert_to_tensor(x)
                else:
                    ys[i] = convert_operand(x, dtype)

    return ys


def convert_to_numpy(x):
    # Copies, so the result never shares a buffer with mlx.
    if isinstance(x, mx.array):
        if x.dtype == mx.bfloat16:
            # mlx currently has an error passing bfloat16 array to numpy
            # upcast to float32 then downcast to bfloat16
            return np.array(x.astype(mx.float32)).astype(ml_dtypes.bfloat16)
    # np.array evaluates through the buffer protocol, no eval needed.
    return np.array(x)


def is_tensor(x):
    return isinstance(x, mx.array)


def shape(x):
    return tuple(x.shape)


def cast(x, dtype):
    return convert_to_tensor(x, dtype=dtype)


def promote_to_float(x, *others):
    # With several operands they promote together, as jax does for mixed
    # inputs, and a tuple comes back.
    x = convert_to_tensor(x)
    if others:
        others = [convert_to_tensor(o) for o in others]
        dtype = result_type(x.dtype, *[o.dtype for o in others])
        float_dtype = dtypes.promote_to_float_dtype(dtype)
        return tuple(cast(t, float_dtype) for t in (x, *others))
    if mx.issubdtype(x.dtype, mx.inexact):
        return x
    return cast(x, dtypes.promote_to_float_dtype(x.dtype))


def lapack_float(x):
    # The mlx lapack kernels reject the half precision types, so compute those
    # in float32. Returns the compute input and the dtype to cast back to.
    if x.dtype in (mx.bfloat16, mx.float16):
        return x.astype(mx.float32), x.dtype
    return x, x.dtype


def int_dtype_of_size(dtype):
    return {2: mx.int16, 4: mx.int32}[dtype.size]


# Shape / dtype inference util
def compute_output_spec(fn, *args, **kwargs):
    def has_none_shape(x):
        """Check for if a `KerasTensor` has dynamic shape."""
        if isinstance(x, KerasTensor):
            return None in x.shape
        return False

    def convert_keras_tensor_to_mlx(x, fill_value=None):
        """Convert `KerasTensor`s to `mlx.array`s."""
        if isinstance(x, KerasTensor):
            shape = list(x.shape)
            if fill_value:
                for i, e in enumerate(shape):
                    if e is None:
                        shape[i] = fill_value
            return mx.ones(shape, dtype=MLX_DTYPES[x.dtype])
        return x

    def convert_mlx_to_keras_tensor(x):
        """Convert `mlx.array`s to `KerasTensor`s."""
        if is_tensor(x):
            return KerasTensor(x.shape, standardize_dtype(x.dtype))
        return x

    def symbolic_call(fn, args, kwargs, fill_value):
        """Call `fn` to infer output shape and dtype."""
        arr_args, arr_kwargs = tree.map_structure(
            lambda x: convert_keras_tensor_to_mlx(x, fill_value),
            (args, kwargs),
        )
        return fn(*arr_args, **arr_kwargs)

    with StatelessScope(), SymbolicScope():
        outputs = symbolic_call(fn, args, kwargs, fill_value=83)

        none_in_shape = any(
            builtins.map(has_none_shape, tree.flatten((args, kwargs)))
        )
        if none_in_shape:
            outputs_1 = outputs
            outputs_2 = symbolic_call(fn, args, kwargs, fill_value=89)

            flat_out_1 = tree.flatten(outputs_1)
            flat_out_2 = tree.flatten(outputs_2)

            flat_out = []
            for x1, x2 in zip(flat_out_1, flat_out_2):
                shape = list(x1.shape)
                for i, e in enumerate(x2.shape):
                    if e != shape[i]:
                        shape[i] = None
                flat_out.append(KerasTensor(shape, standardize_dtype(x1.dtype)))
            outputs = tree.pack_sequence_as(outputs_1, flat_out)

        output_spec = tree.map_structure(convert_mlx_to_keras_tensor, outputs)
    return output_spec


def _run_all_branches(
    branches,
    select,
    mismatch="All branches should return outputs of the same kind",
):
    # MLX has no primitive for data-dependent control flow, so every branch
    # is evaluated and `select` picks between their outputs.
    scope = get_stateless_scope()
    if scope is None:
        outputs = [branch() for branch in branches]
    else:
        # Branches can assign variables, so each runs on its own copy of the
        # state and the assignments are selected like the outputs.
        before = scope.state_mapping
        outputs, states = [], []
        for branch in branches:
            scope.state_mapping = dict(before)
            outputs.append(branch())
            states.append(scope.state_mapping)
        scope.state_mapping = dict(before)
        for key in set().union(*states):
            values = [state.get(key, before.get(key)) for state in states]
            if all(value is values[0] for value in values):
                scope.state_mapping[key] = values[0]
            else:
                scope.state_mapping[key] = select(*values)

    def select_output(*values):
        # mx.where would broadcast mismatched shapes.
        specs = [
            (
                tuple(getattr(v, "shape", ())),
                v.dtype if isinstance(v, mx.array) else None,
            )
            for v in values
        ]
        shapes = {shape for shape, _ in specs}
        dtypes = {dtype for _, dtype in specs if dtype is not None}
        if len(shapes) > 1 or len(dtypes) > 1:
            raise ValueError(
                f"{mismatch} (struct, dtype and shape). Got {specs} instead."
            )
        return select(*values)

    return tree.map_structure(select_output, *outputs, none_is_leaf=False)


def cond(pred, true_fn, false_fn):
    try:
        pred_value = bool(pred)
    except ValueError:
        pred_value = None

    if pred_value is not None:
        # Eager execution. Only the taken branch is evaluated, matching the
        # semantics of every other backend's `cond`.
        return true_fn() if pred_value else false_fn()

    # Forcing `pred` to a concrete bool raised, which means we are being
    # traced by `mx.compile` or `mx.vmap`.
    return _run_all_branches(
        (true_fn, false_fn), lambda t, f: mx.where(pred, t, f)
    )


def vectorized_map(function, elements):
    # mx.vmap only takes mlx arrays in its input tree.
    elements = tree.map_structure(convert_to_tensor, elements)
    return mx.vmap(function)(elements)


# GPU scatter does not yet support complex64 for the input or updates, so
# it is scattered on the CPU stream.
_SCATTER_UNSUPPORTED_GPU_DTYPES = (mx.complex64,)


def scatter(indices, values, shape):
    # mlx raises on grads through scatter indices, which carry none.
    indices = mx.stop_gradient(convert_to_tensor(indices))
    values = convert_to_tensor(values)
    zeros = mx.zeros(shape, dtype=values.dtype)
    indices = tuple(indices[..., i] for i in range(indices.shape[-1]))
    stream = (
        mx.cpu
        if values.dtype in _SCATTER_UNSUPPORTED_GPU_DTYPES
        else mx.default_device()
    )
    with mx.stream(stream):
        zeros = zeros.at[indices].add(values)

    return zeros


def scatter_update(inputs, indices, updates, reduction=None):
    inputs = convert_to_tensor(inputs)
    indices = mx.stop_gradient(convert_to_tensor(indices))
    updates = convert_to_tensor(updates)
    indices = tuple(indices[..., i] for i in range(indices.shape[-1]))
    stream = (
        mx.cpu
        if inputs.dtype in _SCATTER_UNSUPPORTED_GPU_DTYPES
        else mx.default_device()
    )
    with mx.stream(stream):
        if reduction is None:
            # Copy so we do not mutate the caller's array or a Variable
            # buffer.
            inputs = mx.array(inputs)
            inputs[indices] = updates
        elif reduction == "add":
            inputs = inputs.at[indices].add(updates)
        elif reduction == "max":
            inputs = inputs.at[indices].maximum(updates)
        elif reduction == "min":
            inputs = inputs.at[indices].minimum(updates)
        elif reduction == "mul":
            inputs = inputs.at[indices].multiply(updates)
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")

    return inputs


def _normalize_start_indices(start_indices, inputs_shape, slice_shape):
    if isinstance(start_indices, (list, tuple)):
        indices = [
            i
            if isinstance(i, mx.array) and i.ndim == 0
            else mx.reshape(i, ())
            if isinstance(i, mx.array)
            else mx.array(i, dtype=mx.int32)
            for i in start_indices
        ]
        start_indices = (
            mx.stack(indices) if indices else mx.array([], dtype=mx.int32)
        )
    else:
        start_indices = convert_to_tensor(start_indices, dtype="int32")

    if start_indices.ndim == 0:
        start_indices = mx.reshape(start_indices, (1,))
    # Like `jax.lax.dynamic_slice`, a negative start counts from the end and
    # the slice is kept inside the input.
    rank = start_indices.shape[0]
    dims = mx.array(inputs_shape[:rank], dtype=mx.int32)
    sizes = mx.array(slice_shape[:rank], dtype=mx.int32)
    start_indices = mx.where(
        start_indices < 0, start_indices + dims, start_indices
    )
    return mx.clip(start_indices, 0, dims - sizes)


def slice(inputs, start_indices, shape):
    inputs = convert_to_tensor(inputs)
    if not isinstance(shape, (list, tuple)):
        shape = convert_to_tensor(shape, dtype="int32").tolist()
    else:
        shape = [i if isinstance(i, int) else i.item() for i in shape]
    # A length of -1 needs the start index on the host to size the output.
    if -1 not in shape and (
        isinstance(start_indices, mx.array)
        or any(isinstance(i, mx.array) for i in start_indices)
    ):
        # Reading a start index on the host would wait for the device.
        start_indices = _normalize_start_indices(
            start_indices, inputs.shape, shape
        )
        axes = tuple(range(start_indices.shape[0]))
        return mx.slice(inputs, start_indices, axes, shape)
    if not isinstance(start_indices, (list, tuple)):
        start_indices = convert_to_tensor(start_indices, dtype="int32").tolist()
    else:
        start_indices = [
            i if isinstance(i, int) else i.item() for i in start_indices
        ]
    # Same wrapping and clamping as the device path.
    start_indices = [
        start + dim if start < 0 else start
        for start, dim in zip(start_indices, inputs.shape)
    ]
    # A length of -1 means all remaining elements in that dimension.
    shape = [
        inputs.shape[i] - start_indices[i] if length == -1 else length
        for i, length in enumerate(shape)
    ]
    start_indices = [
        max(0, min(start, dim - length))
        for start, dim, length in zip(start_indices, inputs.shape, shape)
    ]
    slices = tuple(
        builtins.slice(start_index, start_index + length)
        for start_index, length in zip(start_indices, shape)
    )
    return inputs[slices]


def slice_update(inputs, start_indices, updates):
    inputs = convert_to_tensor(inputs)
    updates = convert_to_tensor(updates, dtype=inputs.dtype)

    start_indices = _normalize_start_indices(
        start_indices, inputs.shape, updates.shape
    )
    axes = tuple(range(start_indices.shape[0]))
    return mx.slice_update(
        inputs, updates, start_indices=start_indices, axes=axes
    )


def switch(index, branches, *operands):
    index = convert_to_tensor(index, "int32")
    index = mx.clip(index, 0, len(branches) - 1)
    operands = tuple(convert_to_tensor(o) for o in operands)
    try:
        index_value = index.item()
    except ValueError:
        index_value = None
    if index_value is not None:
        return branches[index_value](*operands)

    def select(*values):
        out = values[0]
        for i, value in enumerate(values[1:], 1):
            out = mx.where(index == i, value, out)
        return out

    return _run_all_branches(
        [functools.partial(branch, *operands) for branch in branches], select
    )


def tracing_export():
    return thread_flag(_TRACING_EXPORT)


class custom_function(mx.custom_function):
    """`mx.custom_function` that can be exported. mlx can't save a vjp."""

    def __init__(self, f):
        super().__init__(f)
        self._fun = f

    def __call__(self, *args):
        if not global_state.get_global_attribute(_TRACING_EXPORT):
            return super().__call__(*args)

        # mlx passes and returns new arrays, so in-place updates and masks
        # don't leak.
        def copy(x):
            return mx.array(x) if isinstance(x, mx.array) else x

        outputs = self._fun(*tree.map_structure(copy, args))
        return tree.map_structure(copy, outputs)

    def vjp(self, f):
        @functools.wraps(f)
        def wrapped(*args):
            global_state.set_global_attribute(_CUSTOM_GRADIENT_USED, True)
            return f(*args)

        return super().vjp(wrapped)


def uses_custom_gradient(fun, *args):
    """Return whether `fun` computes a gradient that mlx can't export."""
    global_state.set_global_attribute(_CUSTOM_GRADIENT_USED, False)
    # Traced, since `cond` and `while_loop` take other paths on real values.
    # mx.compile doesn't trace when it is disabled.
    try:
        mx.export_function(lambda event: None, fun, *args)
    except ValueError as e:
        # The trace is done when mlx refuses a custom function.
        if not re.search("Unable to .* primitive", str(e)):
            raise
    return global_state.get_global_attribute(_CUSTOM_GRADIENT_USED)


class UnboundedLoopError(ValueError):
    """A traced `while_loop` has no bound to unroll. The trainer catches it."""


@custom_function
def _stop_gradient_unless(pred, x):
    return x


@_stop_gradient_unless.vjp
def _stop_gradient_unless_vjp(primals, cotangent, output):
    # A stopped iteration can leave the domain of `body`, and the vjp of
    # `mx.where` lets that nan through.
    pred, _ = primals
    return mx.zeros_like(pred), mx.where(
        pred, cotangent, mx.zeros_like(cotangent)
    )


def _run_masked_iterations(cond, body, loop_vars, pred, iterations):
    # MLX has no loop primitive, so every iteration runs and the loop
    # variables stop changing once `pred` turns false.
    def step():
        # Guard what `body` reads, the loop and the scope variables.
        inputs = tree.map_structure(
            lambda v: _stop_gradient_unless(pred, v), loop_vars
        )
        scope = get_stateless_scope()
        state = {} if scope is None else dict(scope.state_mapping)
        guarded = {
            key: _stop_gradient_unless(pred, value)
            for key, value in state.items()
            if isinstance(value, mx.array)
            and mx.issubdtype(value.dtype, mx.inexact)
        }
        if guarded:
            scope.state_mapping.update(guarded)
        outputs = body(*inputs)
        for key, value in guarded.items():
            # Keep what `body` assigned.
            if scope.state_mapping[key] is value:
                scope.state_mapping[key] = state[key]
        if not isinstance(outputs, (list, tuple)):
            outputs = (outputs,)
        return tree.pack_sequence_as(loop_vars, tree.flatten(outputs))

    for i in range(iterations):
        loop_vars = _run_all_branches(
            (step, lambda: loop_vars),
            lambda new, old: mx.where(pred, new, old),
            "`body` should return values of the same kind as `loop_vars`",
        )
        if i + 1 < iterations:
            pred = mx.logical_and(pred, mx.reshape(cond(*loop_vars), ()))
    return loop_vars


_BODY_WRAPPER = "mlx_while_loop_body_wrapper"


@contextlib.contextmanager
def wrap_while_loop_body(wrapper):
    """Applies `wrapper` to the body of each outermost `while_loop`.

    It is set per thread. Loops that run inside a wrapped loop are left
    alone, as they are part of its body.
    """
    previous = global_state.get_global_attribute(_BODY_WRAPPER)
    global_state.set_global_attribute(_BODY_WRAPPER, wrapper)
    try:
        yield
    finally:
        global_state.set_global_attribute(_BODY_WRAPPER, previous)


def while_loop(
    cond,
    body,
    loop_vars,
    maximum_iterations=None,
):
    wrapper = global_state.get_global_attribute(_BODY_WRAPPER)
    if wrapper is None:
        return _while_loop(cond, body, loop_vars, maximum_iterations)
    with wrap_while_loop_body(None):
        return _while_loop(cond, wrapper(body), loop_vars, maximum_iterations)


def _while_loop(cond, body, loop_vars, maximum_iterations):
    current_iter = 0
    if isinstance(maximum_iterations, mx.array):
        # Comparing against an array would wait for the device every iteration.
        maximum_iterations = maximum_iterations.item()

    def iteration_check(iter):
        return maximum_iterations is None or iter < maximum_iterations

    is_tuple = isinstance(loop_vars, (tuple, list))
    loop_vars = tuple(loop_vars) if is_tuple else (loop_vars,)
    loop_vars = tree.map_structure(convert_to_tensor, loop_vars)
    while iteration_check(current_iter):
        pred = cond(*loop_vars)
        try:
            pred_value = bool(pred)
        except ValueError as e:
            # bool() of one element only fails under `mx.compile` or
            # `mx.vmap`.
            if not isinstance(pred, mx.array) or pred.size != 1:
                raise
            if maximum_iterations is None:
                raise UnboundedLoopError(
                    "A `while_loop` with a condition that depends on the "
                    "data needs `maximum_iterations` when it is traced by "
                    "`mx.compile` or `mx.vmap`."
                ) from e
            loop_vars = _run_masked_iterations(
                cond,
                body,
                loop_vars,
                mx.reshape(pred, ()),
                maximum_iterations - current_iter,
            )
            break
        if not pred_value:
            break
        loop_vars = body(*loop_vars)
        if not isinstance(loop_vars, (list, tuple)):
            loop_vars = (loop_vars,)
        loop_vars = tuple(loop_vars)
        # Start this iteration on the device while the host builds the next.
        try:
            mx.async_eval(loop_vars)
        except ValueError:
            # Not allowed inside a transformation such as `mx.grad`, and mlx
            # has no way to ask whether we are in one.
            pass
        current_iter += 1
    return loop_vars if is_tuple else loop_vars[0]


def fori_loop(lower, upper, body_fun, init_val):
    val = init_val
    for i in range(lower, upper):
        val = body_fun(i, val)
    return val


def stop_gradient(variable):
    return mx.stop_gradient(convert_to_tensor(variable))


@custom_function
def _unstack_leading(x):
    return tuple(x)


# An export can use the plain gradient, which has the same values.
@functools.partial(mx.custom_function.vjp, _unstack_leading)
def _unstack_leading_vjp(primals, cotangents, outputs):
    # The slice vjp keeps a full size cotangent per slice alive under
    # mx.compile, stacking them keeps memory linear in the length.
    return mx.stack(cotangents)


def unstack(x, num=None, axis=0):
    x = mx.moveaxis(convert_to_tensor(x), axis, 0)
    # A custom_function with a vjp crashes when it has no outputs.
    if x.shape[0] == 0:
        return []
    return list(_unstack_leading(x))


def reverse_sequence(xs, axis=0):
    xs = convert_to_tensor(xs)
    indices = mx.arange(xs.shape[axis] - 1, -1, -1)
    return mx.take(xs, indices, axis=axis)


def scan(f, init, xs=None, length=None, reverse=False, unroll=1):
    # Ref: jax.lax.scan
    if not callable(f):
        raise TypeError(f"`f` should be a callable. Received: f={f}")
    if not isinstance(unroll, bool):
        if not isinstance(unroll, int) or unroll < 1:
            raise ValueError(
                "`unroll` must be an positive integer or boolean. "
                f"Received: unroll={unroll}"
            )
    if xs is None and length is None:
        raise ValueError("Got no `xs` to scan over and `length` not provided.")

    input_is_sequence = tree.is_nested(xs)
    output_is_sequence = tree.is_nested(init)

    def pack_input(x):
        return tree.pack_sequence_as(xs, x) if input_is_sequence else x[0]

    def pack_output(x):
        return tree.pack_sequence_as(init, x) if output_is_sequence else x[0]

    if xs is None:
        xs_flat = []
        n = int(length)
    else:
        xs_flat = tree.flatten(xs)
        xs_flat = [convert_to_tensor(elem) for elem in xs_flat]
        n = int(length) if length is not None else shape(xs_flat[0])[0]
    xs_unstacked = [unstack(x) for x in xs_flat]

    init_flat = tree.flatten(init)
    init_flat = [convert_to_tensor(v) for v in init_flat]
    init = pack_output(init_flat)

    if n == 0:
        # Run f once for the shape of ys, discarding state updates.
        x_slice = [
            KerasTensor(x.shape[1:], standardize_dtype(x.dtype))
            for x in xs_flat
        ]
        _, y = compute_output_spec(
            f, init, pack_input(x_slice) if x_slice else None
        )
        stacked_y = tree.map_structure(
            lambda y: mx.zeros((0,) + y.shape, dtype=to_mlx_dtype(y.dtype)),
            y,
            none_is_leaf=False,
        )
        return init, stacked_y

    carry = init
    ys = []
    maybe_reversed = reversed if reverse else lambda x: x
    for i in maybe_reversed(range(n)):
        xs_slice = [x[i] for x in xs_unstacked]
        packed_xs = pack_input(xs_slice) if len(xs_slice) > 0 else None
        carry, y = f(carry, packed_xs)
        ys.append(y)
    stacked_y = tree.map_structure(
        lambda *ys: mx.stack(ys), *maybe_reversed(ys), none_is_leaf=False
    )
    return carry, stacked_y


def map(f, xs):
    def g(_, x):
        return (), f(x)

    _, ys = scan(g, (), xs)
    return ys


def dilate(x, axis, dilation_rate):
    x_shape = list(x.shape)
    x_shape[axis] = (x.shape[axis] - 1) * dilation_rate + 1

    result = mx.zeros(x_shape, dtype=x.dtype)

    if axis >= 0:
        slices = [builtins.slice(None)] * axis + [
            builtins.slice(0, None, dilation_rate)
        ]
    else:
        slices = [Ellipsis, builtins.slice(0, None, dilation_rate)] + [
            builtins.slice(None)
        ] * (-1 - axis)
    result[tuple(slices)] = x

    return result


def associative_scan(f, elems, reverse=False, axis=0):
    # Ref: jax.lax.associative_scan
    if not callable(f):
        raise TypeError(f"`f` should be a callable. Received: f={f}")
    elems_flat = tree.flatten(elems)
    elems_flat = [convert_to_tensor(elem) for elem in elems_flat]
    if reverse:
        elems_flat = [reverse_sequence(elem, axis) for elem in elems_flat]

    def _combine(a_flat, b_flat):
        a = tree.pack_sequence_as(elems, a_flat)
        b = tree.pack_sequence_as(elems, b_flat)
        c = f(a, b)
        c_flat = tree.flatten(c)
        return c_flat

    num_elems = int(elems_flat[0].shape[axis])
    if not all(int(elem.shape[axis]) == num_elems for elem in elems_flat[1:]):
        raise ValueError(
            "Array inputs to associative_scan must have the same "
            "first dimension. (saw: {})".format(
                [elem.shape for elem in elems_flat]
            )
        )

    def _interleave(a, b, axis):
        """Given two Tensors of static shape, interleave them along axis."""
        if not (
            a.shape[axis] == b.shape[axis] or a.shape[axis] == b.shape[axis] + 1
        ):
            raise ValueError(
                "Cannot interleave arrays with incompatible shapes along "
                f"axis {axis}: {a.shape} and {b.shape}"
            )

        # we want to get a: [a1, a2], b: [b1, b2]
        # to a: [a1, 0, a2, 0], b: [0, b1, 0, b2]
        a_dil = dilate(a, axis, 2)
        b_dil = dilate(b, axis, 2)

        a_pad = [[0, 0] for _ in range(a.ndim)]
        a_pad[axis][-1] = 1 if a.shape[axis] == b.shape[axis] else 0

        b_pad = [[0, 0] for _ in range(b.ndim)]
        b_pad[axis] = [1, 0] if a.shape[axis] == b.shape[axis] else [1, 1]

        op = mx.bitwise_or if a.dtype == mx.bool_ else mx.add
        return op(
            mx.pad(a_dil, a_pad),
            mx.pad(b_dil, b_pad),
        )

    def _scan(elems):
        num_elems = elems[0].shape[axis]
        if num_elems < 2:
            return elems

        reduced_elems = _combine(
            [
                slice_along_axis(elem, 0, -1, step=2, axis=axis)
                for elem in elems
            ],
            [
                slice_along_axis(elem, 1, None, step=2, axis=axis)
                for elem in elems
            ],
        )

        odd_elems = _scan(reduced_elems)
        if num_elems % 2 == 0:
            even_elems = _combine(
                [slice_along_axis(e, 0, -1, axis=axis) for e in odd_elems],
                [
                    slice_along_axis(e, 2, None, step=2, axis=axis)
                    for e in elems
                ],
            )
        else:
            even_elems = _combine(
                odd_elems,
                [
                    slice_along_axis(e, 2, None, step=2, axis=axis)
                    for e in elems
                ],
            )

        even_elems = [
            mx.concatenate(
                [slice_along_axis(elem, 0, 1, axis=axis), result],
                axis=axis,
            )
            for (elem, result) in zip(elems, even_elems)
        ]
        return list(
            builtins.map(
                functools.partial(_interleave, axis=axis), even_elems, odd_elems
            )
        )

    scans = _scan(elems_flat)
    if reverse:
        scans = [reverse_sequence(scanned, axis) for scanned in scans]

    return tree.pack_sequence_as(elems, scans)


class custom_gradient:
    """Decorator for custom gradients.

    Args:
        f: Forward pass function.
    """

    def __init__(self, f):
        self.fun = f

    def __call__(self, *args, **kwargs):
        fun = self.fun
        args = tree.map_structure(
            lambda x: x.value if isinstance(x, Variable) else x, args
        )

        grad_fn_slot = [None]

        @custom_function
        def call(*primals):
            outputs, grad_fn = fun(*primals, **kwargs)
            grad_fn_slot[0] = grad_fn
            return outputs

        @call.vjp
        def call_vjp(primals, cotangent, output):
            grads = grad_fn_slot[0](cotangent)
            if not isinstance(grads, (tuple, list)):
                grads = (grads,)
            return tuple(grads)

        return call(*args)


def remat(f):
    # mx.checkpoint drops the grads of weights f closes over.
    warnings.warn(
        "Rematerialization memory optimization is not supported by the "
        "MLX backend. Please switch to JAX, TensorFlow, or PyTorch to "
        "utilize this feature."
    )
    return f


def _numpy_leaves_to_tensors(x):
    return tree.map_structure(
        lambda t: convert_to_tensor(t) if isinstance(t, np.ndarray) else t, x
    )


def grad(f, argnums=0):
    def scalar_f(*args, **kwargs):
        # A gradient tape sums a non scalar output, so do the same here.
        return mx.sum(convert_to_tensor(f(*args, **kwargs)))

    def grad_fn(*args, **kwargs):
        positions = standardize_argnums(argnums, len(args))
        # A numpy array on the left of an mx.array op drops the trace.
        args = [_numpy_leaves_to_tensors(arg) for arg in args]
        kwargs = {k: _numpy_leaves_to_tensors(v) for k, v in kwargs.items()}
        for i in positions:
            args[i] = tree.map_structure(convert_to_tensor, args[i])
        grads = mx.grad(scalar_f, argnums=positions)(*args, **kwargs)
        # mlx unwraps a single position, jax only does that for an int.
        if not isinstance(argnums, int) and len(positions) == 1:
            grads = (grads,)
        return grads

    return grad_fn


def device_scope(device_name):
    if isinstance(device_name, str):
        mlx_device = mx.cpu if "cpu" in device_name.lower() else mx.gpu
    elif not isinstance(device_name, mx.Device):
        raise ValueError(
            "Invalid value for argument `device_name`. "
            "Expected a string like 'gpu:0' or a `mlx.core.Device` instance. "
            f"Received: device_name='{device_name}'"
        )
    else:
        mlx_device = device_name
    if (
        threading.current_thread() is not threading.main_thread()
        and multiprocessing.parent_process() is None
        and in_grain_data_pipeline()
    ):
        # mlx has one default device for all threads, so a scope opened by a
        # worker thread would also move `fit()` to the CPU.
        return contextlib.nullcontext()
    return mx.stream(mlx_device)
