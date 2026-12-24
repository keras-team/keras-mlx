"""Export Keras models to files that MLX runs without Python or Keras."""

import json
import operator
import os
import re
import tempfile
import warnings

import mlx.core as mx
import numpy as np

from keras.src import backend
from keras.src import models
from keras.src import tree
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.export.export_utils import get_input_signature
from keras.src.export.export_utils import make_input_spec
from keras.src.layers.input_spec import InputSpec
from keras.src.utils import io_utils
from keras.src.version import __version__ as keras_version
from keras_mlx.src.ops.core import convert_to_tensor
from keras_mlx.src.ops.core import tracing_export
from keras_mlx.src.ops.core import uses_custom_gradient
from keras_mlx.src.random import tracing_compiled_step
from keras_mlx.src.trainer import _TRACE_ARRAYS


def export_model(
    model, filepath, verbose=None, input_signature=None, batch_sizes=None
):
    """Export the forward pass of a model as an MLX function (`.mlxfn`).

    The file holds the graph and the weights. Python, C++, C and Swift load it
    with MLX alone.

    The function takes the model inputs as positional arguments and returns
    the outputs as a flat sequence, both in the order of `keras.tree.flatten`.
    The metadata of the file is JSON with the names, shapes and dtypes for each
    batch size.

    The exported function only takes the input shapes it was traced with. The
    graph also keeps the device it was traced on, so export on a Mac to run on
    the GPU.

    The model is traced, so an array that a layer stores on itself in `call()`
    cannot be read afterwards. A compiled `fit()` does the same.

    A model that computes a gradient in its forward pass cannot be exported if
    that gradient goes through a `custom_gradient` function, a `while_loop`,
    `det`, `slogdet` or `inv`.

    MLX does not keep the file format stable between releases. Keep the
    `.keras` file, and export with the MLX version that loads the result.

    Args:
        model: The Keras model to export.
        filepath: `str` or `pathlib.Path` object. Must end with `.mlxfn`.
        verbose: `bool`. Whether to print a message after the export. Defaults
            to `None`, which prints it.
        input_signature: Optional. A list with one structure of
            `keras.InputSpec` per positional argument of the model. Needed
            when a dimension other than the batch is `None`, or when a
            subclassed model takes a scalar. Defaults to the inputs the model
            was built with.
        batch_sizes: `int` or list of `int`. The sizes to trace for a `None`
            batch dimension. The weights are saved once. Defaults to `1`.

    Example:

    ```python
    from keras_mlx.export import export_model

    export_model(model, "model.mlxfn")

    # In another process, without Keras.
    import mlx.core as mx

    fn = mx.import_function("model.mlxfn")
    (outputs,) = fn(inputs)
    ```
    """
    if backend.backend() != "mlx":
        raise RuntimeError(
            "`export_model` requires the MLX backend. "
            f"Received: backend={backend.backend()}"
        )
    if not isinstance(model, models.Model):
        raise TypeError(
            "The model must be a `keras.Model`. "
            f"Received: model={model} of type {type(model)}"
        )
    if not model.built:
        raise ValueError(
            "The model must be built before it is exported. Call it on some "
            f"data or pass it an `Input` first. Received: model={model}"
        )
    filepath = os.fspath(filepath)
    if not filepath.endswith(".mlxfn"):
        raise ValueError(
            "The filepath of an MLX export must end with '.mlxfn'. "
            f"Received: filepath={filepath}"
        )
    if input_signature is None:
        input_signature = get_input_signature(model)
        inputs = getattr(model, "inputs", None) or []
        if inputs:
            # `get_input_signature` drops the batch sizes of the inputs.
            input_signature = tree.pack_sequence_as(
                input_signature,
                [
                    InputSpec(shape=x.shape, dtype=x.dtype, name=x.name)
                    for x in inputs
                ],
            )
    elif not isinstance(input_signature, (list, tuple)):
        input_signature = [input_signature]
    input_signature = tree.map_structure(make_input_spec, input_signature)
    specs = tree.flatten(input_signature)
    if any(None in spec.shape[1:] for spec in specs):
        raise ValueError(
            "Only the batch dimension of an MLX export can be `None`. Pass an "
            "`input_signature` with the other dimensions set. "
            f"Received: input shapes={[spec.shape for spec in specs]}"
        )
    if batch_sizes is None:
        batch_sizes = 1
    elif all(None not in spec.shape for spec in specs):
        raise ValueError(
            "`batch_sizes` needs an input with a `None` batch dimension. "
            f"Received: batch_sizes={batch_sizes}, "
            f"input shapes={[spec.shape for spec in specs]}"
        )
    if not isinstance(batch_sizes, (list, tuple)):
        batch_sizes = [batch_sizes]
    batch_sizes = [operator.index(n) for n in batch_sizes]
    if not batch_sizes or len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError(
            "`batch_sizes` must have at least one size and no duplicates. "
            f"Received: batch_sizes={batch_sizes}"
        )

    # mlx 0.33.0 saves constants without their strides, so copy the weights and
    # the arrays that layers hold. A lazy array would be saved as its graph.
    weights = [(v, mx.contiguous(v.value)) for v in model.variables]
    mx.eval([value for _, value in weights])
    captured = model._captured_arrays()
    model._eval_captured_arrays(captured)
    held = [v for k, v in captured.items() if k not in _TRACE_ARRAYS]
    originals = [mx.array(array) for array in held]

    def fun(*inputs):
        args = tree.pack_sequence_as(input_signature, inputs)
        with StatelessScope(state_mapping=weights) as scope:
            given = dict(scope.state_mapping)
            outputs = tree.map_structure(
                convert_to_tensor, model(*args, training=False)
            )
        if any(given.get(k) is not v for k, v in scope.state_mapping.items()):
            raise ValueError(
                "The model assigns variables in its forward pass, like the "
                "state of a stateful RNN or of a seed generator. An exported "
                "function has no state to keep them in."
            )
        return outputs

    rng = np.random.default_rng(0)
    samples = [[_sample(spec, n, rng) for spec in specs] for n in batch_sizes]
    try:
        for array in held:
            array[...] = mx.contiguous(array)
        mx.eval(held)
        # Before any tracing, since a layer can update the arrays it returns.
        expected = [_evaluate(fun, sample) for sample in samples]
        # Check every size, since a layer can branch on the batch size.
        for sample in samples:
            if uses_custom_gradient(
                lambda *inputs: tree.flatten(fun(*inputs)), *sample
            ):
                raise NotImplementedError(
                    "MLX cannot export a model that computes the gradient of "
                    "a `custom_gradient` function, a `while_loop`, `det`, "
                    "`slogdet` or `inv` in its forward pass."
                )
        _write(filepath, fun, input_signature, samples, expected)
    finally:
        # A layer that updates or keeps an array is left with a tracer, which
        # the trainer must not evaluate.
        for array, original in zip(held, originals):
            array[...] = original
        model._record_trace_arrays(captured)

    if verbose is None or verbose:
        io_utils.print_msg(f"Saved MLX function at '{filepath}'.")


def _sample(spec, batch_size, rng):
    shape = tuple(batch_size if d is None else d for d in spec.shape)
    # Integers can be indices, so stay at 0 and 1.
    if "float" in spec.dtype:
        x = rng.normal(size=shape)
    else:
        x = rng.integers(0, 2, size=shape)
    return convert_to_tensor(x, dtype=spec.dtype)


def _evaluate(fun, sample):
    try:
        outputs = tree.flatten(fun(*map(mx.array, sample)))
        mx.eval(outputs)
    except (RuntimeError, ValueError):
        # Random inputs can be invalid, for a Cholesky decomposition say. Any
        # other error comes up again in the trace.
        return None
    return [mx.array(x) for x in outputs]


def _write(filepath, fun, input_signature, samples, expected):
    signatures = []

    def traced(*inputs):
        outputs = fun(*inputs)
        signatures.append(
            {
                "inputs": _describe(input_signature, inputs, "input"),
                "outputs": _describe(outputs, None, "output"),
            }
        )
        return tree.flatten(outputs)

    # mlx truncates the file before it traces, so write to a temporary one.
    directory = os.path.dirname(os.path.abspath(filepath))
    with tempfile.TemporaryDirectory(prefix=".mlxfn-", dir=directory) as tmp:
        partial = os.path.join(tmp, "model.mlxfn")
        try:
            with tracing_export(), tracing_compiled_step():
                for sample in samples:
                    mx.export_function(_check_constants, traced, *sample)
                metadata = {
                    "keras_version": keras_version,
                    "mlx_version": mx.__version__,
                    "signatures": list(signatures),
                }
                exporter = mx.exporter(
                    partial, traced, metadata=json.dumps(metadata)
                )
                try:
                    for sample in samples:
                        exporter(*sample)
                finally:
                    # The file is only closed with the exporter.
                    del exporter
        except ValueError as e:
            if not re.search("Unable to .* primitive", str(e)):
                raise
            raise NotImplementedError(
                "The model uses an operation that MLX cannot export yet. "
                f"MLX error: {e}"
            ) from e
        imported = mx.import_function(partial)
        for sample, outputs in zip(samples, expected):
            if outputs is None:
                warnings.warn(
                    "The outputs of the exported function are not checked, "
                    "because the model fails on random inputs. "
                    f"Received: input shapes={[x.shape for x in sample]}"
                )
            elif not _match(imported(*sample), outputs):
                raise RuntimeError(
                    "The exported function does not give the outputs of the "
                    "model. Python state that a layer changes on every call "
                    "is one cause."
                )
        os.replace(partial, filepath)


def _check_constants(event):
    if event["type"] != "constants":
        return
    for _, array in event["constants"]:
        # NumPy has no bfloat16.
        view = array.view(mx.uint16) if array.dtype == mx.bfloat16 else array
        if not np.array(view, copy=False).flags.c_contiguous:
            raise ValueError(
                "MLX cannot export a transposed, strided or broadcast "
                "constant. Pass the array through `mx.contiguous` in the "
                f"layer that holds it. Received: shape={array.shape}, "
                f"dtype={array.dtype}"
            )


def _match(outputs, expected):
    if [(x.shape, x.dtype) for x in outputs] != [
        (x.shape, x.dtype) for x in expected
    ]:
        return False
    for a, b in zip(outputs, expected):
        if not mx.issubdtype(b.dtype, mx.inexact):
            if not mx.array_equal(a, b):
                return False
        elif b.size:
            # Relative to the largest output, so small outputs are checked.
            scale = mx.where(mx.isfinite(b), mx.abs(b), 0).max().item()
            if not mx.allclose(
                a, b, rtol=1e-3, atol=1e-3 * scale + 1e-12, equal_nan=True
            ):
                return False
    return True


def _describe(structure, arrays, default_name):
    leaves = tree.flatten_with_path(structure)
    if arrays is None:
        arrays = [leaf for _, leaf in leaves]
    return [
        {
            "name": getattr(leaf, "name", None)
            or "/".join(map(str, path))
            or default_name,
            "shape": list(array.shape),
            "dtype": standardize_dtype(array.dtype),
        }
        for (path, leaf), array in zip(leaves, arrays)
    ]
