"""Export Keras models to files that MLX runs without Python or Keras."""

import json
import os

import mlx.core as mx

from keras.src import backend
from keras.src import tree
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.export.export_utils import convert_spec_to_tensor
from keras.src.export.export_utils import get_input_signature
from keras.src.export.export_utils import make_input_spec
from keras.src.utils import io_utils
from keras.src.version import __version__ as keras_version
from keras_mlx.src.ops.core import convert_to_tensor
from keras_mlx.src.ops.core import tracing_export
from keras_mlx.src.random import tracing_compiled_step


def export_model(
    model, filepath, input_signature=None, batch_sizes=1, verbose=True
):
    """Export the forward pass of a model as an MLX function (`.mlxfn`).

    The file holds the graph and the weights. Python, C++, C and Swift load it
    with MLX alone.

    The function takes the model inputs as positional arguments and returns
    the outputs as a flat list, both in the order of `keras.tree.flatten`. The
    names, shapes and dtypes are saved as JSON in the metadata of the file.

    MLX replays the graph for the shapes it was traced with, so every input
    dimension is fixed. The graph also keeps the device it was traced on, so
    export on a Mac to run on the GPU.

    MLX does not keep the file format stable between releases. Keep the
    `.keras` file, and export with the MLX version that loads the result.

    Args:
        model: The Keras model to export.
        filepath: `str` or `pathlib.Path` object. Must end with `.mlxfn`.
        input_signature: Optional. A list with one structure of
            `keras.InputSpec` per positional argument of the model. Needed
            when a dimension other than the batch is `None`. Defaults to the
            inputs the model was built with.
        batch_sizes: `int` or list of `int`. The sizes to trace for a `None`
            batch dimension. The weights are saved once. Defaults to `1`.
        verbose: `bool`. Whether to print a message after the export.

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
    filepath = os.fspath(filepath)
    if not filepath.endswith(".mlxfn"):
        raise ValueError(
            "The filepath of an MLX export must end with '.mlxfn'. "
            f"Received: filepath={filepath}"
        )
    if input_signature is None:
        input_signature = get_input_signature(model)
    input_signature = tree.map_structure(make_input_spec, input_signature)
    specs = tree.flatten(input_signature)
    if any(None in spec.shape[1:] for spec in specs):
        raise ValueError(
            "Only the batch dimension of an MLX export can be `None`. Pass an "
            "`input_signature` with the other dimensions set. "
            f"Received: input shapes={[spec.shape for spec in specs]}"
        )
    if isinstance(batch_sizes, int):
        batch_sizes = [batch_sizes]
    if not batch_sizes or len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError(
            "`batch_sizes` must have at least one size and no duplicates. "
            f"Received: batch_sizes={batch_sizes}"
        )
    if len(batch_sizes) > 1 and all(None not in spec.shape for spec in specs):
        raise ValueError(
            "Several `batch_sizes` need an input with a `None` batch "
            "dimension. "
            f"Received: input shapes={[spec.shape for spec in specs]}"
        )

    # mlx 0.33.0 saves the buffer of a constant without its strides, which
    # scrambles a transposed weight. Evaluated, since a lazy weight would be
    # saved as the graph that computes it.
    weights = [(v, mx.contiguous(v.value)) for v in model.variables]
    mx.eval([value for _, value in weights])

    def fun(*inputs):
        args = tree.pack_sequence_as(input_signature, inputs)
        with StatelessScope(state_mapping=weights) as scope:
            given = dict(scope.state_mapping)
            outputs = tree.map_structure(convert_to_tensor, model(*args))
        if any(given.get(k) is not v for k, v in scope.state_mapping.items()):
            raise ValueError(
                "The model assigns variables in its forward pass, and an "
                "exported function has no state to keep them in."
            )
        return outputs

    samples = [
        [convert_spec_to_tensor(s, replace_none_number=n) for s in specs]
        for n in batch_sizes
    ]
    with tracing_export(), tracing_compiled_step():
        # Lazy, so this only builds the graph to get the outputs.
        outputs = fun(*samples[0])
        metadata = {
            "keras_version": keras_version,
            "mlx_version": mx.__version__,
            "inputs": _describe(input_signature, specs),
            "outputs": _describe(outputs, tree.flatten(outputs)),
            "batch_sizes": list(batch_sizes),
        }
        _write(
            filepath,
            lambda *inputs: tree.flatten(fun(*inputs)),
            samples,
            tree.flatten(outputs),
            json.dumps(metadata),
        )

    if verbose:
        io_utils.print_msg(f"Saved MLX function at '{filepath}'.")


def _write(filepath, fun, samples, expected, metadata):
    # mlx truncates the file before it traces, so a failed export would leave
    # a broken file. It also adds the suffix when it is missing.
    partial = filepath.removesuffix(".mlxfn") + ".partial.mlxfn"
    try:
        exporter = mx.exporter(partial, fun, metadata=metadata)
        for sample in samples:
            exporter(*sample)
        # The file is only closed with the exporter.
        del exporter
        # Arrays a layer holds outside its variables can hit the same bug.
        outputs = mx.import_function(partial)(*samples[0])
        if not all(
            mx.allclose(a, b, rtol=1e-3, atol=1e-3, equal_nan=True)
            for a, b in zip(outputs, expected)
        ):
            raise RuntimeError(
                "The exported function does not give the outputs of the "
                "model. A layer may hold an `mx.array` that is a transposed "
                "or strided view."
            )
        os.replace(partial, filepath)
    except ValueError as e:
        if "Unable to serialize primitive" not in str(e):
            raise
        raise NotImplementedError(
            "The model uses an operation that MLX cannot export yet. "
            f"MLX error: {e}"
        ) from e
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def _describe(structure, leaves):
    paths = [path for path, _ in tree.flatten_with_path(structure)]
    return [
        {
            "name": getattr(leaf, "name", None) or "/".join(map(str, path)),
            "shape": list(leaf.shape),
            "dtype": standardize_dtype(leaf.dtype),
        }
        for path, leaf in zip(paths, leaves)
    ]
