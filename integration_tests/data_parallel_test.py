"""Tests for `keras.distribution` on the MLX backend.

The multi process tests run this file as workers on the ring backend, then
check that they end with the weights a single process gets on the global
batches.
"""

import contextlib
import gc
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import warnings
import weakref
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from absl.testing import parameterized

import keras
from keras.src import testing
from keras.src.backend import distribution_lib as backend_dlib
from keras.src.backend.common.symbolic_scope import SymbolicScope
from keras_mlx.src import distribution_lib as dlib
from keras_mlx.src import trainer

NUM_PROCESSES = 2
PER_PROCESS_BATCH = 8
GLOBAL_BATCH = PER_PROCESS_BATCH * NUM_PROCESSES

_needs_compile = pytest.mark.skipif(
    "MLX_DISABLE_COMPILE" in os.environ,
    reason="These count the collectives of cached traces.",
)


def _data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 4)).astype("float32")
    y = (x @ rng.standard_normal((4, 1))).astype("float32")
    return x, y


class _Batches(keras.utils.PyDataset):
    def __init__(self, x, y):
        super().__init__()
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x) // PER_PROCESS_BATCH

    def __getitem__(self, index):
        rows = slice(index * PER_PROCESS_BATCH, (index + 1) * PER_PROCESS_BATCH)
        return self.x[rows], self.y[rows]


class _LastMean(keras.metrics.Metric):
    """The mean label of the last batch, a state that isn't a sum."""

    def __init__(self, aggregation, threshold=None):
        dtype = "float32" if threshold is None else "bool"
        super().__init__(name=f"{dtype}_{aggregation}", dtype=dtype)
        self.threshold = threshold
        self.value = self.add_variable(
            (), "zeros", dtype=dtype, aggregation=aggregation
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        mean = keras.ops.mean(y_true)
        if self.threshold is not None:
            mean = mean > self.threshold
        self.value.assign(keras.ops.cast(mean, self.dtype))

    def result(self):
        return keras.ops.convert_to_tensor(self.value)


class _Rows(keras.metrics.Metric):
    """The number of rows seen, a sum that a duplicated shard would inflate."""

    def __init__(self):
        super().__init__(name="rows")
        self.rows = self.add_variable((), "zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        self.rows.assign_add(keras.ops.shape(y_true)[0])

    def result(self):
        return keras.ops.convert_to_tensor(self.rows)


def _model(
    seed,
    metrics=("mae",),
    hidden_layers=1,
    steps_per_execution=1,
    optimizer="adam",
):
    if seed is not None:
        keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            keras.Input((4,)),
            *(
                keras.layers.Dense(8, activation="relu")
                for _ in range(hidden_layers)
            ),
            keras.layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=None if metrics is None else list(metrics),
        steps_per_execution=steps_per_execution,
    )
    return model


def _flat_weights(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


def _flat_optimizer_variables(model):
    return np.concatenate(
        [v.numpy().ravel() for v in model.optimizer.variables]
    )


def _last_means():
    _, y = _data()
    return [y[24:32].mean(), y[56:64].mean()]


def _metrics_worker(rank):
    x, y = _data()
    # Process 0 takes the first half, process 1 the second.
    x, y = x[rank * 32 : (rank + 1) * 32], y[rank * 32 : (rank + 1) * 32]
    model = _model(
        seed=0,
        metrics=[
            _LastMean("mean"),
            _LastMean("only_first_replica"),
            # True on the process whose last batch has the larger mean.
            _LastMean("mean", threshold=np.mean(_last_means())),
        ],
        # Deep enough for a graph that differs between processes to
        # reorder the collectives.
        hidden_layers=6,
    )
    batch_logs = {}
    callback = keras.callbacks.LambdaCallback(
        on_train_batch_end=lambda batch, logs: batch_logs.update(trained=logs),
        on_test_batch_end=lambda batch, logs: batch_logs.update(tested=logs),
    )
    kwargs = dict(batch_size=PER_PROCESS_BATCH, callbacks=[callback], verbose=0)
    model.fit(x, y, shuffle=False, **kwargs)
    logs = model.evaluate(x, y, return_dict=True, **kwargs)
    results = {f"evaluated_{key}": value for key, value in logs.items()}
    for key, value in model.get_metrics_result().items():
        results[f"metrics_result_{key}"] = value
    for source, logs in batch_logs.items():
        for key, value in logs.items():
            results[f"{source}_{key}"] = value
    return {key: np.asarray(value) for key, value in results.items()}


class _StopOnProcess1(keras.callbacks.Callback):
    def __init__(self, rank, batch=None, epoch=None):
        super().__init__()
        self.rank = rank
        self.batch = batch
        self.epoch = epoch
        # stop_training as each epoch ends.
        self.stopping = []

    def on_train_batch_end(self, batch, logs=None):
        if self.rank == 1 and batch == self.batch:
            self.model.stop_training = True

    def on_epoch_end(self, epoch, logs=None):
        self.stopping.append(self.model.stop_training)
        if self.rank == 1 and epoch == self.epoch:
            self.model.stop_training = True

    def on_test_batch_end(self, batch, logs=None):
        if self.rank == 1 and batch == self.batch:
            self.model.stop_evaluating = True


def _batches(x, y):
    for start in range(0, len(x), PER_PROCESS_BATCH):
        rows = slice(start, start + PER_PROCESS_BATCH)
        yield x[rows], y[rows]


# Rows per process, steps per execution, steps per epoch and epochs.
UNEVEN_FITS = {
    "arrays": ((40, 32), 1, None, 2),
    "chunked": ((40, 48), 2, None, 2),
    "py_dataset": ((40, 32), 1, None, 2),
    "steps_per_epoch": ((16, 24), 1, 4, 2),
    "generator": ((16, 24), 1, 4, 1),
}


# Steps per execution of each evaluate.
UNEVEN_EVALUATES = {"one_step": 1, "chunked": 3, "stopped": 1}


def _more_batches_warnings(caught):
    return sum("more batches" in str(w.message) for w in caught)


def _stop_worker(kind, rank):
    x, y = _data()
    results = {}
    if kind == "stop":
        # 8 batches per epoch, the last one is batch 7.
        for name, callback in [
            ("batch", _StopOnProcess1(rank, batch=1)),
            ("last_batch", _StopOnProcess1(rank, batch=7)),
            ("epoch", _StopOnProcess1(rank, epoch=1)),
        ]:
            model = _model(seed=0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                history = model.fit(
                    x,
                    y,
                    batch_size=PER_PROCESS_BATCH,
                    epochs=4,
                    callbacks=[callback],
                    verbose=0,
                )
            results[f"{name}_epochs"] = len(history.history["loss"])
            results[f"{name}_steps"] = int(model.optimizer.iterations.numpy())
            results[f"{name}_stopping"] = callback.stopping
            results[f"{name}_weights"] = _flat_weights(model)
            results[f"{name}_warnings"] = _more_batches_warnings(caught)
        return results
    if kind == "built_on_one_process":
        model = _model(seed=0, metrics=None)
        if rank == 0:
            # Without metrics, this builds all that fit would, on one process.
            model.compute_loss(x[:8], y[:8], model(x[:8]))
        model.fit(x, y, batch_size=PER_PROCESS_BATCH, verbose=0)
        model.evaluate(x, y, batch_size=PER_PROCESS_BATCH, verbose=0)
        return {"weights": _flat_weights(model)}
    if kind == "uneven_evaluate":
        # 5 batches on process 0 and 3 on process 1.
        rows = slice(0, 40) if rank == 0 else slice(40, 64)
        for name, per_execution in UNEVEN_EVALUATES.items():
            batches = []
            callbacks = [
                keras.callbacks.LambdaCallback(
                    on_test_batch_end=lambda batch, logs: batches.append(batch)
                )
            ]
            if name == "stopped":
                callbacks.append(_StopOnProcess1(rank, batch=0))
            model = _model(seed=0, steps_per_execution=per_execution)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results[name] = model.evaluate(
                    x[rows],
                    y[rows],
                    batch_size=PER_PROCESS_BATCH,
                    callbacks=callbacks,
                    verbose=0,
                )
            results[f"{name}_batches"] = batches
            results[f"{name}_stop_evaluating"] = model.stop_evaluating
            results[f"{name}_warnings"] = _more_batches_warnings(caught)
        return results
    for name, (sizes, per_execution, steps, epochs) in UNEVEN_FITS.items():
        rows = slice(0, sizes[rank])
        model = _model(seed=0, steps_per_execution=per_execution)
        if name == "py_dataset":
            data = {"x": _Batches(x[rows], y[rows])}
        elif name == "generator":
            data = {"x": _batches(x[rows], y[rows])}
        else:
            data = {"x": x[rows], "y": y[rows], "batch_size": PER_PROCESS_BATCH}
        batches = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            history = model.fit(
                **data,
                steps_per_epoch=steps,
                epochs=epochs,
                validation_data=(x[rows], y[rows]),
                callbacks=[
                    keras.callbacks.LambdaCallback(
                        on_train_batch_end=lambda batch, logs: batches.append(
                            batch
                        )
                    )
                ],
                verbose=0,
            )
        results[f"{name}_steps"] = int(model.optimizer.iterations.numpy())
        results[f"{name}_batches"] = batches
        results[f"{name}_val_loss"] = history.history["val_loss"]
        results[f"{name}_weights"] = _flat_weights(model)
        results[f"{name}_warnings"] = _more_batches_warnings(caught)
    return results


def _mesh(mesh_shape):
    """Return a batch and model mesh from a shape like "2x2"."""
    mesh_shape = tuple(int(size) for size in mesh_shape.split("x"))
    return keras.distribution.DeviceMesh(
        mesh_shape, ["batch", "model"], keras.distribution.list_devices()
    )


# Layouts for a (4, 6) variable. On a (2, 2) mesh the first two keep two
# copies of each tile, and the last stacks the tiles out of rank order.
SHARDED_LAYOUTS = {
    "model": (None, "model"),
    "rows": ("model",),
    "batch_and_model": ("batch", "model"),
    "model_and_batch": ("model", "batch"),
}


@contextlib.contextmanager
def _as_process_0():
    """Run as process 0 of 2, so sharded variables hold half their values."""
    with (
        mock.patch.object(backend_dlib, "num_processes", lambda: 2),
        mock.patch.object(backend_dlib, "process_id", lambda: 0),
    ):
        yield


def _model_mesh():
    return keras.distribution.DeviceMesh(
        (1, 2), ["batch", "model"], ["cpu:0", "cpu:1"]
    )


def _unscoped_sharded_model(**kwargs):
    """Return a sharded `_sharded_model()` with no distribution set."""
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=_sharded_layout_map(_model_mesh())
        )
    )
    model = _sharded_model(norm=False, **kwargs)
    keras.distribution.set_distribution(None)
    return model


@contextlib.contextmanager
def _no_collectives():
    """Fail on any collective run inside the block."""

    def collective(*args, **kwargs):
        raise AssertionError("A collective ran.")

    with (
        mock.patch.object(mx.distributed, "all_gather", collective),
        mock.patch.object(mx.distributed, "all_sum", collective),
        mock.patch.object(mx.distributed, "all_min", collective),
        mock.patch.object(mx.distributed, "all_max", collective),
    ):
        yield


def _initializer():
    return keras.initializers.RandomNormal(seed=1)


def _tiles_worker(mesh_shape):
    mesh = _mesh(mesh_shape)
    results = {}
    for name, axes in SHARDED_LAYOUTS.items():
        layout = keras.distribution.TensorLayout(axes, mesh)
        variable = keras.Variable(
            _initializer(), shape=(4, 6), layout=layout, name=name
        )
        results[f"{name}_value"] = variable.numpy()
        results[f"{name}_tile"] = np.asarray(variable._local_value)
        variable.assign(np.arange(24, dtype="float32").reshape(4, 6))
        results[f"{name}_assigned"] = variable.numpy()
        variable.assign(-np.zeros((4, 6), "float32"))
        results[f"{name}_signbit"] = np.signbit(variable.numpy())
        for dtype in ("int32", "bfloat16"):
            typed = keras.Variable(
                np.arange(24).reshape(4, 6), dtype=dtype, layout=layout
            )
            value = typed.value
            results[f"{name}_{dtype}"] = np.asarray(value.astype(mx.float32))
            results[f"{name}_{dtype}_dtype"] = keras.backend.standardize_dtype(
                value.dtype
            )
    # An initializer that draws from the global seed draws the whole value.
    layout = keras.distribution.TensorLayout(("batch", "model"), mesh)
    keras.utils.set_random_seed(5)
    whole = keras.Variable(keras.initializers.GlorotUniform(), shape=(4, 6))
    keras.utils.set_random_seed(5)
    sharded = keras.Variable(
        keras.initializers.GlorotUniform(), shape=(4, 6), layout=layout
    )
    results["drawn"] = sharded.numpy()
    results["drawn_whole"] = whole.numpy()
    return results


def _storage_worker():
    mesh = _mesh("1x2")
    rank = backend_dlib.process_id()
    layout = keras.distribution.TensorLayout([None, "model"], mesh)
    variable = keras.Variable(
        _initializer(), shape=(4, 6), layout=layout, name="kernel"
    )
    results = {
        "numpy": variable.numpy(),
        "array": np.asarray(variable),
        "converted": keras.ops.convert_to_numpy(variable),
        "tensor": np.asarray(keras.ops.convert_to_tensor(variable)),
        "plus_one": np.asarray(variable + 1),
        "row": np.asarray(variable[1]),
        "repr": repr(variable),
    }
    with _no_collectives():
        mapped = mx.ones((4, 6))
        with keras.StatelessScope(state_mapping=[(variable, mapped)]):
            results["mapped"] = np.asarray(variable.value)
        with SymbolicScope():
            results["symbolic_shape"] = variable.value.shape
    variable.assign_add(np.ones((4, 6), "float32"))
    variable.assign_sub(np.full((4, 6), 2, "float32"))
    results["minus_one"] = variable.numpy()
    results["tile_assign_raises"] = False
    try:
        variable.assign(np.ones((4, 3), "float32"))
    except ValueError:
        results["tile_assign_raises"] = True
    variable._assign_local(mx.full((4, 3), rank, mx.float32))
    results["assigned_local"] = variable.numpy()

    ints = keras.Variable(
        np.arange(8, dtype="int32").reshape(4, 2),
        layout=keras.distribution.TensorLayout(["model", None], mesh),
    )
    halves = keras.Variable(
        initializer="ones",
        shape=(4,),
        dtype="bfloat16",
        layout=keras.distribution.TensorLayout(["model"], mesh),
    )
    scalar = keras.Variable(
        3.0, layout=keras.distribution.TensorLayout([], mesh)
    )
    results.update(
        ints=ints.numpy(),
        dtypes=[ints.dtype, halves.dtype],
        halves=halves.numpy().astype("float32"),
        scalar=scalar.numpy(),
        scalar_sharded=scalar._shard is not None,
    )

    # The tile owns its buffer, so the whole value is freed once drawn.
    # mx.contiguous can share the buffer of a slice of contiguous rows.
    for name, axes in (("columns", [None, "model"]), ("rows", ["model", None])):
        gc.collect()
        before = mx.get_active_memory()
        big = keras.Variable(
            _initializer(),
            shape=(1024, 1024),
            layout=keras.distribution.TensorLayout(axes, mesh),
        )
        gc.collect()
        results[f"{name}_held_bytes"] = mx.get_active_memory() - before
        results[f"{name}_tile_bytes"] = big._local_value.nbytes
        del big

    expected = _model(seed=0)
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map[".*kernel"] = ("model", None)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    model = _model(seed=0)
    expected.optimizer.build(expected.trainable_variables)
    model.optimizer.build(model.trainable_variables)
    summaries = []
    for m in (model, expected):
        lines = []
        m.summary(
            print_fn=lambda text, **kwargs: lines.extend(text.split("\n"))
        )
        summaries.append([line for line in lines if "params" in line])
    results.update(
        weights=_flat_weights(model),
        expected_weights=_flat_weights(expected),
        count_params=[model.count_params(), expected.count_params()],
        summaries=summaries,
        optimizer_shapes=[
            str([v.shape for v in m.optimizer.variables])
            for m in (model, expected)
        ],
        kernel_tile_shape=model.layers[0].kernel._local_value.shape,
    )
    with tempfile.TemporaryDirectory() as directory:
        weights_path = os.path.join(directory, "model.weights.h5")
        model.save_weights(weights_path)
        loaded = _model(seed=1)
        loaded.load_weights(weights_path)
        results["loaded"] = _flat_weights(loaded)
        model_path = os.path.join(directory, "model.keras")
        model.save(model_path)
        restored = keras.saving.load_model(model_path)
        results["restored"] = _flat_weights(restored)
        # Each file holds the whole weights.
        distribution = keras.distribution.distribution()
        keras.distribution.set_distribution(None)
        try:
            loaded = _model(seed=1)
            loaded.load_weights(weights_path)
            restored = keras.saving.load_model(model_path)
        finally:
            keras.distribution.set_distribution(distribution)
        results["loaded_whole"] = _flat_weights(loaded)
        results["restored_whole"] = _flat_weights(restored)
    model.set_weights([2 * w for w in expected.get_weights()])
    results["set_weights"] = _flat_weights(model)

    keras.distribution.set_distribution(keras.distribution.DataParallel())
    layout = keras.distribution.TensorLayout(
        ["batch", None], keras.distribution.distribution().device_mesh
    )
    weight = keras.layers.Layer().add_weight(
        shape=(4, 6), initializer=_initializer(), layout=layout
    )
    results["data_parallel_tile"] = np.asarray(weight._local_value)
    results["data_parallel_value"] = weight.numpy()
    return results


def _model_parallel_worker(mesh_shape, kernel_axis=None):
    mesh = _mesh(mesh_shape)
    layout_map = keras.distribution.LayoutMap(mesh)
    if kernel_axis is not None:
        layout_map[".*kernel"] = (None, kernel_axis)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(layout_map=layout_map)
    )
    x, y = _data()
    model = _model(seed=0, metrics=["mae", _Rows(), _LastMean("mean")])
    history = model.fit(_Batches(x, y), epochs=2, shuffle=False, verbose=0)
    evaluated = model.evaluate(_Batches(x, y), return_dict=True, verbose=0)
    return {
        "weights": _flat_weights(model),
        "evaluated": [evaluated[key] for key in sorted(evaluated)],
        **history.history,
    }


class _CountPositive(keras.layers.Layer):
    """Counts the batches with a positive sum, in a Python branch."""

    def __init__(self, count_shape=()):
        super().__init__()
        self.count_shape = count_shape

    def build(self, input_shape):
        self.kernel = self.add_weight((4, 1), initializer="ones")
        self.count = self.add_weight(
            self.count_shape,
            initializer="zeros",
            trainable=False,
            name="count",
        )

    def call(self, x):
        if float(keras.ops.sum(x)) > 0:
            self.count.assign(self.count + 1.0)
        return keras.ops.matmul(x, self.kernel)


class _LastPositiveSum(keras.layers.Layer):
    """Stores the last positive batch sum, without reading the old one."""

    def build(self, input_shape):
        self.kernel = self.add_weight((4, 1), initializer="ones")
        self.last = self.add_weight((), initializer="zeros", trainable=False)

    def call(self, x):
        total = keras.ops.sum(x)
        if float(total) > 0:
            self.last.assign(total)
        return keras.ops.matmul(x, self.kernel)


def _overwritten_state_worker(rank):
    model = keras.Sequential([keras.Input((4,)), _LastPositiveSum()])
    model.compile(
        optimizer="sgd", loss="mse", jit_compile=False, steps_per_execution=2
    )
    # Only process 0 assigns.
    value = 1.0 if rank == 0 else -2.0
    x = np.full((2 * PER_PROCESS_BATCH, 4), value, "float32")
    y = np.zeros((2 * PER_PROCESS_BATCH, 1), "float32")
    model.fit(x, y, batch_size=PER_PROCESS_BATCH, epochs=1, verbose=0)
    return {
        "last": model.layers[0].last.numpy(),
        "weights": _flat_weights(model),
    }


def _conditional_state_worker(rank, assigning_rank):
    model = keras.Sequential([keras.Input((4,)), _CountPositive()])
    model.compile(optimizer="sgd", loss="mse", jit_compile=False)
    # Only one process assigns the count.
    value = 1.0 if rank == int(assigning_rank) else -2.0
    x = np.full((PER_PROCESS_BATCH, 4), value, "float32")
    y = np.zeros((PER_PROCESS_BATCH, 1), "float32")
    model.fit(x, y, batch_size=PER_PROCESS_BATCH, epochs=3, verbose=0)
    return {
        "count": model.layers[0].count.numpy(),
        "weights": _flat_weights(model),
    }


# Optimizers that train sharded variables, built fresh for each run.
SHARDED_OPTIMIZERS = {
    "sgd": lambda: keras.optimizers.SGD(0.05, momentum=0.9, nesterov=True),
    "adam": lambda: keras.optimizers.Adam(0.01),
    "adamw": lambda: keras.optimizers.AdamW(0.01, weight_decay=0.1),
    "rmsprop": lambda: keras.optimizers.RMSprop(0.01),
    "adagrad": lambda: keras.optimizers.Adagrad(0.05),
    "adadelta": lambda: keras.optimizers.Adadelta(1.0),
    "adamax": lambda: keras.optimizers.Adamax(0.01),
    "nadam": lambda: keras.optimizers.Nadam(0.01),
    "lion": lambda: keras.optimizers.Lion(0.001),
    "ftrl": lambda: keras.optimizers.Ftrl(0.05),
    "schedule_free": lambda: keras.optimizers.ScheduleFreeAdamW(0.01),
    "ema_clipvalue": lambda: keras.optimizers.Adam(
        0.01, clipvalue=0.1, use_ema=True, ema_overwrite_frequency=3
    ),
}
# Runs that change how the steps run, all with Adam.
SHARDED_RUNS = {
    "steps_per_execution": dict(steps_per_execution=3),
    "uncompiled": dict(jit_compile=False),
}


def _sharded_runs():
    """Return the compile arguments of each sharded training run."""
    runs = {
        name: {"optimizer": make()} for name, make in SHARDED_OPTIMIZERS.items()
    }
    runs.update(SHARDED_RUNS)
    return runs


class _CustomStep(keras.Sequential):
    def train_step(self, state, data):
        return super().train_step(state, data)


class _Counts(keras.metrics.Metric):
    """Counts of each label sign, a metric state with a dimension."""

    def __init__(self):
        super().__init__(name="counts")
        self.counts = self.add_variable((2,), "zeros", name="counts")

    def update_state(self, y_true, y_pred, sample_weight=None):
        positive = keras.ops.sum(keras.ops.cast(y_true > 0, "float32"))
        total = keras.ops.cast(keras.ops.shape(y_true)[0], "float32")
        self.counts.assign_add(keras.ops.stack([total - positive, positive]))

    def result(self):
        return keras.ops.convert_to_tensor(self.counts)


def _sharded_model(
    norm,
    optimizer="adam",
    model_class=None,
    kernel_constraint=None,
    frozen=False,
    built=True,
    out_bias=0.0,
    **kwargs,
):
    """Return a model that the sharded layouts fit."""
    keras.utils.set_random_seed(0)
    layers = [keras.Input((4,))] if built else []
    layers.append(
        keras.layers.Dense(8, kernel_constraint=kernel_constraint, name="first")
    )
    if norm:
        layers.append(keras.layers.BatchNormalization(name="norm"))
    layers += [
        keras.layers.ReLU(),
        keras.layers.Dense(8, activation="relu", name="second"),
        keras.layers.Dense(
            1,
            bias_initializer=keras.initializers.Constant(out_bias),
            name="out",
        ),
    ]
    model = (model_class or keras.Sequential)(layers)
    model.get_layer("second").trainable = not frozen
    metrics = kwargs.pop("metrics", ["mae"])
    model.compile(optimizer=optimizer, loss="mse", metrics=metrics, **kwargs)
    return model


# Options that need whole tensors, built in the test so the distribution
# shards their variables, and the error each one raises.
REJECTED_OPTIONS = {
    "lamb": (lambda: {"optimizer": "lamb"}, "Received: optimizer=Lamb"),
    "adafactor": (
        lambda: {"optimizer": "adafactor"},
        "Received: optimizer=Adafactor",
    ),
    # ScheduleFreeAdamW reads the weights when it builds its slots.
    "loss_scale": (
        lambda: {
            "optimizer": keras.optimizers.LossScaleOptimizer(
                keras.optimizers.ScheduleFreeAdamW()
            )
        },
        "does not support `LossScaleOptimizer`",
    ),
    "clipnorm": (
        lambda: {"optimizer": keras.optimizers.Adam(clipnorm=1.0)},
        "Received: clipnorm=1.0",
    ),
    "global_clipnorm": (
        lambda: {"optimizer": keras.optimizers.Adam(global_clipnorm=1.0)},
        "Received: global_clipnorm=1.0",
    ),
    "constraint": (
        lambda: {"kernel_constraint": keras.constraints.MaxNorm()},
        "first/kernel, constraint=",
    ),
    "custom_train_step": (
        lambda: {"model_class": _CustomStep},
        "Received: train_step=_CustomStep.train_step",
    ),
    "sharded_metric": (
        lambda: {"metrics": [_Counts()]},
        "Received: paths=['counts/counts']",
    ),
}


def _sharded_layout_map(mesh):
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map[".*first/kernel"] = (None, "model")
    layout_map[".*first/bias"] = ("model",)
    # The batch norm state, trainable and not. A bare `norm/.*` would also
    # match the layer's output.
    layout_map[".*norm/(gamma|beta|moving_mean|moving_variance)"] = ("model",)
    layout_map[".*second/kernel"] = ("batch", "model")
    layout_map[".*out/kernel"] = ("model", None)
    layout_map[".*counts"] = ("model",)
    return layout_map


def _train_worker(mesh_shape):
    mesh = _mesh(mesh_shape)
    distribution = keras.distribution.ModelParallel(
        layout_map=_sharded_layout_map(mesh)
    )
    keras.distribution.set_distribution(distribution)
    # Batch norm normalizes each process's batch, so it matches one process
    # only when every process reads the whole batch.
    norm = mesh.shape[0] == 1
    x, y = _data()
    shard = distribution.data_shard_id
    rows = slice(shard * PER_PROCESS_BATCH, (shard + 1) * PER_PROCESS_BATCH)
    results = {}
    for name, kwargs in _sharded_runs().items():
        model = _sharded_model(norm, **kwargs)
        kernel = model.layers[0].kernel
        if not kernel._shard.owner:
            # A replica that differs from the first holder of its tile.
            kernel._assign_local(kernel._local_value + 1)
        history = model.fit(
            _Batches(x, y),
            validation_data=_Batches(x, y),
            epochs=2,
            shuffle=False,
            verbose=0,
        )
        evaluated = model.evaluate(_Batches(x, y), return_dict=True, verbose=0)
        sharded = [
            v
            for v in model.variables + model.optimizer.variables
            if v._shard is not None
        ]
        sharded_trainable = [
            v for v in model.trainable_variables if v._shard is not None
        ]
        sharded_slots = [
            v for v in model.optimizer.variables if v._shard is not None
        ]
        results.update(
            {
                f"{name}_weights": _flat_weights(model),
                f"{name}_evaluated": [evaluated[k] for k in sorted(evaluated)],
                f"{name}_predicted": model.predict(_Batches(x, y), verbose=0),
                f"{name}_called": np.asarray(model(x[:PER_PROCESS_BATCH])),
                f"{name}_tile_shapes": [
                    str(v._local_value.shape) for v in sharded
                ],
                f"{name}_expected_tile_shapes": [
                    str(v._shard.tile_shape) for v in sharded
                ],
                f"{name}_first_tile": np.asarray(kernel._local_value),
                f"{name}_sharded_counts": [
                    len(sharded_trainable),
                    len(sharded_slots),
                ],
                **{f"{name}_{k}": v for k, v in history.history.items()},
            }
        )
    model = _sharded_model(norm)
    results["on_batch"] = [
        model.train_on_batch(x[rows], y[rows]),
        model.test_on_batch(x[rows], y[rows]),
    ]
    results["predicted_on_batch"] = model.predict_on_batch(x[rows])
    results["on_batch_weights"] = _flat_weights(model)
    with tempfile.TemporaryDirectory() as directory:
        # Every process saves, each to its own path.
        path = os.path.join(directory, "model.keras")
        model.save(path)
        restored = keras.saving.load_model(path)
        # The file holds the whole weights and optimizer variables.
        keras.distribution.set_distribution(None)
        try:
            whole = keras.saving.load_model(path)
        finally:
            keras.distribution.set_distribution(distribution)
        models = (model, restored, whole)
        results["restored"] = [_flat_weights(m) for m in models]
        results["restored_optimizer"] = [
            _flat_optimizer_variables(m) for m in models
        ]

    # Built after make_train_function(), so it must find the tiles and
    # broadcast the replicated weights then, which start apart.
    rank = backend_dlib.process_id()
    model = _sharded_model(norm, built=False, out_bias=rank)
    model.make_train_function()
    results["unbuilt_on_batch"] = model.train_on_batch(x[rows], y[rows])
    results["unbuilt_weights"] = _flat_weights(model)

    # Each process predicts its own batches, and one with none raises after
    # the callbacks that gather.
    distribution.auto_shard_dataset = False
    ends = []
    callback = keras.callbacks.LambdaCallback(
        on_predict_end=lambda logs: ends.append(_flat_weights(model))
    )
    try:
        results["predicted_alone"] = model.predict(
            x[:PER_PROCESS_BATCH] if rank == 0 else x[:0],
            callbacks=[callback],
            verbose=0,
        )
    except ValueError as error:
        results["no_batch_predict"] = str(error)
    results["predict_end_weights"] = ends
    return results


def _state_worker(mesh_shape=None):
    if mesh_shape is None:
        distribution = keras.distribution.DataParallel()
    else:
        distribution = keras.distribution.ModelParallel(
            layout_map=_sharded_layout_map(_mesh(mesh_shape))
        )
    keras.distribution.set_distribution(distribution)
    x, y = _data()
    # Each data shard reads other rows, so the batch norm statistics differ
    # between them, and the second layer is frozen.
    model = _sharded_model(norm=True, frozen=True)
    frozen = model.get_layer("second").kernel
    before = np.asarray(frozen)
    model.fit(_Batches(x, y), epochs=2, shuffle=False, verbose=0)
    return {
        "weights": _flat_weights(model),
        "frozen": [before, np.asarray(frozen)],
        "sharded": [v.path for v in model.variables if v._shard is not None],
    }


class _Pick(keras.layers.Layer):
    """Multiplies by one of two kernels, picked by the sign of the input."""

    def build(self, input_shape):
        self.first = self.add_weight((4, 1), initializer="ones", name="first")
        self.second = self.add_weight(
            (4, 1), initializer="zeros", name="second"
        )

    def compute_output_shape(self, input_shape):
        return input_shape[:-1] + (1,)

    def call(self, x):
        return keras.ops.cond(
            keras.ops.sum(x) > 0,
            lambda: keras.ops.matmul(x, self.first),
            lambda: keras.ops.matmul(x, self.second),
        )


def _branch_worker():
    mesh = keras.distribution.DeviceMesh(
        (2,), ["batch"], keras.distribution.list_devices()
    )
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map[".*pick/(first|second)"] = ("batch", None)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    # Each process reads inputs of its own sign, so each uses one kernel.
    sign = 1.0 if backend_dlib.process_id() == 0 else -1.0
    x = np.full((8, 4), sign, "float32")
    y = np.zeros((8, 1), "float32")
    results = {}
    for jit_compile in (True, False):
        model = keras.Sequential([keras.Input((4,)), _Pick(name="pick")])
        model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
        model.fit(x, y, batch_size=8, verbose=0)
        results[f"jit_{jit_compile}"] = _flat_weights(model)
    return results


class _Skip(keras.layers.Layer):
    """Returns a one row input as is, so the step leaves the kernel out."""

    def build(self, input_shape):
        self.kernel = self.add_weight((4, 4), initializer="ones", name="kernel")

    def call(self, x):
        if x.shape[0] == 1:
            return x
        return keras.ops.matmul(x, self.kernel)


def _unused_gather_worker():
    mesh = keras.distribution.DeviceMesh(
        (2,), ["batch"], keras.distribution.list_devices()
    )
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map[".*skip/kernel"] = (None, "batch")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    # Only process 1 uses the kernel.
    rows = 1 if backend_dlib.process_id() == 0 else 2
    x = np.ones((rows, 4), "float32")
    y = np.zeros((rows, 4), "float32")
    results = {}
    for jit_compile in (True, False):
        model = keras.Sequential([keras.Input((4,)), _Skip(name="skip")])
        model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
        for _ in range(2):
            model.train_on_batch(x, y)
        results[f"jit_{jit_compile}"] = _flat_weights(model)
        results[f"tile_shape_{jit_compile}"] = model.layers[
            0
        ].kernel._local_value.shape
    return results


class _AssignFirst(keras.callbacks.Callback):
    """Assigns threes to a variable before the first batch."""

    def __init__(self, variable):
        super().__init__()
        self.variable = variable

    def on_predict_batch_begin(self, batch, logs=None):
        if batch == 0:
            self.variable.assign(np.full(self.variable.shape, 3.0, "float32"))


def _predict_assign_worker():
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    layout_map[".*dense/kernel"] = (None, "model")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    results = {}
    for trainable in (True, False):
        model = keras.Sequential(
            [
                keras.Input((2,)),
                keras.layers.Dense(
                    4, use_bias=False, kernel_initializer="ones", name="dense"
                ),
            ]
        )
        model.layers[0].trainable = trainable
        kernel = model.layers[0].kernel
        # Not through `callback.model`, so the state is not synced.
        results[f"predicted_{trainable}"] = model.predict(
            np.ones((2, 2), "float32"),
            batch_size=1,
            callbacks=[_AssignFirst(kernel)],
            verbose=0,
        )
        results[f"kernel_{trainable}"] = kernel.numpy()
        results[f"sharded_{trainable}"] = kernel._shard is not None
    return results


def _grown_model(jit_compile):
    """Train a model, then add a frozen layer and train it again."""
    keras.utils.set_random_seed(0)
    x, y = _data()
    model = keras.Sequential(
        [keras.Input((4,)), keras.layers.Dense(4, name="first")]
    )
    model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
    model.train_on_batch(x[:8], x[:8])
    model.add(
        keras.layers.Dense(
            1,
            use_bias=False,
            kernel_initializer=_initializer(),
            trainable=False,
            name="late",
        )
    )
    losses = [model.train_on_batch(x[:8], y[:8])]
    history = model.fit(x, y, batch_size=8, shuffle=False, verbose=0)
    return model, losses + history.history["loss"]


def _grown_worker():
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    layout_map[".*late/kernel"] = ("model", None)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    results = {}
    for jit_compile in (True, False):
        model, losses = _grown_model(jit_compile)
        results[f"weights_{jit_compile}"] = _flat_weights(model)
        results[f"losses_{jit_compile}"] = losses
        tile = model.get_layer("late").kernel._local_value
        results[f"late_tile_shape_{jit_compile}"] = tile.shape
    return results


def _batch_state_worker():
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    layout_map[".*dense/kernel"] = (None, "model")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(layout_map=layout_map)
    )
    # Frozen, so `predict_on_batch()` returns the kernel in its state too.
    model = keras.Sequential(
        [
            keras.Input((1024,)),
            keras.layers.Dense(
                1024, use_bias=False, trainable=False, name="dense"
            ),
        ]
    )
    model.compile(optimizer="sgd", loss="mse")
    x = np.ones((2, 1024), "float32")
    results = {"tile_bytes": model.layers[0].kernel._local_value.nbytes}
    gc.collect()
    before = mx.get_active_memory()
    model.test_on_batch(x, x)
    gc.collect()
    results["test_held_bytes"] = mx.get_active_memory() - before
    model.predict_on_batch(x)
    gc.collect()
    results["predict_held_bytes"] = mx.get_active_memory() - before
    return results


def _sharded_conditional_state_worker(assigning_rank):
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    layout_map[".*count_positive.*count"] = ("model",)
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    rank = backend_dlib.process_id()
    model = keras.Sequential([keras.Input((4,)), _CountPositive((4,))])
    model.compile(optimizer="sgd", loss="mse", jit_compile=False)
    # Only one process assigns the counts.
    value = 1.0 if rank == int(assigning_rank) else -2.0
    x = np.full((PER_PROCESS_BATCH, 4), value, "float32")
    y = np.zeros((PER_PROCESS_BATCH, 1), "float32")
    model.fit(x, y, batch_size=PER_PROCESS_BATCH, epochs=3, verbose=0)
    count = model.layers[0].count
    return {
        "sharded": count._shard is not None,
        "count": count.numpy(),
        "weights": _flat_weights(model),
    }


class _CountPairs(_CountPositive):
    """Counts the batches of two rows, a branch on the traced shape."""

    def call(self, x):
        if x.shape[0] == 2:
            self.count.assign(self.count + 1.0)
        return keras.ops.matmul(x, self.kernel)


# The rows of each process in each step. Process 0 alone traces two rows in
# the second step, process 1 in the last.
TRACED_STATE_ROWS = [(1, 1), (2, 1), (1, 1), (1, 2)]


def _traced_state_worker():
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    layout_map[".*count_pairs.*count"] = ("model",)
    distributions = {
        "replicated": keras.distribution.DataParallel(auto_shard_dataset=False),
        "sharded": keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        ),
    }
    rank = backend_dlib.process_id()
    results = {}
    for name, distribution in distributions.items():
        keras.distribution.set_distribution(distribution)
        for jit_compile in (True, False):
            layer = _CountPairs((4,) if name == "sharded" else ())
            model = keras.Sequential([keras.Input((4,)), layer])
            model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
            for rows in TRACED_STATE_ROWS:
                x = np.ones((rows[rank], 4), "float32")
                model.train_on_batch(x, np.zeros((rows[rank], 1), "float32"))
            results[f"{name}_{jit_compile}_sharded"] = (
                layer.count._shard is not None
            )
            results[f"{name}_{jit_compile}_count"] = layer.count.numpy()
            results[f"{name}_{jit_compile}_weights"] = _flat_weights(model)
    return results


class _AssignBias(keras.callbacks.Callback):
    """Assigns twos to the bias through `self.model` before the second batch."""

    def on_predict_batch_begin(self, batch, logs=None):
        if batch == 1:
            bias = self.model.layers[0].bias
            bias.assign(np.full(bias.shape, 2.0, "float32"))


class _AssignKernelOnTest(keras.callbacks.Callback):
    """Assigns twos to the sharded kernel before the second batch."""

    def on_test_batch_begin(self, batch, logs=None):
        if batch == 1:
            kernel = self.model.layers[0].kernel
            kernel.assign(np.full(kernel.shape, 2.0, "float32"))


class _CountCalls(keras.layers.Layer):
    """Counts its calls in a non-trainable variable."""

    def build(self, input_shape):
        self.calls = self.add_weight((), initializer="zeros", trainable=False)

    def call(self, x):
        self.calls.assign(self.calls + 1.0)
        return x


class _AssignStateOnTest(keras.callbacks.Callback):
    """Resets the metrics and assigns the call count before the second batch."""

    def on_test_batch_begin(self, batch, logs=None):
        if batch == 1:
            self.model.reset_metrics()
            self.model.layers[1].calls.assign(100.0)


class _AssignBiasOnTest(keras.callbacks.Callback):
    """Assigns twos to the bias through `self.model` before the second batch."""

    def on_test_batch_begin(self, batch, logs=None):
        if batch == 1:
            bias = self.model.layers[0].bias
            bias.assign(np.full(bias.shape, 2.0, "float32"))


class _SyncOnProcess0(keras.callbacks.Callback):
    """Syncs the state on process 0 alone, before the second batch."""

    def on_test_batch_begin(self, batch, logs=None):
        if batch == 1 and backend_dlib.process_id() == 0:
            self.model.state_sync()


def _evaluate_with_assign(case):
    """Return what `evaluate()` gives with a callback that assigns state."""
    model = keras.Sequential(
        [
            keras.Input((2,)),
            keras.layers.Dense(
                4, kernel_initializer=_initializer(), name="dense"
            ),
            _CountCalls(),
        ]
    )
    model.compile(optimizer="sgd", loss="mse")
    callback = {
        "bias": _AssignBiasOnTest,
        "kernel": _AssignKernelOnTest,
        "state": _AssignStateOnTest,
    }[case]()
    # Rows with different losses, so a batch read wrong changes the mean.
    x = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]], "float32")
    evaluated = model.evaluate(
        x,
        np.ones((3, 4), "float32"),
        batch_size=1,
        callbacks=[callback],
        verbose=0,
    )
    dense = model.layers[0]
    return {
        "evaluated": evaluated,
        "kernel": dense.kernel.numpy(),
        "bias": dense.bias.numpy(),
        "calls": model.layers[1].calls.numpy(),
        "sharded": dense.kernel._shard is not None,
    }


def _voted_batches_model(built=True):
    layers = [keras.Input((2,))] if built else []
    layers.append(
        keras.layers.Dense(4, kernel_initializer=_initializer(), name="dense")
    )
    model = keras.Sequential(layers)
    model.compile(optimizer="sgd", loss="mse")
    return model


def _voted_batches_worker(case):
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    layout_map[".*dense/kernel"] = (None, "model")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    rank = backend_dlib.process_id()
    x = np.ones((2, 2), "float32")
    # The labels are the outputs of a fresh model, with a zero bias.
    y = x @ np.asarray(_initializer()((2, 4)))
    if case == "predict_assign":
        # Process 0 gathers again for its second batch, process 1 has none.
        model = _voted_batches_model()
        try:
            predicted = model.predict(
                x if rank == 0 else x[:0],
                batch_size=1,
                callbacks=[_AssignBias()],
                verbose=0,
            )
            return {"predicted": predicted}
        except ValueError as error:
            return {"error": str(error)}
    if case == "evaluate_sync":
        model = _voted_batches_model()
        gathers, patch = _recorded("all_gather")
        with patch:
            evaluated = model.evaluate(
                x, y, batch_size=1, callbacks=[_SyncOnProcess0()], verbose=0
            )
        return {"evaluated": evaluated, "gathers": len(gathers)}
    if case.startswith("evaluate_assign_"):
        return _evaluate_with_assign(case.removeprefix("evaluate_assign_"))
    if case == "unscoped_evaluate":
        keras.distribution.set_distribution(
            keras.distribution.DataParallel(auto_shard_dataset=False)
        )
        model = _voted_batches_model()
        model.evaluate(x, y, batch_size=1, verbose=0)
        keras.distribution.set_distribution(None)
        # Outside the scope the processes run their own batch counts, also
        # with the test step traced inside it. The second batch has a loss.
        y = y + np.array([[0.0], [1.0]], "float32")
        evaluated = model.evaluate(
            x[: rank + 1], y[: rank + 1], batch_size=1, verbose=0
        )
        return {"evaluated": evaluated}
    if case == "unbuilt":
        # Process 1 could not build the model, so neither does.
        model = _voted_batches_model(built=False)
        results = {}
        try:
            model.predict(x if rank == 0 else x[:0], verbose=0)
        except ValueError as error:
            results["error"] = str(error)
        results["built"] = model.built
        results["predicted"] = model.predict(x, verbose=0)
        return results
    if case == "built_once":
        # Built on process 0 alone, so only process 1 builds in predict().
        model = _voted_batches_model(built=False)
        if rank == 0:
            model.build((None, 2))
        return {"predicted": model.predict(x, verbose=0)}
    if case == "unbuilt_layer":
        model = keras.Sequential(
            [
                keras.Input((2,)),
                keras.layers.Dense(
                    4, kernel_initializer=_initializer(), name="dense"
                ),
                keras.layers.Activation("linear"),
            ]
        )
        model.predict(x, verbose=0)
        # Its weights are sent, so process 1 builds the layer alone, with no
        # gather of the sharded kernel.
        if rank == 1:
            model.layers[1].built = False
        predicted = model.predict(x, verbose=0)
        if rank == 1:
            model.layers[1].built = False
        return {
            "predicted": predicted,
            "predicted_on_batch": model.predict_on_batch(x),
        }
    if case == "predict_read":
        # Every process reads the weights after the first batch.
        model = _voted_batches_model()
        reads = []
        callback = keras.callbacks.LambdaCallback(
            on_predict_batch_end=lambda batch, logs: (
                reads.append(_flat_weights(model)) if batch == 0 else None
            )
        )
        predicted = model.predict(
            x, batch_size=1, callbacks=[callback], verbose=0
        )
        return {"predicted": predicted, "reads": reads}
    if case == "closed_over_compile":
        model = _voted_batches_model()
        kernel = model.layers[0].kernel
        group = mx.distributed.init()
        offset = mx.full((2,), rank + 1.0)
        # Ops on closed-over arrays run in the trace, so each process
        # gathers and sums once there and later calls reuse the result.
        read = mx.compile(lambda x: x @ kernel.value)
        summed = mx.compile(lambda x: x + dlib.all_sum(offset, group))
        results = {
            "read": [np.asarray(read(mx.ones((1, 2)))) for _ in range(2)],
            "summed": [np.asarray(summed(mx.zeros((2,)))) for _ in range(2)],
            # Pairs with the same collective on the other process.
            "after": np.asarray(dlib.all_sum(mx.array([rank]), group)),
            "loss": model.train_on_batch(x, y),
        }
        return results
    if case == "unscoped_reads":
        model = keras.Sequential(
            [
                keras.Input((2,)),
                keras.layers.Dense(
                    4, kernel_initializer=_initializer(), name="dense"
                ),
                keras.layers.Activation("linear"),
            ]
        )
        model.compile(optimizer="sgd", loss="mse")
        keras.distribution.set_distribution(None)
        # Other rows and batch counts on each process, and a layer that
        # process 1 alone builds.
        x = np.arange(2 * (rank + 2), dtype="float32").reshape(-1, 2) + rank
        results = {"x": x}
        for name in ("predicted", "predicted_on_batch"):
            if rank == 1:
                model.layers[1].built = False
            if name == "predicted":
                results[name] = model.predict(x, batch_size=1, verbose=0)
            else:
                results[name] = model.predict_on_batch(x)
        results["tested"] = model.test_on_batch(
            x, np.zeros((len(x), 4), "float32")
        )
        return results
    if case == "unscoped_predict_sync":
        model = _voted_batches_model()
        keras.distribution.set_distribution(None)
        x = np.arange(6, dtype="float32").reshape(3, 2) + rank
        # Process 0 alone syncs, which gathers the sharded kernel again.
        predicted = model.predict(
            x,
            batch_size=1,
            callbacks=[_AssignBias()] if rank == 0 else None,
            verbose=0,
        )
        return {
            "x": x,
            "predicted": predicted,
            "bias": model.layers[0].bias.numpy(),
        }
    raise ValueError(f"Unknown case. Received: case={case}")


class _LoopOnPairs(keras.layers.Layer):
    """Doubles batches of two rows in an unbounded `while_loop`."""

    def call(self, x):
        if x.shape[0] != 2:
            return x
        # mx.compile cannot trace it, so the trainer runs the step eagerly.
        return keras.ops.while_loop(
            lambda x: keras.ops.sum(x) < 100.0, lambda x: (x * 2.0,), (x,)
        )[0]


def _fallback_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    rank = backend_dlib.process_id()
    results = {}
    for jit_compile in (True, False):
        keras.utils.set_random_seed(0)
        # The frozen kernel is a float value no process assigns.
        model = keras.Sequential(
            [
                keras.Input((4,)),
                _LoopOnPairs(),
                keras.layers.Dense(4, trainable=False),
                keras.layers.BatchNormalization(),
                keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
        # Process 1 alone falls back to eager steps.
        x = np.ones((rank + 1, 4), "float32")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(3):
                model.train_on_batch(x, np.zeros((rank + 1, 1), "float32"))
        results[f"{jit_compile}_compiled"] = model.jit_compile
        results[f"{jit_compile}_weights"] = _flat_weights(model)
    return results


class _ShiftPairs(keras.layers.Layer):
    """Adds one to a random state on batches of two rows."""

    def build(self, input_shape):
        self.kernel = self.add_weight((4, 1), initializer="ones")
        self.state = self.add_weight(
            (64,),
            initializer=keras.initializers.RandomNormal(seed=0),
            trainable=False,
        )

    def call(self, x):
        if x.shape[0] == 2:
            self.state.assign(self.state + 1.0)
        return keras.ops.matmul(x, self.kernel)


# The state every process assigns after the first step.
SHIFTED_STATE = np.random.default_rng(0).standard_normal(64).astype("float32")


def _unassigned_state_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    rank = backend_dlib.process_id()
    results = {}
    for jit_compile in (True, False):
        layer = _ShiftPairs()
        model = keras.Sequential([keras.Input((4,)), layer])
        model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
        # Only process 0 assigns, in the first step.
        for step in range(5):
            rows = 2 if step == 0 and rank == 0 else 1
            x = np.ones((rows, 4), "float32")
            model.train_on_batch(x, np.zeros((rows, 1), "float32"))
            if step == 0:
                results[f"{jit_compile}_averaged"] = layer.state.numpy()
                # A sum over three processes would round these.
                layer.state.assign(SHIFTED_STATE)
        results[f"{jit_compile}_state"] = layer.state.numpy()
    return results


def _rerun_counts_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    rank = backend_dlib.process_id()
    results = {}
    for jit_compile in (True, False):
        keras.utils.set_random_seed(0)
        model = keras.Sequential(
            [
                keras.Input((4,)),
                keras.layers.BatchNormalization(),
                _ShiftPairs(),
            ]
        )
        model.compile(optimizer="sgd", loss="mse", jit_compile=jit_compile)
        # The first step runs again for the batch norm statistics, the third
        # for the state process 0 alone assigns.
        counts = []
        for step in range(4):
            rows = 2 if step == 2 and rank == 0 else 3
            x = np.full((rows, 4), rank + 1.0, "float32")
            model.train_on_batch(x, np.zeros((rows, 1), "float32"))
            counts.append(float(model._loss_tracker.count))
            if step == 0:
                moving_mean = model.layers[0].moving_mean.numpy()
                results[f"{jit_compile}_moving_mean"] = moving_mean
        results[f"{jit_compile}_state"] = model.layers[1].state.numpy()
        results[f"{jit_compile}_iterations"] = int(model.optimizer.iterations)
        results[f"{jit_compile}_counts"] = counts
    return results


def _float16_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    layer = keras.layers.Dense(
        1, use_bias=False, kernel_initializer="zeros", dtype="float16"
    )
    model = keras.Sequential([keras.Input((4,)), layer])
    # The gradient is the mean input, and two of them pass the float16 max.
    model.compile(
        optimizer=keras.optimizers.SGD(1e-4),
        loss=lambda y_true, y_pred: keras.ops.mean(y_pred),
    )
    x = np.full((2, 4), 40000.0, "float16")
    model.train_on_batch(x, np.zeros((2, 1), "float16"))
    return {"kernel": layer.kernel.numpy()}


def _different_shards_worker():
    layout_map = keras.distribution.LayoutMap(_mesh("1x2"))
    if backend_dlib.process_id() == 0:
        layout_map[".*dense/kernel"] = (None, "model")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    model = _voted_batches_model()
    try:
        model.train_on_batch(np.ones((2, 2)), np.ones((2, 4)))
    except ValueError as error:
        return {"error": str(error)}
    return {}


def _recorded(name):
    """Return the shapes `dlib.<name>` gets, and a patch that records them."""
    shapes = []
    function = getattr(dlib, name)

    def recorded(*args):
        array = next(arg for arg in args if isinstance(arg, mx.array))
        shapes.append(tuple(array.shape))
        return function(*args)

    return shapes, mock.patch.object(dlib, name, recorded)


def _steady_step_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    keras.utils.set_random_seed(0)
    x, y = _data()
    rows = slice(None, PER_PROCESS_BATCH)
    model = keras.Sequential(
        [
            keras.Input((4,)),
            keras.layers.Dense(8, trainable=False, name="frozen"),
            keras.layers.BatchNormalization(),
            keras.layers.Dense(1, name="first"),
        ]
    )
    model.compile(optimizer="sgd", loss="mse")
    for _ in range(2):
        model.train_on_batch(x[rows], y[rows])
    steady, patch = _recorded("_chained")
    with patch:
        for _ in range(3):
            model.train_on_batch(x[rows], y[rows])
    # A new layer sends its own weights, not the others again.
    model.pop()
    model.add(keras.layers.Dense(1, name="second"))
    grown, patch = _recorded("broadcast")
    with patch:
        model.train_on_batch(x[rows], y[rows])
    return {
        "steady": len(steady),
        "grown": str(grown),
        "weights": _flat_weights(model),
    }


def _custom_step_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    rank = backend_dlib.process_id()
    x, y = _data()
    rows = slice(rank * PER_PROCESS_BATCH, (rank + 1) * PER_PROCESS_BATCH)
    results = {}
    for cls in (keras.Sequential, _CustomStep):
        keras.utils.set_random_seed(0)
        model = cls(
            [
                keras.Input((4,)),
                keras.layers.Dense(8, trainable=False),
                keras.layers.BatchNormalization(),
                keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="sgd", loss="mse")
        model.fit(x[rows], y[rows], batch_size=4, epochs=2, verbose=0)
        results[cls.__name__] = _flat_weights(model)
    return results


def _metric_order_worker():
    mesh = keras.distribution.DeviceMesh(
        (2,), ["batch"], keras.distribution.list_devices()
    )
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map[".*skip/kernel"] = (None, "batch")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    # No trainable weight, and only process 1 uses the kernel.
    rows = 1 if backend_dlib.process_id() == 0 else 2
    model = keras.Sequential(
        [keras.Input((4,)), _Skip(name="skip", trainable=False)]
    )
    model.compile(
        optimizer="sgd", loss="mse", metrics=["mae", keras.metrics.AUC()]
    )
    x = np.ones((rows, 4), "float32")
    y = np.tile(np.array([0, 0, 1, 1], "float32"), (rows, 1))
    history = model.fit(x, y, epochs=2, verbose=0)
    return {**history.history, "weights": _flat_weights(model)}


def _swapped_model(rows):
    """Train, then swap the frozen last layer for one sharded later."""
    keras.utils.set_random_seed(0)
    x, y = _data()
    model = keras.Sequential(
        [
            keras.Input((4,)),
            keras.layers.Dense(4, name="first"),
            keras.layers.Dense(
                2,
                use_bias=False,
                kernel_initializer=_initializer(),
                trainable=False,
                name="old",
            ),
        ]
    )
    model.compile(optimizer="sgd", loss="mse")
    model.train_on_batch(x[rows[0]], y[rows[0]])
    model.pop()
    # Split in two, its kernel has tiles of the old kernel's shape.
    model.add(
        keras.layers.Dense(
            4,
            use_bias=False,
            kernel_initializer=_initializer(),
            trainable=False,
            name="late",
        )
    )
    loss = model.train_on_batch(x[rows[1]], y[rows[1]])
    return model, loss


def _swapped_worker():
    mesh = keras.distribution.DeviceMesh(
        (2,), ["batch"], keras.distribution.list_devices()
    )
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map[".*late/kernel"] = (None, "batch")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map, auto_shard_dataset=False
        )
    )
    # Process 1 alone has a new batch shape after the swap.
    if backend_dlib.process_id() == 0:
        rows = (slice(0, 8), slice(16, 24))
    else:
        rows = (slice(8, 16), slice(24, 28))
    model, loss = _swapped_model(rows)
    return {
        "loss": loss,
        "weights": _flat_weights(model),
        "late_tile_shape": model.get_layer("late").kernel._local_value.shape,
    }


class _ReadsMetrics(keras.Model):
    """Reads the metrics in `call()`, which sums them over the processes."""

    def __init__(self):
        super().__init__()
        self.dense = keras.layers.Dense(1, kernel_initializer="ones")
        self.activation = keras.layers.Activation("linear")
        self.metric_reads = 0

    def call(self, x):
        # Keras calls this before the metrics are built. The loss tracker
        # has no `built`.
        if all(getattr(metric, "built", True) for metric in self.metrics):
            self.metric_reads += 1
            self.get_metrics_result()
        return self.activation(self.dense(x))


def _metrics_on_call_worker():
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(auto_shard_dataset=False)
    )
    rank = backend_dlib.process_id()
    x = np.ones((2, 4), "float32")
    model = _ReadsMetrics()
    model.compile(loss="mse", metrics=["mae"])
    # A step of `fit()` detaches the metric variables, so `call()` could
    # not read them there.
    model.compute_metrics(x, np.zeros((2, 1), "float32"), model(x))
    # The weights are sent here, so process 1 builds the layer alone below.
    model.predict(x, verbose=0)
    results = {}
    for name in ("predicted", "predicted_on_batch"):
        # Process 1 alone builds the layer, so the build must not sum.
        if rank == 1:
            model.activation.built = False
        if name == "predicted":
            results[name] = model.predict(x, verbose=0)
        else:
            results[name] = model.predict_on_batch(x)
    # A sum left over from a build would pair with this one and change it.
    group = mx.distributed.init()
    results["after"] = np.asarray(dlib.all_sum(mx.array([rank + 1]), group))
    results["metric_reads"] = model.metric_reads
    return results


def _worker(out_dir, kind, *args):
    if "KERAS_MLX_TEST_CPU_WORKERS" in os.environ:
        # Several processes on a hosted runner's GPU hit Metal timeouts.
        mx.set_default_device(mx.cpu)
    keras.distribution.initialize()
    workers = {
        "model_parallel": _model_parallel_worker,
        "tiles": _tiles_worker,
        "storage": _storage_worker,
        "train": _train_worker,
        "state": _state_worker,
        "branch": _branch_worker,
        "unused_gather": _unused_gather_worker,
        "predict_assign": _predict_assign_worker,
        "grown": _grown_worker,
        "batch_state": _batch_state_worker,
        "sharded_conditional_state": _sharded_conditional_state_worker,
        "traced_state": _traced_state_worker,
        "voted_batches": _voted_batches_worker,
        "fallback": _fallback_worker,
        "unassigned_state": _unassigned_state_worker,
        "float16": _float16_worker,
        "different_shards": _different_shards_worker,
        "steady_step": _steady_step_worker,
        "rerun_counts": _rerun_counts_worker,
        "custom_step": _custom_step_worker,
        "metric_order": _metric_order_worker,
        "swapped": _swapped_worker,
        "metrics_on_call": _metrics_on_call_worker,
    }
    if kind in workers:
        results = workers[kind](*args)
        rank = backend_dlib.process_id()
        np.savez(os.path.join(out_dir, f"{rank}.npz"), **results)
        return
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(
            auto_shard_dataset=kind in ("py_dataset", "tf_data")
        )
    )
    rank = backend_dlib.process_id()
    if kind in (
        "stop",
        "uneven_fit",
        "uneven_evaluate",
        "built_on_one_process",
    ):
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"), **_stop_worker(kind, rank)
        )
        return
    if kind == "metrics":
        np.savez(os.path.join(out_dir, f"{rank}.npz"), **_metrics_worker(rank))
        return
    if kind == "overwritten_state":
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"),
            **_overwritten_state_worker(rank),
        )
        return
    if kind == "conditional_state":
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"),
            **_conditional_state_worker(rank, *args),
        )
        return
    x, y = _data()
    if kind not in (
        "manual",
        "optimizer_state",
        "optimizer_replaced",
        "late_build",
    ):
        if kind == "py_dataset":
            dataset = _Batches(x, y)
        else:
            import tensorflow as tf

            dataset = tf.data.Dataset.from_tensor_slices((x, y)).batch(
                GLOBAL_BATCH
            )
        model = _model(seed=0)
        model.fit(dataset, epochs=2, shuffle=False, verbose=0)
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"), weights=_flat_weights(model)
        )
        return
    # Each process takes its slice of every global batch.
    idx = (
        np.arange(0, len(x), GLOBAL_BATCH)[:, None]
        + rank * PER_PROCESS_BATCH
        + np.arange(PER_PROCESS_BATCH)
    ).ravel()
    if kind == "optimizer_state":
        # A different seed per process, and an optimizer that copies the
        # weights when `fit()` builds it.
        model = _model(seed=rank, optimizer="ScheduleFreeAdamW")
        model.fit(
            x[idx],
            y[idx],
            batch_size=PER_PROCESS_BATCH,
            epochs=2,
            shuffle=False,
            verbose=0,
        )
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"),
            weights=_flat_weights(model),
            optimizer_variables=_flat_optimizer_variables(model),
        )
        return
    if kind == "optimizer_replaced":
        model = _model(seed=rank)
        model.fit(
            x[idx],
            y[idx],
            batch_size=PER_PROCESS_BATCH,
            shuffle=False,
            verbose=0,
        )
        replaced = weakref.ref(model.optimizer)
        # A replaced optimizer kept alive here would also be saved.
        model.compile(optimizer="sgd", loss="mse")
        gc.collect()
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"), released=replaced() is None
        )
        return
    if kind == "late_build":
        # A different seed per process, and no input shape, so the weights
        # are built after `make_train_function()`.
        keras.utils.set_random_seed(rank)
        model = keras.Sequential(
            [keras.layers.Dense(8, activation="relu"), keras.layers.Dense(1)]
        )
        # Its state copies the weights, so it differs per process too.
        model.compile(optimizer="ScheduleFreeAdamW", loss="mse")
        model.make_train_function()
        first = idx[:PER_PROCESS_BATCH]
        model.train_on_batch(x[first], y[first])
        np.savez(
            os.path.join(out_dir, f"{rank}.npz"),
            weights=_flat_weights(model),
            optimizer_variables=_flat_optimizer_variables(model),
        )
        return
    # initialize() synced the seed, so these weights match without a fit.
    synced = _flat_weights(_model(seed=None))
    # A different seed per process, the trainer broadcasts process 0.
    model = _model(seed=rank)
    model.evaluate(x[idx], y[idx], batch_size=PER_PROCESS_BATCH, verbose=0)
    evaluated = _flat_weights(model)
    history = model.fit(
        x[idx],
        y[idx],
        batch_size=PER_PROCESS_BATCH,
        epochs=2,
        shuffle=False,
        verbose=0,
    )
    if rank == 0:
        # The weights are synced by then, so one process can predict alone.
        model.predict(x[:PER_PROCESS_BATCH], verbose=0)
    # A model of its own, so predict() has to do the sync.
    predicted = _model(seed=rank).predict(
        x[:PER_PROCESS_BATCH], batch_size=PER_PROCESS_BATCH, verbose=0
    )
    np.savez(
        os.path.join(out_dir, f"{rank}.npz"),
        synced=synced,
        evaluated=evaluated,
        predicted=predicted,
        weights=_flat_weights(model),
        loss=history.history["loss"],
        mae=history.history["mae"],
    )


def _free_ports(n):
    sockets = [socket.socket() for _ in range(n)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


class DataParallelTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        if "KERAS_MLX_TEST_CPU_WORKERS" in os.environ:
            # Adam turns the rounding of a zero gradient into whole steps, so
            # train the reference on the device of the workers.
            self.addCleanup(mx.set_default_device, mx.default_device())
            mx.set_default_device(mx.cpu)

    def tearDown(self):
        keras.distribution.set_distribution(None)
        super().tearDown()

    def test_initialize_single_process(self):
        keras.distribution.initialize()
        backend_dlib.initialize(num_processes=1, process_id=0)
        self.assertEqual(backend_dlib.num_processes(), 1)
        self.assertEqual(backend_dlib.process_id(), 0)
        self.assertLen(keras.distribution.list_devices(), 1)

    @parameterized.parameters(True, False)
    def test_distribute_tensor(self, with_distribution):
        x = np.ones((4, 2), "float32")
        self.assertIs(keras.distribution.distribute_tensor(x, None), x)
        mesh = keras.distribution.DeviceMesh(
            (2, 1, 2), ["batch", "one", "model"], ["cpu:0"] * 4
        )
        if with_distribution:
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(
                    layout_map=keras.distribution.LayoutMap(mesh)
                )
            )
        # A process already holds its own part of the batch.
        for axes in ([None, None], ["batch", None], ["batch", "one"]):
            layout = keras.distribution.TensorLayout(axes, mesh)
            self.assertIs(keras.distribution.distribute_tensor(x, layout), x)
        for axes in ([None, "model"], ["model", None], [None, "batch"]):
            layout = keras.distribution.TensorLayout(axes, mesh)
            with self.assertRaisesRegex(
                NotImplementedError, "only supports splitting a tensor"
            ):
                keras.distribution.distribute_tensor(x, layout)
        # A layer can return a structure of tensors.
        layout = keras.distribution.TensorLayout(["batch", None], mesh)
        outputs = (x, {"y": x}, None)
        self.assertIs(
            keras.distribution.distribute_tensor(outputs, layout), outputs
        )
        # A scalar has no batch dimension to split.
        for axes in (["batch"], [None]):
            layout = keras.distribution.TensorLayout(axes, mesh)
            for tensor in (1.0, 1, np.float32(1), (x[:, 0], np.ones(()))):
                with self.assertRaisesRegex(ValueError, "more axes than"):
                    keras.distribution.distribute_tensor(tensor, layout)
        layout = keras.distribution.TensorLayout(["batch", "batch"], mesh)
        with self.assertRaisesRegex(ValueError, "only once"):
            keras.distribution.distribute_tensor(x, layout)

    def test_backend_mesh_and_layout(self):
        mesh = keras.distribution.DeviceMesh(
            (1,), ["model"], keras.distribution.list_devices()
        )
        self.assertIs(mesh.backend_mesh, mesh)
        layout = keras.distribution.TensorLayout([None, None], mesh)
        self.assertIs(layout.backend_layout, layout)

    def test_model_parallel_single_process(self):
        x, y = _data()
        expected = _model(seed=0)
        expected.fit(x, y, verbose=0)
        mesh = keras.distribution.DeviceMesh(
            (1,), ["model"], keras.distribution.list_devices()
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        # The model axis has size 1, so the kernels stay whole.
        layout_map[".*kernel"] = (None, "model")
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        model = _model(seed=0)
        model.fit(x, y, verbose=0)
        self.assertAllClose(_flat_weights(model), _flat_weights(expected))
        self.assertAllClose(
            model.predict_on_batch(x), expected.predict_on_batch(x)
        )

    def test_output_layout_keeps_shape(self):
        mesh = keras.distribution.DeviceMesh((2,), ["batch"], ["cpu:0"] * 2)
        layout_map = keras.distribution.LayoutMap(mesh)
        layout_map["dense/output"] = ("batch", None)
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        outputs = keras.layers.Dense(3, name="dense")(np.ones((4, 2)))
        self.assertEqual(outputs.shape, (4, 3))

    def test_sharded_output_layout_raises(self):
        mesh = keras.distribution.DeviceMesh(
            (1, 2), ["batch", "model"], ["cpu:0"] * 2
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        layout_map["dense/output"] = (None, "model")
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        layer = keras.layers.Dense(3, name="dense")
        with self.assertRaisesRegex(
            NotImplementedError, "only supports splitting a tensor"
        ):
            layer(np.ones((4, 2)))

    @_needs_compile
    def test_frozen_weights_are_not_averaged(self):
        model = keras.Sequential(
            [
                keras.Input((4,)),
                keras.layers.Dense(8, trainable=False),
                keras.layers.BatchNormalization(),
                keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="sgd", loss="mse")
        averaged = []

        def all_mean(values, group):
            averaged.append([tuple(value.shape) for value in values])
            return values

        x, y = _data()
        keras.distribution.set_distribution(keras.distribution.DataParallel())
        with (
            mock.patch.object(trainer, "_replica_group", mx.distributed.init),
            mock.patch.object(dlib, "num_processes", lambda: 2),
            mock.patch.object(dlib, "all_mean", all_mean),
        ):
            model.fit(x, y, batch_size=16, epochs=1, verbose=0)
        grads = [(8,), (8,), (8, 1), (1,)]
        # The first trace sends the gradients and which of the four float
        # values it assigned. The second sends the moving mean and variance.
        self.assertEqual(averaged, [grads + [(4,)], grads + [(8,), (8,), (4,)]])

    def test_collective_in_another_compile_is_not_chained(self):
        group = mx.distributed.init()
        summed = mx.compile(lambda x: dlib.all_sum(x, group) * 2.0)
        self.assertAllClose(summed(mx.ones(3)), [2.0] * 3)
        # The trace left no tracer for the next collective to wait for.
        self.assertAllClose(dlib.all_sum(mx.ones(3), group), [1.0] * 3)

    def test_all_mean_chunks_by_dtype_and_size(self):
        values = [
            mx.arange(4, dtype=mx.float32),
            mx.ones((2, 2), mx.float32),
            mx.array([3.0]),
            mx.ones(3, mx.float16),
            mx.array([1.0, 2.0]),
        ]
        sent = []

        def all_sum(x, group):
            sent.append((x.dtype, x.size))
            return x * 2

        group = mock.Mock(size=lambda: 2)
        with (
            mock.patch.object(dlib, "_ALL_MEAN_CHUNK_BYTES", 20),
            mock.patch.object(mx.distributed, "all_sum", all_sum),
        ):
            averaged = dlib.all_mean(values, group)
        # The 32 bytes of the first two reach the limit, a dtype change also
        # starts a new collective. float16 is summed in float32.
        self.assertEqual(
            sent,
            [
                (mx.float32, 8),
                (mx.float32, 1),
                (mx.float32, 3),
                (mx.float32, 2),
            ],
        )
        for value, mean in zip(values, averaged):
            self.assertEqual(mean.dtype, value.dtype)
            self.assertAllClose(mean, value)

    @parameterized.named_parameters(("eager", True), ("compiled", False))
    def test_single_process_step_is_not_chained(self, run_eagerly):
        model = _model(seed=0)
        model.compile(optimizer="sgd", loss="mse", run_eagerly=run_eagerly)
        x, y = _data()
        chained = mock.Mock(side_effect=AssertionError("The step is chained."))
        with mock.patch.object(model, "_chained_step", chained):
            model.train_on_batch(x, y)

    def test_unit_axis_layout_is_replicated(self):
        mesh = keras.distribution.DeviceMesh(
            (2, 1), ["batch", "model"], ["cpu:0"] * 2
        )
        layout = keras.distribution.TensorLayout([None, "model"], mesh)
        variable = keras.Variable(np.ones((2, 3)), layout=layout)
        self.assertAllEqual(variable, np.ones((2, 3)))

    def test_sharded_layout_needs_one_device_per_process(self):
        mesh = keras.distribution.DeviceMesh((2,), ["batch"], ["cpu:0"] * 2)
        layout = keras.distribution.TensorLayout(["batch", None], mesh)
        with self.assertRaisesRegex(ValueError, "one device per process"):
            keras.Variable(np.ones((2, 3)), layout=layout)
        # It fails before the initial value is evaluated.
        with mock.patch("mlx.core.eval") as evaluate:
            with self.assertRaisesRegex(ValueError, "one device per process"):
                keras.Variable(initializer="ones", shape=(2, 3), layout=layout)
        evaluate.assert_not_called()

    @parameterized.named_parameters(("2x2", (2, 2)), ("4x1", (4, 1)))
    def test_layout_needs_distinct_mesh_axis_names(self, shape):
        mesh = keras.distribution.DeviceMesh(
            shape, ["model", "model"], [f"cpu:{i}" for i in range(4)]
        )
        layout = keras.distribution.TensorLayout(["model"], mesh)
        # With (4, 1) the last size would win and replicate the variable.
        with self.assertRaisesRegex(ValueError, "different names"):
            keras.Variable(np.ones((4,)), layout=layout)
        with self.assertRaisesRegex(ValueError, "different names"):
            keras.distribution.distribute_tensor(np.ones((4,)), layout)

    def test_ternary_dense_with_a_sharded_kernel_cannot_quantize(self):
        layout_map = keras.distribution.LayoutMap(_model_mesh())
        layout_map[".*kernel"] = (None, "model")
        with _as_process_0():
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(layout_map=layout_map)
            )
            model = keras.Sequential(
                [keras.Input((4,)), keras.layers.TernaryDense(8, name="t")]
            )
            with (
                _no_collectives(),
                self.assertRaisesRegex(
                    NotImplementedError, re.escape("paths=['sequential/t']")
                ),
            ):
                model.quantize("ternary", verbose=False)
        self.assertFalse(model.layers[0]._is_quantized)

    def test_ternary_quantize_skips_unbuilt_layers(self):
        class Unused(keras.Model):
            def __init__(self):
                super().__init__()
                self.used = keras.layers.Dense(2)
                self.unused = keras.layers.TernaryDense(2)

            def call(self, x):
                return self.used(x)

        model = Unused()
        model(np.ones((1, 4), "float32"))
        with self.assertRaisesRegex(ValueError, "isn't yet built"):
            model.quantize("ternary", verbose=False)

    def test_sharded_layout_must_fit_the_shape(self):
        mesh = keras.distribution.DeviceMesh((2,), ["batch"], ["cpu:0"] * 2)
        layout = keras.distribution.TensorLayout(["batch", None], mesh)
        # The second has fewer rows than tiles.
        for shape in ((3, 2), (1, 2)):
            message = (
                "Each sharded dimension must split evenly over its device "
                f"mesh axis. Received: path=kernel, shape={shape}, layout="
            )
            with self.assertRaisesRegex(ValueError, re.escape(message)):
                keras.Variable(
                    initializer="ones",
                    shape=shape,
                    layout=layout,
                    name="kernel",
                )
        # A layout that leaves the variable whole is checked too.
        one = keras.distribution.DeviceMesh((1,), ["batch"], ["cpu:0"])
        for test_mesh in (mesh, one):
            for axes, shape in (
                (["batch", None, None], (2, 3)),
                ([None, None], ()),
                (["batch"], ()),
            ):
                layout = keras.distribution.TensorLayout(axes, test_mesh)
                with self.assertRaisesRegex(ValueError, "more axes than"):
                    keras.Variable(
                        initializer="ones", shape=shape, layout=layout
                    )
            layout = keras.distribution.TensorLayout(
                ["batch", "batch"], test_mesh
            )
            with self.assertRaisesRegex(ValueError, "only once"):
                keras.Variable(initializer="ones", shape=(2, 2), layout=layout)

    @parameterized.named_parameters(
        (name, *option) for name, option in REJECTED_OPTIONS.items()
    )
    def test_sharded_training_raises_before_collectives(
        self, make_kwargs, message
    ):
        x, y = _data()
        # Shard as process 0 of 2. The error comes before any collective.
        with _as_process_0():
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(
                    layout_map=_sharded_layout_map(_model_mesh())
                )
            )
            model = _sharded_model(norm=False, **make_kwargs())
            with (
                _no_collectives(),
                self.assertRaisesRegex(NotImplementedError, re.escape(message)),
            ):
                model.fit(_Batches(x, y), verbose=0)

    def test_sharded_training_needs_the_distribution(self):
        x, y = _data()
        with _as_process_0():
            # ScheduleFreeAdamW reads the weights when it builds its slots.
            for optimizer in ("adam", "ScheduleFreeAdamW"):
                model = _unscoped_sharded_model(optimizer=optimizer)
                with (
                    self.subTest(optimizer=optimizer),
                    _no_collectives(),
                    self.assertRaisesRegex(ValueError, "distribution=None"),
                ):
                    model.fit(_Batches(x, y), verbose=0)

    @parameterized.named_parameters(
        ("fit", "fit"),
        ("train_on_batch", "train_on_batch"),
        ("evaluate", "evaluate"),
    )
    def test_unscoped_sharded_call_raises_before_reading_data(self, method):
        x, y = _data()
        taken = []

        def batches():
            for i in range(4):
                taken.append(i)
                yield x[i : i + 1], y[i : i + 1]

        args = (x, y) if method == "train_on_batch" else (batches(),)
        with _as_process_0():
            model = _unscoped_sharded_model()
            with (
                _no_collectives(),
                self.assertRaisesRegex(
                    ValueError,
                    re.escape(
                        f"`{method}()` on a model with sharded variables"
                    ),
                ),
            ):
                getattr(model, method)(*args)
        self.assertEmpty(taken)

    @parameterized.named_parameters(
        ("fit", "fit"),
        ("train_on_batch", "train_on_batch"),
        ("evaluate", "evaluate"),
    )
    def test_unscoped_lazy_build_raises_before_gathers(self, method):
        class Sharded(keras.layers.Layer):
            """Shards its kernel with an explicit layout, in any scope."""

            def build(self, input_shape):
                self.kernel = self.add_weight(
                    (input_shape[-1], 2),
                    layout=keras.distribution.TensorLayout(
                        (None, "model"), _model_mesh()
                    ),
                )

            def call(self, x):
                return keras.ops.matmul(x, self.kernel)

        x, _ = _data()
        with _as_process_0():
            model = keras.Sequential([Sharded()])
            model.compile(optimizer="adam", loss="mse")
            with (
                _no_collectives(),
                self.assertRaisesRegex(
                    ValueError,
                    re.escape(
                        f"`{method}()` on a model with sharded variables"
                    ),
                ),
            ):
                getattr(model, method)(x, np.ones((len(x), 2), "float32"))
            self.assertIsNotNone(model.layers[0].kernel._shard)

    def test_sharded_slots_need_sharded_variables(self):
        layout_map = keras.distribution.LayoutMap(_model_mesh())
        # Matches both kernels and their slots, but the first kernel is built
        # whole, so its slots take the layout of the second.
        layout_map[".*(first|second).kernel.*"] = (None, "model")
        first = keras.layers.Dense(8, name="first")
        first.build((None, 4))
        x, y = _data()
        with _as_process_0():
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(layout_map=layout_map)
            )
            model = keras.Sequential(
                [
                    keras.Input((4,)),
                    first,
                    keras.layers.Dense(8, name="second"),
                    keras.layers.Dense(1, name="out"),
                ]
            )
            model.compile(optimizer="adam", loss="mse")
            with (
                _no_collectives(),
                self.assertRaisesRegex(
                    NotImplementedError,
                    re.escape("paths=['first/kernel', 'first/bias']"),
                ),
            ):
                model.fit(_Batches(x, y), verbose=0)

    def test_predict_without_batches_raises(self):
        model = _model(seed=0)
        with self.assertRaisesRegex(
            ValueError, re.escape("batch of input. Received: num_batches=0")
        ):
            model.predict(np.zeros((0, 4), "float32"), verbose=0)

    def test_predict_uncompiled(self):
        x, _ = _data()
        model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(1)])
        expected = x @ model.layers[0].kernel.numpy()
        self.assertAllClose(model.predict(x, verbose=0), expected)
        self.assertAllClose(model.predict_on_batch(x), expected)

    def test_local_model_leaves_distributed_uninitialized(self):
        # Initializing can call MPI_Init, which aborts an app that already
        # called it.
        x, y = _data()
        model = _model(seed=0)
        with mock.patch.object(
            mx.distributed, "init", side_effect=AssertionError
        ):
            model.fit(x, y, verbose=0)
            model.evaluate(x, y, verbose=0)
            model.predict(x, verbose=0)
            model.train_on_batch(x, y)
            model.test_on_batch(x, y)
            model.predict_on_batch(x)
            # An unbuilt model, so predict() builds it on the batch.
            keras.Sequential([keras.layers.Dense(1)]).predict(x, verbose=0)

    def test_predict_stops_after_the_batch(self):
        model = _model(seed=0)

        def stop(logs):
            model.stop_predicting = True

        callback = keras.callbacks.LambdaCallback(on_predict_begin=stop)
        x, _ = _data()
        predicted = model.predict(
            x, batch_size=8, callbacks=[callback], verbose=0
        )
        self.assertAllClose(predicted, model.predict_on_batch(x[:8]))

    def test_predict_reads_variables_after_callbacks(self):
        model = keras.Sequential(
            [
                keras.Input((1,)),
                keras.layers.Dense(
                    1, use_bias=False, kernel_initializer="ones"
                ),
            ]
        )
        kernel = model.layers[0].kernel
        # Assigns without `callback.model`, so the state is not synced.
        callback = keras.callbacks.LambdaCallback(
            on_predict_batch_begin=lambda batch, logs: kernel.assign([[3.0]])
        )
        predicted = model.predict(np.ones((1, 1)), callbacks=[callback])
        self.assertAllClose(predicted, [[3.0]])

    def test_sharded_training_checks_a_late_built_model(self):
        x, y = _data()
        with _as_process_0():
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(
                    layout_map=_sharded_layout_map(_model_mesh())
                )
            )
            optimizer = keras.optimizers.Adam(global_clipnorm=1.0)
            model = _sharded_model(norm=False, built=False, optimizer=optimizer)
            model.make_train_function()
            # The check fails on the build, and again on the retry.
            for _ in range(2):
                with (
                    _no_collectives(),
                    self.assertRaisesRegex(
                        NotImplementedError, "Received: global_clipnorm=1.0"
                    ),
                ):
                    model.fit(_Batches(x, y), verbose=0)
            # The option can change after the check passed.
            optimizer.global_clipnorm = None
            optimizer.clipnorm = 1.0
            with (
                _no_collectives(),
                self.assertRaisesRegex(
                    NotImplementedError, "Received: clipnorm=1.0"
                ),
            ):
                model.fit(_Batches(x, y), verbose=0)
            # So can a constraint.
            optimizer.clipnorm = None
            kernel = model.get_layer("out").kernel
            kernel.constraint = keras.constraints.MaxNorm()
            with (
                _no_collectives(),
                self.assertRaisesRegex(
                    NotImplementedError, "out/kernel, constraint="
                ),
            ):
                model.train_on_batch(x[:8], y[:8])

    def test_predict_with_a_sharded_metric(self):
        layout_map = keras.distribution.LayoutMap(_model_mesh())
        layout_map[".*counts"] = ("model",)
        x, y = _data()
        with _as_process_0():
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(layout_map=layout_map)
            )
            model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(1)])
            metric = _Counts()
            model.compile(optimizer="adam", loss="mse", metrics=[metric])
            # Builds the metric, then raises before any collective.
            with (
                _no_collectives(),
                self.assertRaisesRegex(NotImplementedError, "counts/counts"),
            ):
                model.evaluate(_Batches(x, y), verbose=0)
            self.assertIsNotNone(metric.counts._shard)
            # Predict reads no metric. The mock skips the weight broadcast.
            with mock.patch.object(trainer, "_replica_group", lambda: None):
                dense = model.layers[0]
                expected = x @ dense.kernel.numpy() + dense.bias.numpy()
                self.assertAllClose(model.predict_on_batch(x), expected)
                self.assertAllClose(
                    model.predict(_Batches(x, y), verbose=0), expected
                )

    def test_unsharded_layouts_run_no_collective(self):
        mesh = keras.distribution.DeviceMesh(
            (1, 1), ["batch", "model"], keras.distribution.list_devices()
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        layout_map[".*kernel"] = ("batch", "model")
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        x, y = _data()
        with _no_collectives(), tempfile.TemporaryDirectory() as directory:
            model = _model(seed=0)
            model.fit(x, y, verbose=0)
            model.predict(x, verbose=0)
            model.set_weights(model.get_weights())
            model.save_weights(os.path.join(directory, "model.weights.h5"))
        self.assertIsNone(model.layers[0].kernel._shard)

    def test_layout_from_distribution(self):
        keras.distribution.set_distribution(keras.distribution.DataParallel())
        layer = keras.layers.Dense(3)
        layer.build((None, 2))
        self.assertEqual(layer.kernel._layout.axes, (None, None))

    def test_sharded_rule_needs_one_device_per_process(self):
        mesh = keras.distribution.DeviceMesh((2,), ["batch"], ["cpu:0"] * 2)
        layout_map = keras.distribution.LayoutMap(mesh)
        layout_map["dense/kernel"] = ("batch", None)
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        with self.assertRaisesRegex(ValueError, "one device per process"):
            keras.layers.Dense(3, name="dense").build((None, 2))

    def test_mesh_size_must_match_processes(self):
        device = keras.distribution.list_devices()[:1]
        mesh = keras.distribution.DeviceMesh((2,), ["batch"], device * 2)
        keras.distribution.set_distribution(
            keras.distribution.DataParallel(device_mesh=mesh)
        )
        with self.assertRaisesRegex(ValueError, "one device per process"):
            trainer._replica_group()
        mesh = keras.distribution.DeviceMesh((1,), ["batch"], device)
        keras.distribution.set_distribution(
            keras.distribution.DataParallel(device_mesh=mesh)
        )
        with mock.patch.object(
            keras.distribution.DataParallel,
            "num_processes",
            new_callable=mock.PropertyMock,
            return_value=2,
        ):
            with self.assertRaisesRegex(ValueError, "one device per process"):
                trainer._replica_group()
        mesh = keras.distribution.DeviceMesh(
            (1, 2), ["batch", "model"], device * 2
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        with self.assertRaisesRegex(ValueError, "one device per process"):
            trainer._replica_group()

    def test_uneven_warning_names_the_data_shards(self):
        mesh = keras.distribution.DeviceMesh(
            (2, 2), ["batch", "model"], [f"cpu:{i}" for i in range(4)]
        )
        x, y = _data()
        iterator = trainer.MLXEpochIterator(x, y, batch_size=PER_PROCESS_BATCH)
        iterator.group = mx.distributed.init()
        # Four processes read two data shards, and another has no batch left.
        with (
            mock.patch.object(backend_dlib, "num_processes", lambda: 4),
            mock.patch.object(iterator, "_vote", lambda count: 0),
        ):
            keras.distribution.set_distribution(
                keras.distribution.ModelParallel(
                    layout_map=keras.distribution.LayoutMap(mesh)
                )
            )
            with (
                self.assertWarnsRegex(
                    UserWarning, "Received: num_data_shards=2"
                ),
                self.assertRaises(StopIteration),
            ):
                next(iter(iterator))

    def _run_workers(self, *args, num_processes=NUM_PROCESSES):
        addresses = ",".join(
            f"127.0.0.1:{port}" for port in _free_ports(num_processes)
        )
        with tempfile.TemporaryDirectory() as out_dir:
            workers = []
            logs = []
            try:
                for rank in range(num_processes):
                    env = dict(
                        os.environ,
                        KERAS_DISTRIBUTION_JOB_ADDRESSES=addresses,
                        KERAS_DISTRIBUTION_NUM_PROCESSES=str(num_processes),
                        KERAS_DISTRIBUTION_PROCESS_ID=str(rank),
                        # A script doesn't see keras in the cwd.
                        PYTHONPATH=os.pathsep.join(sys.path),
                    )
                    env.pop("MLX_HOSTFILE", None)
                    env.pop("MLX_RANK", None)
                    # A file, not a pipe, so a full pipe can't block the ring.
                    logs.append(
                        open(os.path.join(out_dir, f"{rank}.log"), "w+")
                    )
                    workers.append(
                        subprocess.Popen(
                            [sys.executable, __file__, out_dir, *args],
                            env=env,
                            stdout=logs[-1],
                            stderr=subprocess.STDOUT,
                        )
                    )
                # A dead worker leaves the others on the ring, so poll them all.
                deadline = time.monotonic() + 300
                running = list(zip(workers, logs))
                while running:
                    for worker, log in list(running):
                        if worker.poll() is None:
                            continue
                        running.remove((worker, log))
                        log.seek(0)
                        self.assertEqual(worker.returncode, 0, log.read())
                    if running and time.monotonic() > deadline:
                        self.fail("The workers did not finish in time.")
                    time.sleep(0.05)
            finally:
                # A worker left alone waits on the ring until it times out.
                for worker in workers:
                    worker.kill()
                    worker.wait()
                for log in logs:
                    log.close()
            results = []
            for rank in range(num_processes):
                with np.load(os.path.join(out_dir, f"{rank}.npz")) as result:
                    results.append(dict(result))
        return results

    def _check_auto_shard(self, kind):
        results = self._run_workers(kind)
        x, y = _data()
        model = _model(seed=0)
        model.fit(
            x, y, batch_size=GLOBAL_BATCH, epochs=2, shuffle=False, verbose=0
        )
        for result in results:
            self.assertTrue(np.isfinite(result["weights"]).all())
            self.assertAllClose(result["weights"], _flat_weights(model))

    def test_auto_shard_py_dataset(self):
        self._check_auto_shard("py_dataset")

    def test_auto_shard_tf_data(self):
        self._check_auto_shard("tf_data")

    @parameterized.named_parameters(
        # Both processes read the whole dataset. The kernels name the batch
        # axis, which has size 1, so they stay whole.
        ("model", 1, 2, "batch"),
        # Two processes read each data shard.
        ("batch_and_model", 2, 2, None),
    )
    def test_model_parallel_matches_single_process(
        self, batch, model, kernel_axis
    ):
        args = [f"{batch}x{model}"]
        if kernel_axis is not None:
            args.append(kernel_axis)
        results = self._run_workers(
            "model_parallel", *args, num_processes=batch * model
        )
        x, y = _data()
        expected = _model(seed=0, metrics=["mae", _Rows(), _LastMean("mean")])
        kwargs = dict(batch_size=PER_PROCESS_BATCH * batch, verbose=0)
        history = expected.fit(x, y, epochs=2, shuffle=False, **kwargs)
        evaluated = expected.evaluate(x, y, return_dict=True, **kwargs)
        for result in results:
            self.assertAllClose(result["weights"], _flat_weights(expected))
            for key, value in history.history.items():
                self.assertAllClose(result[key], value)
            # Every row counts once, however many processes read it.
            self.assertAllEqual(result["rows"], [len(x)] * 2)
            self.assertAllClose(
                result["evaluated"],
                [evaluated[key] for key in sorted(evaluated)],
            )

    @parameterized.named_parameters(("1x2", 1, 2), ("2x2", 2, 2))
    def test_sharded_training_matches_single_process(self, batch, model):
        results = self._run_workers(
            "train", f"{batch}x{model}", num_processes=batch * model
        )
        x, y = _data()
        global_batch = PER_PROCESS_BATCH * batch
        expected = {}
        for name, kwargs in _sharded_runs().items():
            single = _sharded_model(batch == 1, **kwargs)
            history = single.fit(
                x,
                y,
                batch_size=global_batch,
                validation_data=(x, y),
                validation_batch_size=global_batch,
                epochs=2,
                shuffle=False,
                verbose=0,
            )
            evaluated = single.evaluate(
                x, y, batch_size=global_batch, return_dict=True, verbose=0
            )
            expected[name] = {
                "weights": _flat_weights(single),
                "evaluated": [evaluated[k] for k in sorted(evaluated)],
                "predicted": single.predict(x, verbose=0),
                **history.history,
            }
        unbuilt = _sharded_model(batch == 1, built=False)
        unbuilt.make_train_function()
        unbuilt_on_batch = unbuilt.train_on_batch(
            x[:global_batch], y[:global_batch]
        )
        single = _sharded_model(batch == 1)
        on_batch = [
            single.train_on_batch(x[:global_batch], y[:global_batch]),
            single.test_on_batch(x[:global_batch], y[:global_batch]),
        ]
        for rank, result in enumerate(results):
            shard = rank // model
            for name, values in expected.items():
                with self.subTest(rank=rank, run=name):
                    keys = ("weights", "evaluated", "loss", "val_loss", "mae")
                    for key in keys:
                        self.assertAllClose(
                            result[f"{name}_{key}"], values[key], atol=1e-5
                        )
                    # Each data shard predicts every `batch`-th batch.
                    batches = values["predicted"].reshape(
                        -1, PER_PROCESS_BATCH, 1
                    )
                    self.assertAllClose(
                        result[f"{name}_predicted"],
                        batches[shard::batch].reshape(-1, 1),
                        atol=1e-5,
                    )
                    self.assertAllClose(
                        result[f"{name}_called"],
                        values["predicted"][:PER_PROCESS_BATCH],
                        atol=1e-5,
                    )
                    self.assertAllEqual(
                        result[f"{name}_tile_shapes"],
                        result[f"{name}_expected_tile_shapes"],
                    )
                    # Every holder of a tile matches the first, at rank % model.
                    self.assertAllEqual(
                        result[f"{name}_first_tile"],
                        results[rank % model][f"{name}_first_tile"],
                    )
            for key in ("restored", "restored_optimizer"):
                saved, restored, whole = result[key]
                self.assertAllClose(restored, saved)
                self.assertAllClose(whole, saved)
            # Adam keeps two sharded slots per sharded trainable variable.
            trainable, slots = result["adam_sharded_counts"]
            self.assertGreater(trainable, 0)
            self.assertEqual(slots, 2 * trainable)
            self.assertAllClose(result["on_batch"], on_batch, atol=1e-5)
            self.assertAllClose(
                result["on_batch_weights"], _flat_weights(single), atol=1e-5
            )
            self.assertAllClose(
                result["unbuilt_on_batch"], unbuilt_on_batch, atol=1e-5
            )
            self.assertAllClose(
                result["unbuilt_weights"], _flat_weights(unbuilt), atol=1e-5
            )
            if rank == 0:
                self.assertAllClose(
                    result["predicted_alone"],
                    unbuilt.predict(x[:PER_PROCESS_BATCH], verbose=0),
                    atol=1e-5,
                )
            else:
                self.assertIn(
                    f"Received: num_batches=0, process_id={rank}",
                    str(result["no_batch_predict"]),
                )
            self.assertAllClose(
                result["predict_end_weights"], [result["unbuilt_weights"]]
            )
            rows = slice(
                shard * PER_PROCESS_BATCH, (shard + 1) * PER_PROCESS_BATCH
            )
            self.assertAllClose(
                result["predicted_on_batch"],
                single.predict(x[:global_batch], verbose=0)[rows],
                atol=1e-5,
            )

    def test_sharded_gathers_run_in_order(self):
        # Process 0 moves the first kernel by half its own step, and the
        # second kernel gets a zero gradient on process 1.
        expected = [0.96] * 4 + [0.0] * 4
        for result in self._run_workers("branch"):
            for jit_compile in (True, False):
                self.assertAllClose(result[f"jit_{jit_compile}"], expected)

    def test_compiled_step_gathers_unused_weights(self):
        # Process 1 alone has a gradient, 2 per element, so the averaged
        # SGD step scales the kernel by 0.99.
        for result in self._run_workers("unused_gather"):
            for jit_compile in (True, False):
                self.assertAllEqual(result[f"tile_shape_{jit_compile}"], (4, 2))
                self.assertAllClose(
                    result[f"jit_{jit_compile}"], [0.99**2] * 16
                )

    def test_predict_sees_callback_assigns_to_sharded_variables(self):
        for result in self._run_workers("predict_assign"):
            for trainable in (True, False):
                self.assertTrue(result[f"sharded_{trainable}"])
                # Both batches predict with the assigned kernel, and it stays.
                self.assertAllClose(
                    result[f"predicted_{trainable}"], np.full((2, 4), 6.0)
                )
                self.assertAllClose(
                    result[f"kernel_{trainable}"], np.full((2, 4), 3.0)
                )

    @parameterized.parameters(0, 1)
    def test_sharded_state_assigned_on_one_process(self, assigning_rank):
        results = self._run_workers(
            "sharded_conditional_state", str(assigning_rank)
        )
        for result in results:
            self.assertTrue(result["sharded"])
            # Both tiles take the mean, also on the process that kept its own.
            self.assertAllEqual(result["count"], [1.5] * 4)
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])

    def test_compiled_state_assigned_on_one_process(self):
        results = self._run_workers("traced_state")
        for name in ("replicated", "sharded"):
            for jit_compile in (True, False):
                key = f"{name}_{jit_compile}"
                for result in results:
                    self.assertEqual(
                        result[f"{key}_sharded"], name == "sharded"
                    )
                    # Halves of the second step's and the last step's increment.
                    self.assertAllEqual(
                        np.ravel(result[f"{key}_count"]),
                        [1.0] * (4 if name == "sharded" else 1),
                    )
                self.assertAllEqual(
                    results[0][f"{key}_weights"], results[1][f"{key}_weights"]
                )
                self.assertAllClose(
                    results[0][f"{key}_weights"],
                    results[0][f"{name}_False_weights"],
                )

    def _voted_batches(self, case):
        expected = np.ones((2, 2), "float32") @ np.asarray(
            _initializer()((2, 4))
        )
        return expected, self._run_workers("voted_batches", case)

    def test_predict_gathers_for_another_process(self):
        expected, results = self._voted_batches("predict_assign")
        # The bias is two from the second batch.
        self.assertAllClose(results[0]["predicted"], expected + [[0.0], [2.0]])
        self.assertIn(
            "Received: num_batches=0, process_id=1", str(results[1]["error"])
        )

    def test_evaluate_syncs_with_another_process(self):
        _, results = self._voted_batches("evaluate_sync")
        for result in results:
            self.assertAllClose(result["evaluated"], 0.0)
            # Once for the first batch, and again on both after the sync.
            self.assertEqual(result["gathers"], 2)

    @parameterized.named_parameters(
        ("bias", "bias"), ("kernel", "kernel"), ("state", "state")
    )
    def test_evaluate_keeps_a_callback_assign(self, case):
        _, results = self._voted_batches(f"evaluate_assign_{case}")
        # As on one process, later batches read what the callback assigned.
        expected = _evaluate_with_assign(case)
        self.assertAllClose(expected["calls"], 102.0 if case == "state" else 3)
        for result in results:
            self.assertTrue(result["sharded"])
            for key in ("evaluated", "kernel", "bias", "calls"):
                self.assertAllClose(result[key], expected[key], msg=key)

    def test_closed_over_reads_run_in_the_trace(self):
        expected, results = self._voted_batches("closed_over_compile")
        for result in results:
            for read in result["read"]:
                self.assertAllClose(read, expected[:1])
            for summed in result["summed"]:
                self.assertAllClose(summed, [3.0, 3.0])
            self.assertAllClose(result["after"], [1])
        self.assertEqual(results[0]["loss"], results[1]["loss"])

    def test_unscoped_replicated_evaluate_runs_uneven_batches(self):
        _, results = self._voted_batches("unscoped_evaluate")
        self.assertAllClose(results[0]["evaluated"], 0.0)
        # The mean of the two batch losses, 0 and 1.
        self.assertAllClose(results[1]["evaluated"], 0.5)

    def test_unscoped_reads_are_per_process(self):
        _, results = self._voted_batches("unscoped_reads")
        kernel = np.asarray(_initializer()((2, 4)))
        for result in results:
            outputs = result["x"] @ kernel
            self.assertAllClose(result["predicted"], outputs)
            self.assertAllClose(result["predicted_on_batch"], outputs)
            # Each process's own loss, as for replicated variables.
            self.assertAllClose(result["tested"], np.mean(outputs**2))

    def test_unscoped_predict_votes_on_a_sync(self):
        _, results = self._voted_batches("unscoped_predict_sync")
        kernel = np.asarray(_initializer()((2, 4)))
        # Process 0 assigns the bias before its second batch.
        self.assertAllClose(
            results[0]["predicted"],
            results[0]["x"] @ kernel + [[0.0], [2.0], [2.0]],
        )
        self.assertAllClose(results[0]["bias"], [2.0] * 4)
        self.assertAllClose(results[1]["predicted"], results[1]["x"] @ kernel)
        self.assertAllClose(results[1]["bias"], [0.0] * 4)

    def test_predict_needs_a_batch_to_build(self):
        expected, results = self._voted_batches("unbuilt")
        for result in results:
            self.assertIn(
                "needs a batch on every process", str(result["error"])
            )
            self.assertFalse(result["built"])
            self.assertAllClose(result["predicted"], expected)

    def test_predict_builds_on_the_other_process(self):
        expected, results = self._voted_batches("built_once")
        for result in results:
            self.assertAllClose(result["predicted"], expected)

    def test_predict_reads_the_weights_in_a_callback(self):
        expected, results = self._voted_batches("predict_read")
        for result in results:
            self.assertAllClose(result["predicted"], expected)
            self.assertLen(result["reads"], 1)
        self.assertAllEqual(results[0]["reads"], results[1]["reads"])

    def test_predict_builds_a_layer_on_one_process(self):
        expected, results = self._voted_batches("unbuilt_layer")
        for result in results:
            self.assertAllClose(result["predicted"], expected)
            self.assertAllClose(result["predicted_on_batch"], expected)

    def test_predict_build_on_one_process_runs_no_collective(self):
        results = self._run_workers("metrics_on_call")
        for result in results:
            self.assertAllClose(result["predicted"], [[4.0], [4.0]])
            self.assertAllClose(result["predicted_on_batch"], [[4.0], [4.0]])
            self.assertAllClose(result["after"], [3])
        # The two builds on process 1 read the metrics too.
        reads = [int(result["metric_reads"]) for result in results]
        self.assertEqual(reads[1], reads[0] + 2)

    @_needs_compile
    def test_eager_fallback_on_one_process(self):
        results = self._run_workers("fallback")
        self.assertTrue(results[0]["True_compiled"])
        self.assertFalse(results[1]["True_compiled"])
        for result in results:
            self.assertAllClose(
                result["True_weights"], results[0]["False_weights"]
            )
        # A compiled and an eager update can round differently.
        self.assertAllClose(
            results[0]["True_weights"], results[1]["True_weights"]
        )

    def test_rerun_step_counts_once(self):
        results = self._run_workers("rerun_counts")
        initial = keras.initializers.RandomNormal(seed=0)((64,))
        for rank, result in enumerate(results):
            for jit_compile in (True, False):
                # 1 - momentum times the mean of the inputs, 1 and 2.
                self.assertAllClose(
                    result[f"{jit_compile}_moving_mean"], [0.015] * 4
                )
                # Half of process 0's increment.
                self.assertAllClose(
                    result[f"{jit_compile}_state"], np.asarray(initial) + 0.5
                )
                self.assertEqual(result[f"{jit_compile}_iterations"], 4)
                # The loss counts the rows of each batch once.
                self.assertAllEqual(
                    result[f"{jit_compile}_counts"],
                    [3.0, 3.0, 2.0 if rank == 0 else 3.0, 3.0],
                )

    def test_unassigned_state_keeps_its_bits(self):
        results = self._run_workers("unassigned_state", num_processes=3)
        initial = keras.initializers.RandomNormal(seed=0)((64,))
        for jit_compile in (True, False):
            for result in results:
                # A third of the first step's increment.
                self.assertAllClose(
                    result[f"{jit_compile}_averaged"],
                    np.asarray(initial) + 1.0 / 3.0,
                )
                # No process assigns it again, so it keeps its bits.
                self.assertAllEqual(
                    result[f"{jit_compile}_state"], SHIFTED_STATE
                )

    def test_float16_gradients_average_without_overflow(self):
        for result in self._run_workers("float16"):
            self.assertAllClose(result["kernel"], np.full((4, 1), -4.0))

    def test_processes_must_shard_alike(self):
        for result in self._run_workers("different_shards"):
            self.assertIn(
                "Every process must shard the same variables",
                str(result["error"]),
            )

    @_needs_compile
    def test_steady_train_step_runs_no_eager_collective(self):
        results = self._run_workers("steady_step")
        for result in results:
            self.assertEqual(result["steady"], 0)
            # The new kernel and bias.
            self.assertEqual(str(result["grown"]), "[(8, 1), (1,)]")
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])

    def test_custom_train_step_averages_state(self):
        results = self._run_workers("custom_step")
        for result in results:
            self.assertAllClose(result["Sequential"], result["_CustomStep"])
        self.assertAllEqual(
            results[0]["_CustomStep"], results[1]["_CustomStep"]
        )

    def test_metrics_reduce_in_order(self):
        results = self._run_workers("metric_order")
        for result in results:
            # Process 0 predicts ones for one row, process 1 fours for two.
            self.assertAllClose(result["loss"], [8.5] * 2)
            self.assertAllClose(result["mae"], [2.5] * 2)
            # Both labels get the same scores.
            self.assertAllClose(result["auc"], [0.5] * 2)
            self.assertAllEqual(result["weights"], np.ones(16))

    def test_swapped_layer_gets_a_new_train_step(self):
        results = self._run_workers("swapped")
        # One process with both batches computes the loss of their rows.
        _, loss = _swapped_model((slice(0, 16), slice(16, 28)))
        for result in results:
            self.assertAllEqual(result["late_tile_shape"], (4, 2))
            self.assertAllClose(result["loss"], loss, atol=1e-5)
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])

    def test_sharded_layer_added_after_training(self):
        results = self._run_workers("grown")
        for jit_compile in (True, False):
            model, losses = _grown_model(jit_compile)
            for result in results:
                self.assertAllEqual(
                    result[f"late_tile_shape_{jit_compile}"], (2, 1)
                )
                self.assertAllClose(
                    result[f"weights_{jit_compile}"],
                    _flat_weights(model),
                    atol=1e-5,
                )
                self.assertAllClose(
                    result[f"losses_{jit_compile}"], losses, atol=1e-5
                )

    def test_batch_methods_release_gathered_weights(self):
        for result in self._run_workers("batch_state"):
            # The whole kernel is twice the tile.
            for name in ("test", "predict"):
                self.assertLess(
                    result[f"{name}_held_bytes"], result["tile_bytes"]
                )

    def test_sharded_state_matches_data_parallel(self):
        sharded = self._run_workers("state", "2x2", num_processes=4)
        replicated = self._run_workers("state")
        for rank, result in enumerate(sharded):
            for path in (
                "sequential/norm/moving_mean",
                "sequential/norm/moving_variance",
                "sequential/second/kernel",
            ):
                self.assertIn(path, result["sharded"])
            self.assertEmpty(replicated[rank // 2]["sharded"])
            # The moving statistics are averaged over the data shards. Not
            # averaging is off by 1e-2, Metal rounding by 2e-5.
            self.assertAllClose(
                result["weights"], replicated[rank // 2]["weights"], atol=1e-4
            )
            self.assertAllEqual(*result["frozen"])

    @parameterized.named_parameters(("1x2", 1, 2), ("2x2", 2, 2))
    def test_sharded_variables(self, batch, model):
        results = self._run_workers(
            "tiles", f"{batch}x{model}", num_processes=batch * model
        )
        expected = np.asarray(_initializer()((4, 6)))
        sizes = {"batch": batch, "model": model}
        for rank, result in enumerate(results):
            index = dict(zip(("batch", "model"), divmod(rank, model)))
            for name, axes in SHARDED_LAYOUTS.items():
                tile = expected
                for dim, axis in enumerate(axes):
                    if axis is not None:
                        tile = np.split(tile, sizes[axis], dim)[index[axis]]
                self.assertAllClose(result[f"{name}_value"], expected)
                self.assertAllClose(result[f"{name}_tile"], tile)
                self.assertAllEqual(
                    result[f"{name}_assigned"], np.arange(24).reshape(4, 6)
                )
                self.assertTrue(result[f"{name}_signbit"].all())
                for dtype in ("int32", "bfloat16"):
                    self.assertAllEqual(
                        result[f"{name}_{dtype}"], np.arange(24).reshape(4, 6)
                    )
                    self.assertEqual(result[f"{name}_{dtype}_dtype"], dtype)
            self.assertAllEqual(result["drawn"], result["drawn_whole"])

    def test_sharded_variable_storage(self):
        results = self._run_workers("storage")
        expected = np.asarray(_initializer()((4, 6)))
        for rank, result in enumerate(results):
            for key in ("numpy", "array", "converted", "tensor"):
                self.assertAllClose(result[key], expected)
            self.assertAllClose(result["plus_one"], expected + 1)
            self.assertAllClose(result["row"], expected[1])
            self.assertAllClose(result["minus_one"], expected - 1)
            self.assertTrue(result["tile_assign_raises"])
            self.assertNotIn("value", str(result["repr"]))
            self.assertAllEqual(result["mapped"], np.ones((4, 6)))
            self.assertAllEqual(result["symbolic_shape"], (4, 6))
            self.assertAllEqual(
                result["assigned_local"], np.repeat([[0, 1]] * 4, 3, axis=1)
            )
            self.assertAllEqual(result["ints"], np.arange(8).reshape(4, 2))
            self.assertAllEqual(result["dtypes"], ["int32", "bfloat16"])
            self.assertAllEqual(result["halves"], np.ones(4))
            self.assertEqual(result["scalar"], 3.0)
            self.assertFalse(result["scalar_sharded"])
            # Only the tile stays, half of the 4 MiB value.
            for name in ("columns", "rows"):
                tile_bytes = result[f"{name}_tile_bytes"]
                self.assertEqual(tile_bytes, 2**21)
                self.assertLess(result[f"{name}_held_bytes"], 1.5 * tile_bytes)

            self.assertAllEqual(result["kernel_tile_shape"], (2, 8))
            self.assertAllClose(result["weights"], result["expected_weights"])
            self.assertEqual(*result["count_params"])
            self.assertAllEqual(*result["summaries"])
            self.assertEqual(*result["optimizer_shapes"])
            self.assertAllClose(result["loaded"], result["weights"])
            self.assertAllClose(result["restored"], result["weights"])
            for key in ("loaded_whole", "restored_whole"):
                self.assertAllClose(result[key], result["expected_weights"])
            self.assertAllClose(
                result["set_weights"], 2 * result["expected_weights"]
            )

            rows = slice(2 * rank, 2 * rank + 2)
            self.assertAllClose(result["data_parallel_tile"], expected[rows])
            self.assertAllClose(result["data_parallel_value"], expected)

    def test_metric_aggregation(self):
        results = self._run_workers("metrics")
        last = _last_means()
        for result in results:
            sources = ("trained", "tested", "evaluated", "metrics_result")
            for source in sources:
                self.assertAllClose(
                    result[f"{source}_float32_mean"], np.mean(last)
                )
                self.assertAllClose(
                    result[f"{source}_float32_only_first_replica"], last[0]
                )
                # The OR of one True and one False.
                self.assertEqual(result[f"{source}_bool_mean"], 1)

    @parameterized.parameters(0, 1)
    def test_state_assigned_on_one_process(self, assigning_rank):
        results = self._run_workers("conditional_state", str(assigning_rank))
        for result in results:
            # Each step averages one increment with the other's zero.
            self.assertAllEqual(result["count"], 1.5)
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])

    def test_state_overwritten_on_one_process(self):
        results = self._run_workers("overwritten_state")
        batch_sum = 4.0 * PER_PROCESS_BATCH
        for result in results:
            # Process 1 carries the first step's mean into the second.
            self.assertAllEqual(result["last"], 0.75 * batch_sum)
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])

    def test_stop_on_one_process(self):
        results = self._run_workers("stop")
        for result in results:
            self.assertEqual(result["batch_epochs"], 1)
            self.assertEqual(result["batch_steps"], 2)
            self.assertEqual(result["last_batch_epochs"], 1)
            self.assertEqual(result["last_batch_steps"], 8)
            self.assertEqual(result["epoch_epochs"], 2)
            self.assertEqual(result["epoch_steps"], 16)
            # Every process sees the stop by the end of the epoch.
            self.assertAllEqual(result["batch_stopping"], [True])
            self.assertAllEqual(result["last_batch_stopping"], [True])
            self.assertAllEqual(result["epoch_stopping"], [False, False])
            for name in ("batch", "last_batch", "epoch"):
                self.assertEqual(result[f"{name}_warnings"], 0)
        for name in ("batch", "last_batch", "epoch"):
            self.assertAllEqual(
                results[0][f"{name}_weights"], results[1][f"{name}_weights"]
            )

    def test_uneven_fit(self):
        results = self._run_workers("uneven_fit")
        for name, (sizes, _, _, epochs) in UNEVEN_FITS.items():
            # Both run the smaller batch count each epoch.
            for result in results:
                self.assertEqual(
                    result[f"{name}_steps"],
                    epochs * min(sizes) // PER_PROCESS_BATCH,
                )
            for key in ("batches", "val_loss", "weights"):
                self.assertAllClose(
                    results[0][f"{name}_{key}"], results[1][f"{name}_{key}"]
                )
            # Only the process with the extra batches warns.
            longer = int(sizes[1] > sizes[0])
            self.assertGreater(results[longer][f"{name}_warnings"], 0)
            self.assertEqual(results[1 - longer][f"{name}_warnings"], 0)

    def test_built_on_one_process(self):
        results = self._run_workers("built_on_one_process")
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])

    def test_uneven_evaluate(self):
        results = self._run_workers("uneven_evaluate")
        x, y = _data()
        # Both run 3 batches, so process 0 leaves out its last 2.
        kept = np.r_[0:24, 40:64]
        expected = _model(seed=0).evaluate(
            x[kept], y[kept], batch_size=PER_PROCESS_BATCH, verbose=0
        )
        for rank, result in enumerate(results):
            self.assertAllClose(result["one_step"], expected)
            self.assertAllClose(result["chunked"], expected)
            self.assertAllEqual(result["one_step_batches"], [0, 1, 2])
            self.assertAllEqual(result["chunked_batches"], [2])
            for name in ("one_step", "chunked"):
                self.assertEqual(result[f"{name}_warnings"] > 0, rank == 0)
                self.assertFalse(result[f"{name}_stop_evaluating"])
            # Process 1 stops after its first batch, and process 0 with it.
            self.assertAllEqual(result["stopped_batches"], [0])
            self.assertTrue(result["stopped_stop_evaluating"])
            self.assertEqual(result["stopped_warnings"], 0)
        self.assertAllClose(results[0]["stopped"], results[1]["stopped"])

    def test_optimizer_state_broadcast(self):
        results = self._run_workers("optimizer_state")
        x, y = _data()
        model = _model(seed=0, optimizer="ScheduleFreeAdamW")
        model.fit(
            x, y, batch_size=GLOBAL_BATCH, epochs=2, shuffle=False, verbose=0
        )
        for key, expected in (
            ("weights", _flat_weights(model)),
            ("optimizer_variables", _flat_optimizer_variables(model)),
        ):
            for result in results:
                self.assertAllClose(result[key], expected)
            self.assertAllEqual(results[0][key], results[1][key])

    def test_replaced_optimizer_is_released(self):
        for result in self._run_workers("optimizer_replaced"):
            self.assertTrue(result["released"])

    def test_weights_built_late_are_broadcast(self):
        results = self._run_workers("late_build")
        for key in ("weights", "optimizer_variables"):
            self.assertAllEqual(results[0][key], results[1][key])

    def test_matches_single_process(self):
        results = self._run_workers("manual")

        x, y = _data()
        model = _model(seed=0)
        predicted = model.predict(x[:PER_PROCESS_BATCH], verbose=0)
        history = model.fit(
            x,
            y,
            batch_size=GLOBAL_BATCH,
            epochs=2,
            shuffle=False,
            verbose=0,
        )
        self.assertAllEqual(results[0]["synced"], results[1]["synced"])
        # evaluate() starts the replicas from process 0's weights.
        self.assertAllEqual(results[0]["evaluated"], results[1]["evaluated"])
        # predict() starts the replicas from process 0's weights too.
        for result in results:
            self.assertAllClose(result["predicted"], predicted)
        for result in results:
            self.assertAllClose(result["weights"], _flat_weights(model))
            self.assertAllClose(result["loss"], history.history["loss"])
            self.assertAllClose(result["mae"], history.history["mae"])
        self.assertAllEqual(results[0]["weights"], results[1]["weights"])


if __name__ == "__main__":
    _worker(*sys.argv[1:])
