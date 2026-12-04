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
from absl.testing import parameterized

import keras
from keras.src import testing
from keras.src.backend import distribution_lib as backend_dlib
from keras.src.backend.common.symbolic_scope import SymbolicScope
from keras_mlx.src import trainer

NUM_PROCESSES = 2
PER_PROCESS_BATCH = 8
GLOBAL_BATCH = PER_PROCESS_BATCH * NUM_PROCESSES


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
def _no_collectives():
    """Fail on any collective run inside the block."""

    def collective(*args, **kwargs):
        raise AssertionError("A collective ran.")

    with (
        mock.patch.object(mx.distributed, "all_gather", collective),
        mock.patch.object(mx.distributed, "all_sum", collective),
        mock.patch.object(mx.distributed, "all_min", collective),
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
    x, y = _data()
    errors = []
    for run in (
        lambda: model.fit(x, y, verbose=0),
        lambda: model.evaluate(x, y, verbose=0),
        lambda: model.predict(x, verbose=0),
    ):
        try:
            with _no_collectives():
                run()
        except NotImplementedError as e:
            errors.append(str(e))
    results["errors"] = errors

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

    def build(self, input_shape):
        self.kernel = self.add_weight((4, 1), initializer="ones")
        self.count = self.add_weight((), initializer="zeros", trainable=False)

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


def _worker(out_dir, kind, *args):
    if "KERAS_MLX_TEST_CPU_WORKERS" in os.environ:
        # Several processes on a hosted runner's GPU hit Metal timeouts.
        mx.set_default_device(mx.cpu)
    keras.distribution.initialize()
    workers = {
        "model_parallel": _model_parallel_worker,
        "tiles": _tiles_worker,
        "storage": _storage_worker,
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

        def average_gradients(values, group):
            averaged.append(len(values))
            return values

        x, y = _data()
        keras.distribution.set_distribution(keras.distribution.DataParallel())
        with (
            mock.patch.object(trainer, "_replica_group", mx.distributed.init),
            mock.patch.object(trainer, "average_gradients", average_gradients),
        ):
            model.fit(x, y, batch_size=16, epochs=1, verbose=0)
        # The gradients, then the moving mean and variance.
        self.assertEqual(averaged[:2], [4, 2])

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
        mesh = keras.distribution.DeviceMesh(
            (1, 2), ["batch", "model"], ["cpu:0", "cpu:1"]
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        layout_map[".*kernel"] = (None, "model")
        with (
            mock.patch.object(backend_dlib, "num_processes", lambda: 2),
            mock.patch.object(backend_dlib, "process_id", lambda: 0),
        ):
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
            self.assertLen(result["errors"], 3)
            for error in result["errors"]:
                self.assertIn("sharded variables", error)
                self.assertIn("dense", error)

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
