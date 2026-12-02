"""Tests for `keras.distribution` on the MLX backend.

The multi process test runs this file as two workers on the ring backend,
then checks that they end with the weights a single process gets on the
global batches.
"""

import os
import socket
import subprocess
import sys
import tempfile
import time
from unittest import mock

import mlx.core as mx
import numpy as np

import keras
from keras.src import testing
from keras.src.backend import distribution_lib as backend_dlib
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


def _model(seed, metrics=("mae",), hidden_layers=1):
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
    model.compile(optimizer="adam", loss="mse", metrics=list(metrics))
    return model


def _flat_weights(model):
    return np.concatenate([w.ravel() for w in model.get_weights()])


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


def _worker(out_dir, kind):
    keras.distribution.initialize()
    keras.distribution.set_distribution(
        keras.distribution.DataParallel(
            auto_shard_dataset=kind in ("py_dataset", "tf_data")
        )
    )
    rank = backend_dlib.process_id()
    if kind == "metrics":
        np.savez(os.path.join(out_dir, f"{rank}.npz"), **_metrics_worker(rank))
        return
    x, y = _data()
    if kind != "manual":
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

    def test_distribute_tensor(self):
        x = np.ones((4, 2), "float32")
        self.assertIs(backend_dlib.distribute_tensor(x, None), x)
        replicated = keras.distribution.TensorLayout([None, None])
        self.assertIs(backend_dlib.distribute_tensor(x, replicated), x)
        sharded = keras.distribution.TensorLayout(["batch", None])
        with self.assertRaises(NotImplementedError):
            backend_dlib.distribute_tensor(x, sharded)

    def test_backend_mesh_and_layout(self):
        mesh = keras.distribution.DeviceMesh(
            (1,), ["model"], keras.distribution.list_devices()
        )
        self.assertIs(mesh.backend_mesh, mesh)
        layout = keras.distribution.TensorLayout([None, None], mesh)
        self.assertIs(layout.backend_layout, layout)

    def test_model_parallel_raises(self):
        mesh = keras.distribution.DeviceMesh(
            (1,), ["model"], keras.distribution.list_devices()
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        x, y = _data()
        model = _model(seed=0)
        with self.assertRaises(NotImplementedError):
            model.fit(x, y, verbose=0)
        with self.assertRaises(NotImplementedError):
            model.predict(x, verbose=0)
        with self.assertRaises(NotImplementedError):
            model.predict_on_batch(x)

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
        with (
            mock.patch.object(trainer, "_replica_group", mx.distributed.init),
            mock.patch.object(trainer, "average_gradients", average_gradients),
        ):
            model.fit(x, y, batch_size=16, epochs=1, verbose=0)
        # The gradients, then the moving mean and variance.
        self.assertEqual(averaged[:2], [4, 2])

    def test_sharded_layout_raises(self):
        mesh = keras.distribution.DeviceMesh(
            (1,), ["batch"], keras.distribution.list_devices()
        )
        layout = keras.distribution.TensorLayout(["batch", None], mesh)
        with self.assertRaisesRegex(NotImplementedError, "every axis"):
            keras.Variable(np.ones((2, 3)), layout=layout)
        with self.assertRaisesRegex(NotImplementedError, "every axis"):
            keras.layers.Layer().add_weight(
                shape=(2, 3), initializer="ones", layout=layout
            )

    def test_sharded_layout_raises_before_initializer_eval(self):
        mesh = keras.distribution.DeviceMesh(
            (1,), ["batch"], keras.distribution.list_devices()
        )
        layout = keras.distribution.TensorLayout(["batch"], mesh)
        with mock.patch("mlx.core.eval") as evaluate:
            with self.assertRaises(NotImplementedError):
                keras.Variable(initializer="ones", shape=(2,), layout=layout)
        evaluate.assert_not_called()

    def test_layout_from_distribution(self):
        keras.distribution.set_distribution(keras.distribution.DataParallel())
        layer = keras.layers.Dense(3)
        layer.build((None, 2))
        self.assertEqual(layer.kernel._layout.axes, (None, None))

    def test_sharded_rule_from_distribution_raises(self):
        mesh = keras.distribution.DeviceMesh(
            (1,), ["batch"], keras.distribution.list_devices()
        )
        layout_map = keras.distribution.LayoutMap(mesh)
        layout_map["dense/kernel"] = ("batch", None)
        keras.distribution.set_distribution(
            keras.distribution.ModelParallel(layout_map=layout_map)
        )
        with self.assertRaises(NotImplementedError):
            keras.layers.Dense(3).build((None, 2))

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

    def _run_workers(self, *args):
        addresses = ",".join(
            f"127.0.0.1:{port}" for port in _free_ports(NUM_PROCESSES)
        )
        with tempfile.TemporaryDirectory() as out_dir:
            workers = []
            logs = []
            try:
                for rank in range(NUM_PROCESSES):
                    env = dict(
                        os.environ,
                        KERAS_DISTRIBUTION_JOB_ADDRESSES=addresses,
                        KERAS_DISTRIBUTION_NUM_PROCESSES=str(NUM_PROCESSES),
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
            for rank in range(NUM_PROCESSES):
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
