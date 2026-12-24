"""Tests for variables split over processes with `ModelParallel`."""

import contextlib
import os
import sys
import types
from unittest import mock

import mlx.core as mx
import numpy as np
from absl.testing import parameterized
from distributed_workers import run_workers

import keras
from keras import ops
from keras.src import testing
from keras.src.backend.common import AutocastScope
from keras.src.backend.common.symbolic_scope import in_symbolic_scope
from keras_mlx.src import distribution_lib
from keras_mlx.src import keras_hub as hook
from keras_mlx.src.variable import Variable

VOCABULARY, SEQUENCE, DIM = 12, 5, 12
# Name, op, weight shape and the axes to split. The dimensions divide by the 2
# and 3 processes of the tests.
OPS = [
    ("matmul", lambda x, w: ops.matmul(x, w), (DIM, 6), (0, 1)),
    ("matmul_1d", lambda x, w: ops.matmul(x[0, 0], w), (DIM, 6), (0, 1)),
    (
        "einsum",
        lambda x, w: ops.einsum("abc,cde->abde", x, w),
        (DIM, 6, 2),
        (0, 1),
    ),
    (
        "einsum_first",
        lambda x, w: ops.einsum("cd, abc -> abd", w, x),
        (DIM, 6),
        (0, 1),
    ),
    (
        "einsum_ellipsis",
        lambda x, w: ops.einsum("...c,cd->...d", x, w),
        (DIM, 6),
        (0, 1),
    ),
    (
        "einsum_shared",
        lambda x, w: ops.einsum("abc,c->abc", x, w),
        (DIM,),
        (0,),
    ),
    (
        "einsum_summed",
        lambda x, w: ops.einsum("abc,cd->ab", x, w),
        (DIM, 6),
        (0, 1),
    ),
    (
        "take",
        lambda x, w: ops.take(w, _tokens(), axis=0),
        (VOCABULARY, 6),
        (0, 1),
    ),
    (
        "take_negative",
        lambda x, w: ops.take(w, [-1, 0, -12, 5], axis=0),
        (VOCABULARY, 6),
        (0, 1),
    ),
    (
        "take_last",
        lambda x, w: ops.take(w, [[1, 5], [0, 3]], axis=-1),
        (6, 12, 6),
        (0, 1, 2),
    ),
    (
        "take_scalar",
        lambda x, w: ops.take(w, 7, axis=0),
        (VOCABULARY, 6),
        (0, 1),
    ),
]
# These read the whole weight.
GATHERED = [
    ("add", lambda x, w: x + w, (DIM,), (0,)),
    (
        "transpose",
        lambda x, w: ops.matmul(x, ops.transpose(w)),
        (6, DIM),
        (0, 1),
    ),
    ("take_flat", lambda x, w: ops.take(w, [3, 20]), (6, DIM), (0, 1)),
    ("einsum_both", lambda x, w: ops.einsum("ab,cb->ac", w, w), (6, 6), (0, 1)),
    (
        "einsum_three",
        lambda x, w: ops.einsum(
            "abc,cd,de->abe", x, w, np.ones((6, 2), "float32")
        ),
        (DIM, 6),
        (0, 1),
    ),
]


def _tokens():
    return np.random.default_rng(0).integers(0, VOCABULARY, (4, SEQUENCE))


# The loop of `_generate` stops partway at this sum of the tokens so far.
_STOP = int(_tokens()[:, 0].sum()) + 30


def _inputs():
    return (
        np.random.default_rng(1)
        .normal(size=(4, SEQUENCE, DIM))
        .astype("float32")
    )


def _weight(shape):
    return np.random.default_rng(2).normal(size=shape).astype("float32")


def _run_op(op, weight):
    x = mx.array(_inputs())
    outputs = op(x, weight)
    scale = mx.arange(outputs.size, dtype=mx.float32).reshape(outputs.shape)
    # The gradient of the input adds up over the processes.
    gradient = mx.grad(lambda x: mx.sum(op(x, weight) * scale))(x)
    compiled = mx.compile(lambda x: op(x, weight))(x)
    # Some ops ignore `x`, and a mapped output must depend on it.
    mapped = ops.vectorized_map(
        lambda x: op(x, weight) + 0 * x[0, 0, 0], mx.stack([x, 2 * x])
    )
    return {
        "outputs": outputs,
        "gradient": gradient,
        "compiled": compiled,
        "mapped": mapped,
    }


def _run_dtypes(weight_of):
    # Each half of the float16 sum overflows, and the whole one is 0.
    x = np.repeat([[300.0]], 6, axis=1)
    large = np.repeat([[300.0], [-300.0]], 3, axis=0)
    results = {
        "matmul_float16": ops.matmul(
            ops.cast(x, "float16"), weight_of(large, "float16")
        ),
        "einsum_float16": ops.einsum(
            "ab,bc->ac", ops.cast(x, "float16"), weight_of(large, "float16")
        ),
    }
    results["matmul_complex64"] = ops.imag(
        ops.matmul(
            ops.cast(np.arange(6)[None] * 1j, "complex64"),
            weight_of(np.ones((6, 1)), "float16"),
        )
    )
    ints = np.arange(-9, 9).reshape(6, 3)
    for dtype in ("int8", "bfloat16", "bool"):
        x = ops.cast(np.ones((2, 6)), dtype)
        results[f"matmul_{dtype}"] = ops.matmul(x, weight_of(ints, dtype))
        results[f"take_{dtype}"] = ops.take(
            weight_of(ints, dtype), [5, 0], axis=0
        )
    dtypes = {
        k: keras.backend.standardize_dtype(v.dtype) for k, v in results.items()
    }
    results = {
        k: ops.convert_to_numpy(ops.cast(v, "float32"))
        for k, v in results.items()
    }
    for key, dtype in dtypes.items():
        results[f"{key}/{dtype}"] = True
    return results


class _CustomSteps(keras.Model):
    """Reads and copies the state, which the default steps only pass on."""

    def test_step(self, state, data):
        trainable, non_trainable, metrics = state
        logs, state = super().test_step(state, data)
        return logs, ([v * 1.0 for v in trainable], *state[1:])

    def predict_step(self, state, data):
        outputs, state = super().predict_step(state, data)
        return outputs + sum(ops.sum(v) for v in state[0]), state


def _run_custom_steps():
    keras.utils.set_random_seed(0)
    inputs = keras.Input((DIM,))
    outputs = keras.layers.Dense(12, name="gate")(inputs)
    model = _CustomSteps(inputs, keras.layers.Dense(3, name="down")(outputs))
    model.compile("sgd", "mse", steps_per_execution=2)
    x = _inputs()[:, 0]
    evaluated = model.evaluate(x, x[:, :3], batch_size=1, verbose=0)
    return {
        "custom/evaluate": evaluated,
        "custom/kernel": model.get_layer("gate").kernel,
        "custom/predict": model.predict(x, batch_size=1, verbose=0),
    }


class _Stop(keras.callbacks.Callback):
    """Stops the loop after two batches, on the last process alone."""

    def on_predict_batch_end(self, batch, logs=None):
        last = distribution_lib.num_processes() - 1
        if batch == 1 and distribution_lib.process_id() == last:
            self.model.stop_predicting = True

    def on_test_batch_end(self, batch, logs=None):
        last = distribution_lib.num_processes() - 1
        if batch == 1 and distribution_lib.process_id() == last:
            self.model.stop_evaluating = True


class _Conditional(keras.layers.Layer):
    """Counts the batches with a positive sum, and loops over the kernel."""

    def build(self, input_shape):
        self.count = self.add_weight(
            shape=(6,), initializer="zeros", trainable=False, name="count"
        )
        self.kernel = self.add_weight(
            shape=(6, 6), regularizer="l2", name="kernel"
        )

    def call(self, x):
        def increment():
            self.count.assign_add(ops.ones((6,)))
            return x

        x = ops.cond(ops.sum(x) > 0, increment, lambda: x)
        return ops.while_loop(
            lambda x: ops.sum(x) > 0,
            lambda x: ops.matmul(x, self.kernel),
            x,
            maximum_iterations=1,
        )


def _run_state():
    """Runs what reads or writes sharded variables outside of a plain step."""
    keras.utils.set_random_seed(0)
    layer = _Conditional(name="conditional")
    dense = keras.layers.Dense(12, trainable=False, name="gate")
    model = keras.Sequential([keras.Input((6,)), layer, dense])
    model.compile("sgd", "mse")
    x = np.ones((4, 6), "float32") * [[1], [-1], [1], [1]]
    results = {
        "stopped": model.predict(
            x, batch_size=1, verbose=0, callbacks=[_Stop()]
        ),
        "count": np.array(layer.count),
        "regularized": model.evaluate(x, np.ones((4, 12)), verbose=0),
    }
    # The model can also run after its distribution scope ends.
    distribution = keras.distribution.distribution()
    keras.distribution.set_distribution(None)
    stop = {"batch_size": 1, "verbose": 0, "callbacks": [_Stop()]}
    results["stopped_outside"] = model.predict(x, **stop)
    results["evaluate_outside"] = model.evaluate(x, np.ones((4, 12)), **stop)
    keras.distribution.set_distribution(distribution)
    before = np.array(layer.count)
    mapping = [(layer.count, 10 * ops.ones((6,)))]
    with keras.StatelessScope(mapping) as scope:
        model.predict_on_batch(x)
    results["scope"] = scope.get_current_value(layer.count)
    results["scope_change"] = np.array(layer.count) - before
    model.run_eagerly = True
    with AutocastScope("float16"):
        model.predict_on_batch(x)
    results["stored_as_float32"] = dense.kernel._value.dtype == mx.float32
    for name, kernel in (("sum", layer.kernel), ("gather", dense.kernel)):

        def loss(x):
            outputs = ops.vectorized_map(lambda row: ops.matmul(row, kernel), x)
            return ops.sum(ops.square(outputs))

        results[f"{name}_mapped_take"] = ops.vectorized_map(
            lambda indices: ops.take(kernel, indices, axis=0),
            mx.array([[0, 5], [3, -1], [2, 2]]),
        )
        results[f"{name}_gradient"] = mx.grad(loss)(mx.array(x, mx.float32))
    return {f"state/{k}": np.array(v) for k, v in results.items()}


def _distribute(num_processes):
    mesh = keras.distribution.DeviceMesh(
        (1, num_processes),
        ["batch", "model"],
        keras.distribution.list_devices(),
    )
    # The layout of KerasHub's Llama.
    layout_map = keras.distribution.LayoutMap(mesh)
    layout_map["tokens/embeddings"] = ("model", "batch")
    layout_map["attention/(query|key|value)/kernel"] = ("model", "batch", None)
    layout_map["attention/attention_output/kernel"] = ("model", None, "batch")
    layout_map["(gate|frozen)/kernel"] = ("batch", "model")
    layout_map["down/kernel"] = ("model", "batch")
    # Read whole by their layers.
    layout_map["scale/scale"] = ("model",)
    layout_map["count/count"] = ("model",)
    layout_map[".*conditional/count"] = ("model",)
    layout_map[".*conditional/kernel"] = ("model", None)
    layout_map["sequential.*/gate/kernel"] = (None, "model")
    keras.distribution.set_distribution(
        keras.distribution.ModelParallel(
            layout_map=layout_map,
            # Every process reads all the data.
            auto_shard_dataset=False,
        )
    )
    return mesh


class _Scale(keras.layers.Layer):
    def build(self, input_shape):
        self.scale = self.add_weight(shape=input_shape[-1:], name="scale")

    def call(self, x):
        return x * self.scale


class _Count(keras.layers.Layer):
    """Assigns to a sharded variable in every call."""

    def build(self, input_shape):
        self.count = self.add_weight(
            shape=(6,), initializer="zeros", trainable=False, name="count"
        )

    def call(self, x):
        self.count.assign(self.count + ops.arange(6, dtype="float32"))
        return x


def _model(**kwargs):
    keras.utils.set_random_seed(0)
    inputs = keras.Input((SEQUENCE,), dtype="int32")
    x = keras.layers.Embedding(VOCABULARY, DIM, name="tokens")(inputs)
    x = x + keras.layers.MultiHeadAttention(6, 2, name="attention")(x, x)
    x = _Scale(name="scale")(_Count(name="count")(x))
    x = keras.layers.Dense(24, "gelu", name="gate")(x)
    x = keras.layers.Dense(12, name="frozen", trainable=False)(x)
    model = keras.Model(inputs, keras.layers.Dense(3, name="down")(x))
    model.compile("sgd", "mse", metrics=["mae"], **kwargs)
    return model


def _run_model(model):
    x, y = _tokens(), np.ones((4, SEQUENCE, 3), "float32")
    results = {
        "call": model(x),
        "predict": model.predict(x, batch_size=2, verbose=0),
        "predict_on_batch": model.predict_on_batch(x),
        "evaluate": model.evaluate(x, y, batch_size=2, verbose=0),
        "test_on_batch": model.test_on_batch(x, y),
        "count": model.get_layer("count").count,
    }
    return {key: np.array(value) for key, value in results.items()}


def _generate(model, x, limit, choose=lambda token: token):
    """Stands in for a KerasHub `generate_step` with a greedy sampler."""

    def generate_step(prompt):
        def body(prompt, index):
            logits = ops.sum(model(prompt), axis=1)
            token = choose(ops.cast(ops.argmax(logits, axis=-1), "int32"))
            token = (token + 3 * index) % VOCABULARY
            return ops.slice_update(
                prompt, (0, index), token[:, None]
            ), index + 1

        return ops.while_loop(
            lambda prompt, index: (
                ops.sum(prompt * (ops.arange(SEQUENCE) < index)) < limit
            ),
            body,
            (prompt, 1),
            maximum_iterations=SEQUENCE - 1,
        )

    model.sampler = types.SimpleNamespace(variables=[])
    generate = hook.make_generate_function(model, generate_step)
    prompt, index = generate(ops.convert_to_tensor(x, "int32"))
    return np.append(np.array(prompt), index)


def _no_whole_read(self):
    raise AssertionError(f"{self.path} was gathered")


def _forbid_whole_kernel_reads():
    # `_Scale` and `_Count` need their whole variables.
    whole = Variable.value.fget

    def value(self):
        sharded = self._shard is not None and not in_symbolic_scope()
        if sharded and self.path.endswith("kernel"):
            _no_whole_read(self)
        return whole(self)

    return mock.patch.object(Variable, "value", property(value))


def _ops_worker(mesh, out_dir):
    results = {}
    for name, op, shape, axes in OPS + GATHERED:
        for axis in axes:
            layout = [None] * len(shape)
            layout[axis] = "model"
            weight = keras.Variable(
                _weight(shape),
                layout=keras.distribution.TensorLayout(layout, mesh),
            )
            reads = mock.patch.object(
                Variable, "value", property(_no_whole_read)
            )
            if (name, op, shape, axes) in GATHERED:
                reads = contextlib.nullcontext()
            with reads:
                outputs = _run_op(op, weight)
            for key, value in outputs.items():
                results[f"{name}/{axis}/{key}"] = value

    def weight_of(value, dtype):
        layout = keras.distribution.TensorLayout(["model", None], mesh)
        return keras.Variable(value, dtype=dtype, layout=layout)

    results.update(_run_dtypes(weight_of))
    mx.synchronize()
    before = mx.get_active_memory()
    variable = keras.Variable(
        initializer="ones",
        shape=(6, 1 << 18),
        layout=keras.distribution.TensorLayout(["model", None], mesh),
    )
    # The GPU frees the buffers of finished work a little later.
    mx.synchronize()
    whole_bytes = 4 * 6 * (1 << 18)
    used = mx.get_active_memory() - before
    results["frees_whole_value"] = used < 0.75 * whole_bytes
    del variable
    return results


def _state_worker(mesh, out_dir):
    return {**_run_custom_steps(), **_run_state()}


def _model_worker(mesh, out_dir):
    rank = distribution_lib.process_id()
    results = {}
    model = _model()
    with _forbid_whole_kernel_reads():
        results.update(_run_model(model))
        results["generate"] = _generate(model, _tokens(), 1000)
        results["generate_stops"] = _generate(model, _tokens(), _STOP)
    results["weights"] = np.concatenate(
        [np.ravel(w) for w in model.get_weights()]
    )
    # Only process 0 decides on a token.
    results["generate_agrees"] = _generate(
        model, _tokens(), _STOP, lambda token: token + rank
    )
    for key, value in _run_model(_model(run_eagerly=True)).items():
        results[f"eager/{key}"] = value
    model.run_eagerly = True
    results["eager/generate"] = _generate(model, _tokens(), 1000)
    results["eager/generate_agrees"] = _generate(
        model, _tokens(), _STOP, lambda token: token + rank
    )

    # Each process saves to its own file.
    path = os.path.join(out_dir, f"{rank}.weights.h5")
    model.save_weights(path)
    loaded = _model()
    loaded.set_weights([0 * w for w in loaded.get_weights()])
    loaded.load_weights(path)
    results["loaded_change"] = np.array(
        loaded.get_layer("count").count - model.get_layer("count").count
    )
    results["loaded"] = loaded.predict(_tokens(), verbose=0)
    for train in (loaded.fit, loaded.train_on_batch):
        try:
            train(_tokens(), np.ones((4, SEQUENCE, 3)))
            raise AssertionError("Training must raise.")
        except NotImplementedError as e:
            if "cannot train" not in str(e):
                raise
    return results


def _worker(out_dir, kind, num_processes):
    if "KERAS_MLX_TEST_CPU_WORKERS" in os.environ:
        # Several processes on a hosted runner's GPU hit Metal timeouts.
        mx.set_default_device(mx.cpu)
    keras.distribution.initialize()
    mesh = _distribute(int(num_processes))
    results = globals()[f"_{kind}_worker"](mesh, out_dir)
    path = os.path.join(out_dir, f"{distribution_lib.process_id()}.npz")
    np.savez(path, **{key: np.array(value) for key, value in results.items()})


class TensorParallelTest(testing.TestCase):
    def tearDown(self):
        keras.distribution.set_distribution(None)
        super().tearDown()

    def _check_workers(self, kind, num_processes, expected):
        results = run_workers(
            __file__, kind, str(num_processes), num_processes=num_processes
        )
        for result in results:
            self.assertEqual(result.keys(), expected.keys())
            for key, value in expected.items():
                self.assertAllClose(
                    result[key], value, atol=1e-4, rtol=1e-4, msg=key
                )

    @parameterized.parameters(2, 3)
    def test_ops(self, num_processes):
        expected = {"frees_whole_value": True}
        for name, op, shape, axes in OPS + GATHERED:
            for key, value in _run_op(op, mx.array(_weight(shape))).items():
                for axis in axes:
                    expected[f"{name}/{axis}/{key}"] = value
        expected.update(
            _run_dtypes(lambda value, dtype: ops.cast(value, dtype))
        )
        self._check_workers("ops", num_processes, expected)

    @parameterized.parameters(2, 3)
    def test_state(self, num_processes):
        expected = {**_run_custom_steps(), **_run_state()}
        self._check_workers("state", num_processes, expected)

    @parameterized.parameters(2, 3)
    def test_model(self, num_processes):
        model = _model()
        outputs = _run_model(model)
        expected = {**outputs, **{f"eager/{k}": v for k, v in outputs.items()}}
        expected["generate"] = _generate(model, _tokens(), 1000)
        expected["generate_stops"] = _generate(model, _tokens(), _STOP)
        weights = model.get_weights()
        expected["weights"] = np.concatenate([np.ravel(w) for w in weights])
        expected["generate_agrees"] = expected["generate_stops"]
        expected["eager/generate"] = expected["generate"]
        expected["eager/generate_agrees"] = expected["generate_stops"]
        expected["loaded_change"] = np.zeros(6)
        expected["loaded"] = outputs["predict"]
        # The loop ran and stopped early.
        self.assertBetween(expected["generate_stops"][-1], 2, SEQUENCE - 1)
        self._check_workers("model", num_processes, expected)

    @parameterized.named_parameters(
        ("batch_axis", (2, 1), ("batch", None), (4, 2), "not the batch axis"),
        ("two_dimensional", (2, 2), (None, "model"), (4, 4), "every process"),
        ("uneven", (1, 2), (None, "model"), (4, 3), "split evenly"),
        ("order", (1, 2), (None, "model"), (4, 4), "in order", [1, 0]),
    )
    def test_unsupported_layout(
        self, mesh_shape, axes, shape, message, order=None
    ):
        num_processes = int(np.prod(mesh_shape))
        mesh = keras.distribution.DeviceMesh(
            mesh_shape,
            ["batch", "model"],
            [f"cpu:{i}" for i in order or range(num_processes)],
        )
        layout = keras.distribution.TensorLayout(axes, mesh)
        with (
            mock.patch.object(
                distribution_lib, "num_processes", lambda: num_processes
            ),
            self.assertRaisesRegex((NotImplementedError, ValueError), message),
        ):
            keras.Variable(np.ones(shape), layout=layout)


if __name__ == "__main__":
    _worker(*sys.argv[1:])
