"""Tests for exporting models to `.mlxfn` files."""

import json
import os
import pathlib
import subprocess
import sys

import mlx.core as mx
import numpy as np

import keras
from keras.src import testing
from keras_mlx.src.mlx_export import export_mlx

# Runs a file in a process that never imports keras.
_RUN_WITHOUT_KERAS = """
import sys
import mlx.core as mx

fn = mx.import_function(sys.argv[1])
arrays = mx.load(sys.argv[2])
outputs = fn(*[arrays[str(i)] for i in range(len(arrays))])
mx.savez(sys.argv[3], *outputs)
assert "keras" not in sys.modules
"""


def _mlp():
    return keras.Sequential(
        [
            keras.Input((16,)),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(3, activation="softmax"),
        ]
    )


def _cnn():
    return keras.Sequential(
        [
            keras.Input((16, 16, 3)),
            keras.layers.Conv2D(4, 3, padding="same"),
            keras.layers.BatchNormalization(),
            keras.layers.ReLU(),
            keras.layers.MaxPooling2D(),
            keras.layers.Flatten(),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(5),
        ]
    )


def _transformer():
    inputs = keras.Input((8, 16))
    x = keras.layers.MultiHeadAttention(2, 8)(
        inputs, inputs, use_causal_mask=True
    )
    x = keras.layers.LayerNormalization()(inputs + x)
    y = keras.layers.Dense(32, activation="gelu")(x)
    y = keras.layers.Dense(16)(y)
    outputs = keras.layers.LayerNormalization()(x + y)
    return keras.Model(inputs, outputs)


def _lstm():
    # The orthogonal initializer gives a transposed weight.
    inputs = keras.Input((6, 4))
    x = keras.layers.LSTM(4, return_sequences=True)(inputs)
    return keras.Model(
        inputs, keras.layers.Bidirectional(keras.layers.GRU(3))(x)
    )


def _custom_gradient():
    @keras.ops.custom_gradient
    def double(x):
        return x * 2, lambda *args, upstream=None: args[0] * 2

    class Double(keras.layers.Layer):
        def call(self, x):
            return double(x)

    return keras.Sequential([keras.Input((4,)), Double()])


class ExportTest(testing.TestCase):
    def _path(self, name="model.mlxfn"):
        return os.path.join(self.get_temp_dir(), name)

    def _random_inputs(self, model, batch_size):
        rng = np.random.RandomState(0)
        return [
            rng.uniform(size=(batch_size, *x.shape[1:])).astype("float32")
            for x in model.inputs
        ]

    def test_models_match(self):
        for make_model in (
            _mlp,
            _cnn,
            _transformer,
            _lstm,
            _custom_gradient,
        ):
            with self.subTest(make_model.__name__):
                model = make_model()
                path = self._path()
                export_mlx(model, path, batch_sizes=[1, 3], verbose=False)
                fn = mx.import_function(path)
                for batch_size in (1, 3):
                    (x,) = self._random_inputs(model, batch_size)
                    (outputs,) = fn(mx.array(x))
                    self.assertAllClose(
                        outputs, model(x, training=False), atol=1e-5
                    )

    def test_runs_without_keras(self):
        model = _mlp()
        path, inputs, outputs = (
            self._path(name) for name in ("m.mlxfn", "in.npz", "out.npz")
        )
        export_mlx(model, pathlib.Path(path), verbose=False)
        (x,) = self._random_inputs(model, 1)
        np.savez(inputs, **{"0": x})
        result = subprocess.run(
            [sys.executable, "-c", _RUN_WITHOUT_KERAS, path, inputs, outputs],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertAllClose(np.load(outputs)["arr_0"], model(x), atol=1e-5)

    def test_several_inputs_and_outputs(self):
        a = keras.Input((4,), name="a")
        b = keras.Input((2,), name="b", dtype="int32")
        h = keras.layers.Dense(3)(a)
        c = keras.layers.Flatten()(keras.layers.Embedding(5, 3)(b))
        model = keras.Model(
            {"b": b, "a": a}, {"y": h, "x": keras.layers.Concatenate()([h, c])}
        )
        path = self._path()
        export_mlx(model, path, verbose=False)
        fn, metadata = mx.import_function(path, return_metadata=True)
        (signature,) = json.loads(metadata)["signatures"]
        self.assertEqual([i["name"] for i in signature["inputs"]], ["a", "b"])
        self.assertEqual([o["name"] for o in signature["outputs"]], ["x", "y"])
        inputs = {
            "a": np.ones((1, 4), "float32"),
            "b": np.array([[1, 3]], "int32"),
        }
        expected = model(inputs)
        x, y = fn(mx.array(inputs["a"]), mx.array(inputs["b"]))
        self.assertAllClose(x, expected["x"], atol=1e-5)
        self.assertAllClose(y, expected["y"], atol=1e-5)

    def test_input_signature(self):
        inputs = keras.Input((None, 4))
        model = keras.Model(inputs, keras.layers.Dense(2)(inputs))
        with self.assertRaisesRegex(ValueError, "Only the batch dimension"):
            export_mlx(model, self._path())
        path = self._path()
        export_mlx(
            model,
            path,
            input_signature=keras.InputSpec(
                shape=(None, 7, 4), dtype="float32"
            ),
            verbose=False,
        )
        x = np.ones((1, 7, 4), "float32")
        (outputs,) = mx.import_function(path)(mx.array(x))
        self.assertAllClose(outputs, model(x), atol=1e-5)

    def test_weights_are_saved_once(self):
        model = keras.Sequential([keras.Input((256,)), keras.layers.Dense(256)])
        one, two = self._path("one.mlxfn"), self._path("two.mlxfn")
        export_mlx(model, one, verbose=False)
        export_mlx(model, two, batch_sizes=[1, 2], verbose=False)
        self.assertLess(
            os.path.getsize(two) - os.path.getsize(one),
            model.count_params(),
        )

    def test_failed_export_keeps_the_old_file(self):
        path = self._path()
        export_mlx(_mlp(), path, verbose=False)
        size = os.path.getsize(path)

        class Unserializable(keras.layers.Layer):
            def call(self, x):
                return keras.ops.lu_factor(x)[0]

        model = keras.Sequential([keras.Input((3, 3)), Unserializable()])
        with self.assertRaisesRegex(NotImplementedError, "cannot export"):
            export_mlx(model, path)
        self.assertEqual(os.path.getsize(path), size)
        self.assertEqual(os.listdir(os.path.dirname(path)), ["model.mlxfn"])

    def test_model_that_assigns_a_variable(self):
        model = keras.Sequential(
            [
                keras.Input((4, 2), batch_size=1),
                keras.layers.LSTM(3, stateful=True),
            ]
        )
        with self.assertRaisesRegex(ValueError, "assigns variables"):
            export_mlx(model, self._path())

    def test_metadata_for_each_batch_size(self):
        inputs = keras.Input((4,), dtype="int64", name="ids")
        model = keras.Model(inputs, keras.layers.Embedding(5, 3)(inputs))
        path = self._path()
        export_mlx(model, path, batch_sizes=[1, 3], verbose=False)
        fn, metadata = mx.import_function(path, return_metadata=True)
        for n, signature in zip([1, 3], json.loads(metadata)["signatures"]):
            (x,), (y,) = signature["inputs"], signature["outputs"]
            self.assertEqual(x["shape"], [n, 4])
            self.assertEqual(y["shape"], [n, 4, 3])
            self.assertTrue(y["name"])
            fn(mx.zeros(x["shape"], dtype=getattr(mx, x["dtype"])))

    def test_fixed_batch_size(self):
        inputs = keras.Input((4,), batch_size=5)
        outputs = keras.ops.reshape(keras.layers.Dense(3)(inputs), (5, 3, 1))
        model = keras.Model(inputs, outputs)
        path = self._path()
        x = np.ones((5, 4), "float32")
        for input_signature in (None, model.inputs):
            export_mlx(
                model, path, verbose=False, input_signature=input_signature
            )
            (outputs,) = mx.import_function(path)(mx.array(x))
            self.assertAllClose(outputs, model(x), atol=1e-5)

    def test_batch_size_of_the_input_signature(self):
        model = _mlp()
        path = self._path()
        x = np.ones((5, 16), "float32")
        export_mlx(
            model,
            path,
            verbose=False,
            input_signature=keras.KerasTensor((5, 16)),
        )
        (outputs,) = mx.import_function(path)(mx.array(x))
        self.assertAllClose(outputs, model(x), atol=1e-5)
        # The batch size of an array is ignored.
        export_mlx(
            model,
            path,
            verbose=False,
            input_signature=mx.array(x),
            batch_sizes=[1, 3],
        )
        (outputs,) = mx.import_function(path)(mx.array(x[:3]))
        self.assertAllClose(outputs, model(x[:3]), atol=1e-5)

    def test_inputs_with_different_batch_sizes(self):
        a = keras.Input((3,), batch_size=1)
        b = keras.Input((3,), batch_size=4)
        model = keras.Model([a, b], keras.ops.add(a, b))
        path = self._path()
        x, y = np.ones((1, 3), "float32"), np.ones((4, 3), "float32")
        export_mlx(model, path, verbose=False)
        (outputs,) = mx.import_function(path)(mx.array(x), mx.array(y))
        self.assertAllClose(outputs, model([x, y]))
        for inputs in (a, [a, b]):
            model = keras.Model(inputs, keras.ops.add(a, 1.0))
            with self.assertRaisesRegex(ValueError, "input with a `None`"):
                export_mlx(model, path, batch_sizes=4)

        b = keras.Input((3,))
        model = keras.Model([a, b], keras.ops.add(a, b))
        export_mlx(model, path, batch_sizes=[2, 4], verbose=False)
        (outputs,) = mx.import_function(path)(mx.array(x), mx.array(y))
        self.assertAllClose(outputs, model([x, y]))

    def test_exports_inference_mode(self):
        class Scale(keras.layers.Layer):
            def call(self, x, training=True):
                return x * 100 if training else x

        model = keras.Sequential(
            [
                keras.Input((8, 8, 3)),
                keras.layers.RandomFlip(),
                Scale(),
            ]
        )
        path = self._path()
        export_mlx(model, path, verbose=False)
        (x,) = self._random_inputs(model, 1)
        (outputs,) = mx.import_function(path)(mx.array(x))
        self.assertAllClose(outputs, x)

    def test_det_and_inv(self):
        for op in (keras.ops.det, keras.ops.inv):
            with self.subTest(op.__name__):
                inputs = keras.Input((4, 4))
                model = keras.Model(inputs, op(inputs))
                path = self._path()
                export_mlx(model, path, verbose=False)
                (x,) = self._random_inputs(model, 1)
                (outputs,) = mx.import_function(path)(mx.array(x))
                self.assertAllClose(outputs, model(x), atol=1e-3)

    def test_constants_that_are_not_contiguous(self):
        class Constant(keras.layers.Layer):
            def __init__(self, get_value):
                super().__init__()
                self.get_value = get_value

            def call(self, x):
                return x * keras.ops.cast(self.get_value(), x.dtype)

        class Held(Constant):
            def __init__(self, get_value):
                super().__init__(get_value)
                self.value = get_value()
                self.get_value = lambda: self.value

        kernel = mx.array(np.arange(9.0).reshape(3, 3))
        for value in (
            kernel.T,
            kernel.astype(mx.bfloat16).T,
            mx.broadcast_to(mx.array(2.0), (3, 3)),
        ):
            mx.eval(value)
            path = self._path()
            # The export doesn't see an array that only a closure holds.
            model = keras.Sequential(
                [keras.Input((3, 3)), Constant(lambda: value)]
            )
            with self.assertRaisesRegex(ValueError, "mx.contiguous"):
                export_mlx(model, path, verbose=False)
            self.assertEqual(os.listdir(os.path.dirname(path)), [])
            model = keras.Sequential([keras.Input((3, 3)), Held(lambda: value)])
            export_mlx(model, path, verbose=False)
            (x,) = self._random_inputs(model, 1)
            (outputs,) = mx.import_function(path)(mx.array(x))
            self.assertAllClose(outputs, model(x))

    def test_normalization(self):
        model = keras.Sequential(
            [
                keras.Input((4, 4, 3)),
                keras.layers.Normalization(mean=127.5, variance=127.5**2),
            ]
        )
        path = self._path()
        export_mlx(model, path, verbose=False)
        (x,) = self._random_inputs(model, 1)
        (outputs,) = mx.import_function(path)(mx.array(x))
        self.assertAllClose(outputs, model(x))

    def test_wrong_outputs_are_not_saved(self):
        class Counter(keras.layers.Layer):
            def __init__(self, scale):
                super().__init__()
                self.scale = scale
                self.calls = 0

            def call(self, x):
                self.calls += 1
                return x * self.calls * self.scale

        for scale in (1.0, 1e-6):
            model = keras.Sequential([keras.Input((8,)), Counter(scale)])
            path = self._path()
            with self.assertRaisesRegex(RuntimeError, "does not give"):
                export_mlx(model, path, verbose=False)
            self.assertEqual(os.listdir(os.path.dirname(path)), [])

    def test_gradient_in_the_forward_pass(self):
        class Gradient(keras.layers.Layer):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def call(self, x):
                return self.fn(x)

        def gradient(fn):
            return mx.grad(lambda x: fn(x).sum())

        @keras.ops.custom_gradient
        def relu(x):
            return keras.ops.relu(x), lambda *args, upstream=None: args[0]

        def loop(x):
            # Stops at 0.5, before sqrt gets a negative input.
            return keras.ops.while_loop(
                lambda x: keras.ops.all(x > 0.5),
                lambda x: (keras.ops.sqrt(x - 0.4),),
                (x,),
                maximum_iterations=3,
            )[0]

        def in_one_branch(x):
            return keras.ops.cond(
                keras.ops.sum(x) < 0, lambda: gradient(relu)(x), lambda: x
            )

        def with_fallback(x):
            try:
                return gradient(relu)(x)
            except NotImplementedError:
                return x

        def reads_an_output(x):
            @keras.ops.custom_gradient
            def scaled_relu(x):
                outputs = keras.ops.relu(x), mx.array(1.0)
                return outputs, lambda *args, upstream=None: args[0][0]

            def scaled(x):
                y, scale = scaled_relu(x)
                return y * scale.item()

            return gradient(scaled)(x)

        # The random input is positive, where both gradients of relu are 1.
        path = self._path()
        for name, fn, shape in (
            ("custom_gradient", gradient(relu), (1,)),
            ("while_loop", gradient(loop), (1,)),
            ("in_one_branch", in_one_branch, (1,)),
            ("with_fallback", with_fallback, (1,)),
            ("det", gradient(keras.ops.det), (4, 4)),
            ("inv", gradient(keras.ops.inv), (4, 4)),
            ("slogdet", gradient(lambda x: keras.ops.slogdet(x)[1]), (4, 4)),
        ):
            with self.subTest(name):
                model = keras.Sequential([keras.Input(shape), Gradient(fn)])
                with self.assertRaisesRegex(
                    NotImplementedError, "gradient of a"
                ):
                    export_mlx(model, path, verbose=False)
                self.assertEqual(os.listdir(os.path.dirname(path)), [])

        model = keras.Sequential([keras.Input((1,)), Gradient(reads_an_output)])
        with self.assertRaises(ValueError):
            export_mlx(model, path, verbose=False)
        self.assertEqual(os.listdir(os.path.dirname(path)), [])

        # MLX uses the plain gradient of a custom function in jvp and vmap.
        for name, fn in (
            ("jvp", lambda x: mx.jvp(relu, [x], [mx.ones_like(x)])[1][0]),
            ("vmap", gradient(mx.vmap(relu))),
            ("tanh", gradient(keras.ops.tanh)),
            ("unstack", gradient(lambda x: keras.ops.unstack(x**2)[0])),
        ):
            with self.subTest(name):
                model = keras.Sequential([keras.Input((3,)), Gradient(fn)])
                export_mlx(model, path, verbose=False)
                x = np.array([[2.0, -1.0, 0.5]], "float32")
                (outputs,) = mx.import_function(path)(mx.array(x))
                self.assertAllClose(outputs, model(x))

    def test_custom_functions_copy_their_arrays(self):
        def double(x):
            x *= 2.0
            return x

        @keras.ops.custom_gradient
        def reverse_gradient(x):
            return x, lambda *args, upstream=None: -args[0]

        @keras.ops.custom_gradient
        def double_in_place(x):
            return double(x), lambda *args, upstream=None: args[0]

        path = self._path()
        x = keras.Input((2, 1))
        masked = keras.layers.Masking()(x)
        for name, outputs in (
            (
                "while_loop",
                keras.ops.while_loop(
                    lambda x: keras.ops.max(x) < 1.0,
                    double,
                    keras.ops.abs(x),
                    maximum_iterations=3,
                ),
            ),
            (
                "mask",
                keras.layers.GlobalAveragePooling1D()(
                    keras.layers.Lambda(reverse_gradient)(masked)
                ),
            ),
            (
                "argument",
                keras.layers.Lambda(lambda x: double_in_place(x) + x)(x),
            ),
        ):
            with self.subTest(name):
                model = keras.Model(x, outputs)
                export_mlx(model, path, verbose=False)
                sample = np.array([[[0.75], [0.0]]], "float32")
                (exported,) = mx.import_function(path)(mx.array(sample))
                self.assertAllClose(exported, model(sample))

    def test_scalar_inputs(self):
        x = keras.Input((3,))
        scale = keras.Input(batch_shape=())
        path = self._path()
        model = keras.Model(scale, scale + 1)
        for input_signature in (None, scale, mx.array(2.0)):
            export_mlx(
                model, path, verbose=False, input_signature=input_signature
            )
            (outputs,) = mx.import_function(path)(mx.array(2.0))
            self.assertAllClose(outputs, 3.0)
        model = keras.Model([x, scale], x * scale)
        export_mlx(model, path, batch_sizes=[1, 2], verbose=False)
        (outputs,) = mx.import_function(path)(mx.ones((2, 3)), mx.array(2.0))
        self.assertAllClose(outputs, np.full((2, 3), 2.0))
        x = keras.Input((3,), batch_size=2)
        model = keras.Model([x, scale], x * scale)
        with self.assertRaisesRegex(ValueError, "needs an input with a `None`"):
            export_mlx(model, path, batch_sizes=4)

    def test_model_that_fails_on_random_inputs(self):
        inputs = keras.Input((3, 3))
        model = keras.Model(inputs, keras.ops.cholesky(inputs))
        path = self._path()
        with self.assertWarnsRegex(UserWarning, "not checked"):
            export_mlx(model, path, batch_sizes=[1, 2], verbose=False)
        x = np.stack([np.eye(3, dtype="float32") * 4] * 2)
        (outputs,) = mx.import_function(path)(mx.array(x))
        self.assertAllClose(outputs, model(x))

    def test_other_files_are_kept(self):
        path = self._path("net.mlxfn")
        other = path.replace("net.", "net.partial.")
        export_mlx(_mlp(), other, verbose=False)
        export_mlx(_mlp(), path, verbose=False)
        self.assertEqual(
            sorted(os.listdir(os.path.dirname(path))),
            ["net.mlxfn", "net.partial.mlxfn"],
        )

    def test_train_after_export_with_a_kept_array(self):
        class Keep(keras.layers.Layer):
            def __init__(self):
                super().__init__()
                self.first = mx.zeros(4)

            def call(self, x, training=False):
                self.last = x * 2
                if not training:
                    self.first[:] = x[0]
                return x

        model = keras.Sequential(
            [keras.Input((4,)), Keep(), keras.layers.Dense(1)]
        )
        model.compile(optimizer="sgd", loss="mse")
        model.train_on_batch(np.ones((2, 4)), np.ones((2, 1)))
        export_mlx(model, self._path(), verbose=False)
        # A new batch size traces the step again.
        model.train_on_batch(np.ones((3, 4)), np.ones((3, 1)))

    def test_wrong_arguments(self):
        model = _mlp()
        with self.assertRaisesRegex(ValueError, "must end with '.mlxfn'"):
            export_mlx(model, self._path("model"))
        with self.assertRaisesRegex(ValueError, "no duplicates"):
            export_mlx(model, self._path(), batch_sizes=[2, 2])
        with self.assertRaises(TypeError):
            export_mlx(model, self._path(), batch_sizes=[2.8])
        with self.assertRaisesRegex(ValueError, "must be built"):
            export_mlx(
                keras.Sequential([keras.layers.Normalization()]),
                self._path(),
                input_signature=keras.InputSpec(shape=(1, 1)),
            )

    def test_model_still_trains(self):
        model = _lstm()
        export_mlx(model, self._path(), verbose=False)
        model.compile(optimizer="sgd", loss="mse")
        (x,) = self._random_inputs(model, 4)
        before = [np.array(w) for w in model.get_weights()]
        model.fit(x, np.ones((4, 6), "float32"), verbose=0)
        after = model.get_weights()
        self.assertTrue(
            all(not np.array_equal(a, b) for a, b in zip(before, after))
        )
