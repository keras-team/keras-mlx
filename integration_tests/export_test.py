"""Tests for exporting models to `.mlxfn` files."""

import json
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np

import keras
from keras.src import testing
from keras_mlx.export import export_model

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
                export_model(model, path, batch_sizes=[1, 3], verbose=False)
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
        export_model(model, path, verbose=False)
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
        export_model(model, path, verbose=False)
        fn, metadata = mx.import_function(path, return_metadata=True)
        metadata = json.loads(metadata)
        self.assertEqual([i["name"] for i in metadata["inputs"]], ["a", "b"])
        self.assertEqual([o["name"] for o in metadata["outputs"]], ["x", "y"])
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
            export_model(model, self._path())
        path = self._path()
        export_model(
            model,
            path,
            input_signature=[
                keras.InputSpec(shape=(None, 7, 4), dtype="float32")
            ],
            verbose=False,
        )
        x = np.ones((1, 7, 4), "float32")
        (outputs,) = mx.import_function(path)(mx.array(x))
        self.assertAllClose(outputs, model(x), atol=1e-5)

    def test_weights_are_saved_once(self):
        model = keras.Sequential([keras.Input((256,)), keras.layers.Dense(256)])
        one, two = self._path("one.mlxfn"), self._path("two.mlxfn")
        export_model(model, one, verbose=False)
        export_model(model, two, batch_sizes=[1, 2], verbose=False)
        self.assertLess(
            os.path.getsize(two) - os.path.getsize(one),
            model.count_params(),
        )

    def test_failed_export_keeps_the_old_file(self):
        path = self._path()
        export_model(_mlp(), path, verbose=False)
        size = os.path.getsize(path)

        class Unserializable(keras.layers.Layer):
            def call(self, x):
                return keras.ops.lu_factor(x)[0]

        model = keras.Sequential([keras.Input((3, 3)), Unserializable()])
        with self.assertRaisesRegex(NotImplementedError, "cannot export"):
            export_model(model, path)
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
            export_model(model, self._path())

    def test_wrong_arguments(self):
        model = _mlp()
        with self.assertRaisesRegex(ValueError, "must end with '.mlxfn'"):
            export_model(model, self._path("model"))
        with self.assertRaisesRegex(ValueError, "no duplicates"):
            export_model(model, self._path(), batch_sizes=[2, 2])

    def test_model_still_trains(self):
        model = _lstm()
        export_model(model, self._path(), verbose=False)
        model.compile(optimizer="sgd", loss="mse")
        (x,) = self._random_inputs(model, 4)
        before = [np.array(w) for w in model.get_weights()]
        model.fit(x, np.ones((4, 6), "float32"), verbose=0)
        after = model.get_weights()
        self.assertTrue(
            all(not np.array_equal(a, b) for a, b in zip(before, after))
        )
