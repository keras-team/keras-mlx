"""Tests for steps that read optimizer state outside the optimizer."""

import numpy as np
from absl.testing import parameterized

import keras
from keras import ops
from keras.src import testing


def _make_model(jit_compile, steps_per_execution=1):
    dense = keras.layers.Dense(1, use_bias=False, kernel_initializer="ones")
    model = keras.Sequential([keras.Input((1,)), dense])

    def loss(y_true, y_pred):
        iterations = ops.cast(model.optimizer.iterations, "float32")
        return ops.mean((y_true - y_pred) ** 2) * (iterations + 1)

    model.compile(
        optimizer=keras.optimizers.SGD(0.1),
        loss=loss,
        jit_compile=jit_compile,
        steps_per_execution=steps_per_execution,
    )
    return model


class OptimizerStateReadTest(testing.TestCase):
    @parameterized.named_parameters(
        ("fit", "fit", False, 1),
        ("fit_compiled", "fit", True, 1),
        ("fit_steps_per_execution", "fit", True, 2),
        ("train_on_batch", "train_on_batch", False, 1),
        ("train_on_batch_compiled", "train_on_batch", True, 1),
    )
    def test_loss_reading_iterations_in_training(
        self, method, jit_compile, steps_per_execution
    ):
        model = _make_model(jit_compile, steps_per_execution)
        x = np.ones((2, 1), dtype="float32")
        y = np.zeros((2, 1), dtype="float32")
        if method == "fit":
            model.fit(x, y, batch_size=1, shuffle=False, verbose=0)
        else:
            model.train_on_batch(x[:1], y[:1])
            model.train_on_batch(x[:1], y[:1])
        # w -= 0.1 * 2w * (iterations + 1) from w = 1 gives 0.8, then 0.48.
        self.assertAllClose(model.get_weights()[0], [[0.48]])

    @parameterized.named_parameters(("eager", False), ("compiled", True))
    def test_loss_reading_iterations_in_evaluate(self, jit_compile):
        model = _make_model(jit_compile)
        x = np.ones((1, 1), dtype="float32")
        y = np.zeros((1, 1), dtype="float32")
        # The first call traces the step with iterations at 0.
        self.assertAllClose(model.evaluate(x, y, verbose=0), 1.0)
        model.optimizer.iterations.assign(2)
        self.assertAllClose(model.evaluate(x, y, verbose=0), 3.0)

    @parameterized.named_parameters(("eager", False), ("compiled", True))
    def test_loss_reading_iterations_in_validation(self, jit_compile):
        model = _make_model(jit_compile)
        x = np.ones((2, 1), dtype="float32")
        y = np.zeros((2, 1), dtype="float32")
        history = model.fit(
            x, y, batch_size=1, shuffle=False, validation_data=(x, y), verbose=0
        )
        # The weight is 0.48 after the two steps, and iterations is 2.
        self.assertAllClose(history.history["val_loss"], [0.48**2 * 3])
