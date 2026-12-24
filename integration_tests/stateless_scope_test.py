"""Tests the training loops inside a caller's `StatelessScope`."""

import numpy as np
from absl.testing import parameterized

import keras
from keras.src import testing

X = np.random.RandomState(0).normal(size=(8, 4)).astype("float32")
Y = X[:, :1]


class StatelessScopeTest(testing.TestCase):
    def _model(self):
        model = keras.Sequential(
            [
                keras.Input((4,)),
                keras.layers.BatchNormalization(),
                keras.layers.Dense(1),
            ]
        )
        model.compile("sgd", "mse", metrics=["mae"])
        return model

    @parameterized.named_parameters(
        ("fit", lambda model: model.fit(X, Y, verbose=0)),
        ("evaluate", lambda model: model.evaluate(X, Y, verbose=0)),
        ("predict", lambda model: model.predict(X, verbose=0)),
    )
    def test_variables_keep_their_values(self, run):
        model = self._model()
        weights = model.get_weights()
        with keras.StatelessScope():
            run(model)
        for value, expected in zip(model.get_weights(), weights):
            self.assertAllClose(value, expected)
        for variable in model.metrics_variables + model.optimizer.variables:
            self.assertIsNotNone(variable._value)
        # The model still trains outside the scope.
        model.fit(X, Y, verbose=0)
        self.assertNotAllClose(model.layers[1].kernel, weights[4])

    def test_scope_collects_the_updates(self):
        model, reference = self._model(), self._model()
        reference.set_weights(model.get_weights())
        reference.fit(X, Y, shuffle=False, verbose=0)
        with keras.StatelessScope() as scope:
            model.fit(X, Y, shuffle=False, verbose=0)
        for variable, expected in zip(model.variables, reference.variables):
            self.assertAllClose(scope.get_current_value(variable), expected)
