"""Tests that keras_mlx can be imported before keras."""

import os
import subprocess
import sys

from absl.testing import parameterized

from keras.src import testing


class ImportOrderTest(testing.TestCase):
    @parameterized.parameters(
        "import keras_mlx, keras", "import keras, keras_mlx"
    )
    def test_import(self, imports):
        code = f"{imports}; print(keras.backend.backend())"
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "KERAS_BACKEND": "mlx"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "mlx")

    def test_import_does_not_load_keras(self):
        code = "import sys, keras_mlx; print('keras' in sys.modules)"
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "KERAS_BACKEND": "mlx"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")
