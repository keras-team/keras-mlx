"""The STFT windows and layers on an install without scipy."""

import os
import subprocess
import sys

import numpy as np
import pytest
from absl.testing import parameterized

from keras import ops
from keras.src import testing
from keras_mlx.src.ops.math import _padded_window

WITHOUT_SCIPY = """
import sys
sys.modules["scipy"] = None
import numpy as np
from keras import layers, ops
x = np.random.normal(size=(1, 16)).astype("float32")
y = ops.istft(ops.stft(x, 8, 4, 8), 8, 4, 8)
np.testing.assert_allclose(ops.convert_to_numpy(y), x, atol=1e-5)
mel = layers.MelSpectrogram(fft_length=8, sequence_length=8)(x)
assert np.isfinite(ops.convert_to_numpy(mel)).all()
"""


class STFTWindowTest(testing.TestCase):
    @parameterized.product(
        window=("hann", "hamming"), length=(1, 2, 5, 400, 4096)
    )
    def test_matches_scipy(self, window, length):
        signal = pytest.importorskip("scipy.signal")
        actual = _padded_window(window, length, 0, 0, "float32")
        expected = signal.get_window(window, length).astype("float32")
        self.assertAllClose(actual, expected, rtol=0, atol=1e-7)

    def test_istft_unknown_window(self):
        x = np.ones((1, 4, 5), "float32")
        with self.assertRaisesRegex(ValueError, "must be one of"):
            ops.istft((x, x), 8, 4, 8, window="blackman")

    def test_zero_length(self):
        with self.assertRaisesRegex(ValueError, "must be at least 1"):
            ops.stft(np.ones((1, 16), "float32"), 0, 4, 8)

    def test_without_scipy(self):
        result = subprocess.run(
            [sys.executable, "-c", WITHOUT_SCIPY],
            env={**os.environ, "KERAS_BACKEND": "mlx"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
