"""Tests that Grain workers leave the default device of the process alone."""

import threading

import mlx.core as mx
import numpy as np
import pytest
from absl.testing import parameterized

import keras
from keras.src import testing
from keras.src.utils.module_utils import grain


@pytest.mark.skipif(not mx.is_available(mx.gpu), reason="Needs a GPU.")
class DeviceScopeTest(testing.TestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.gpu)

    @parameterized.named_parameters(
        ("rescaling", lambda: keras.layers.Rescaling(2.0)),
        # Solves a linear system, which mlx only does on the CPU.
        ("perspective", lambda: keras.layers.RandomPerspective(1.0)),
    )
    @pytest.mark.skipif(not grain.available, reason="Needs grain.")
    def test_grain_threads_keep_the_default_device(self, make_layer):
        # Each worker has its own layer, since random layers have state.
        layers = threading.local()
        opened = []
        stream = mx.stream

        def record(device):
            opened.append(threading.current_thread())
            return stream(device)

        def fn(x):
            if not hasattr(layers, "layer"):
                layers.layer = make_layer()
            return keras.ops.convert_to_numpy(layers.layer(x))

        self.addCleanup(setattr, mx, "stream", stream)
        mx.stream = record
        dataset = (
            grain.MapDataset.source([np.ones((8, 8, 3), "float32")] * 16)
            .map(fn)
            .to_iter_dataset(grain.ReadOptions(num_threads=4))
        )
        self.assertLen(list(dataset), 16)
        self.assertEqual(opened, [])
        self.assertEqual(mx.default_device(), mx.Device(mx.gpu))

    def test_main_thread_uses_the_scope(self):
        with keras.device("cpu"):
            self.assertEqual(mx.default_device(), mx.Device(mx.cpu))
        self.assertEqual(mx.default_device(), mx.Device(mx.gpu))
