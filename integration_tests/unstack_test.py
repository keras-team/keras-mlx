"""Tests for unstacking long arrays."""

import math
import os
import subprocess
import sys

import mlx.core as mx
import numpy as np

import keras
from keras.src import testing

# Prints the memory in MB that unstacking a long array adds to the process.
_UNSTACK_MEMORY = """
import resource
import sys

import mlx.core as mx

import keras

def memory():
    if sys.platform == "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    # Some linux containers do not report the peak.
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if "VmRSS" in x) / 2**10

x = mx.zeros((8000, 1))
mx.eval(x)
before = memory()
outputs = keras.ops.unstack(x)
# The eval frees the links between the outputs, so measure first.
print(memory() - before)
"""


class UnstackTest(testing.TestCase):
    def test_lengths_around_the_block_size(self):
        for length in (1, 63, 64, 65, 128, 130):
            for axis in (0, 1, -1):
                with self.subTest(length=length, axis=axis):
                    shape = [2, 3, 4]
                    shape[axis] = length
                    x = np.arange(math.prod(shape), dtype="float32")
                    x = x.reshape(shape)
                    outputs = keras.ops.unstack(x, axis=axis)
                    self.assertLen(outputs, length)
                    self.assertAllEqual(
                        np.stack(
                            [keras.ops.convert_to_numpy(y) for y in outputs],
                            axis=axis,
                        ),
                        x,
                    )

    def test_gradient(self):
        x = mx.random.normal((130, 3))
        scale = mx.random.normal((130, 3))

        def loss(x):
            outputs = keras.ops.unstack(x)
            # Leaves out some outputs, which get a zero gradient.
            return sum((outputs[i] * scale[i]).sum() for i in range(1, 130, 2))

        expected = np.array(scale)
        expected[::2] = 0
        for grad in (mx.grad(loss), mx.compile(mx.grad(loss))):
            self.assertAllClose(grad(x), expected)

    def test_gradient_memory_is_linear(self):
        def loss(x):
            state = mx.zeros(x.shape[1:])
            for y in keras.ops.unstack(x):
                state = mx.tanh(state + y)
            return state.sum()

        x = mx.random.normal((1280, 256))
        grad = mx.compile(mx.grad(loss))
        mx.eval(grad(x))
        mx.synchronize()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        mx.eval(grad(x))
        # Stacking needs twice the input, slice vjps more than 8 times.
        self.assertLess(mx.get_peak_memory() - before, 4 * x.nbytes)

    def test_memory_of_a_long_array(self):
        result = subprocess.run(
            [sys.executable, "-c", _UNSTACK_MEMORY],
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "KERAS_BACKEND": "mlx"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(float(result.stdout.split()[-1]), 200)
