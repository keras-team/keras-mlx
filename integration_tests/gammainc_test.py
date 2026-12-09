"""Tests for `gammainc` cases the keras op tests do not cover."""

import mlx.core as mx
import numpy as np
import scipy.special
from absl.testing import parameterized

from keras import ops
from keras.src import testing


class GammaincTest(testing.TestCase):
    @parameterized.named_parameters(
        ("below_expansion", np.nextafter(np.float32(128), np.float32(0))),
        ("first_expansion", 128.0),
        ("thousands", 4096.0),
        ("uint16_max", 65535.0),
        ("million", 1e6),
    )
    def test_large_a(self, a):
        # Up to 12 standard deviations around the mean, and far past them.
        z = np.concatenate([np.linspace(-12.0, 12.0, 97), [-100.0, 100.0]])
        x = np.maximum(a + np.sqrt(a) * z, 0.0).astype("float32")
        a = np.full(x.shape, a, dtype="float32")
        expected = scipy.special.gammainc(
            a.astype("float64"), x.astype("float64")
        )
        out = ops.convert_to_numpy(ops.gammainc(a, x))
        self.assertAllClose(out, expected, atol=1e-6, rtol=0)
        # The lower tail keeps its relative accuracy while float32 holds it.
        tail = (expected > 1e-30) & (expected < 0.5)
        self.assertAllClose(out[tail], expected[tail], atol=0, rtol=1e-3)

    def test_large_a_lower_tail(self):
        # Both sides of where the expansion stops, at x == 0.7 * a.
        a = np.full((4,), 1024.0, dtype="float32")
        x = np.array([850.0, 720.0, 710.0, 700.0], dtype="float32")
        self.assertAllClose(
            ops.gammainc(a, x),
            scipy.special.gammainc(a.astype("float64"), x.astype("float64")),
            atol=0,
            rtol=1e-3,
        )

    def test_large_a_edges(self):
        a = np.array([2000, 2000, 2000, 5e4, 5e4, np.inf, 3000], "float32")
        x = np.array([0, np.inf, np.nan, 1, 1e9, 5, -1], "float32")
        self.assertAllClose(
            ops.gammainc(a, x), [0.0, 1.0, np.nan, 0.0, 1.0, 0.0, np.nan]
        )

    def test_large_a_gradient(self):
        # The last pair is where a + 1 rounds to a in float32.
        a = mx.array([5000.0, 5000.0, 2000.0, 9000.0, 2.0**24])
        x = mx.array([5010.0, 100.0, 0.0, 1e8, 2.0**24])
        grad_a, grad_x = mx.grad(
            lambda a, x: mx.sum(ops.gammainc(a, x)), argnums=(0, 1)
        )(a, x)
        # The derivative in x is the gamma density.
        a64 = np.array([5000.0, 2.0**24])
        x64 = np.array([5010.0, 2.0**24])
        density = np.exp(
            (a64 - 1.0) * np.log(x64) - x64 - scipy.special.gammaln(a64)
        )
        self.assertAllClose(
            grad_x,
            [density[0], 0.0, 0.0, 0.0, density[1]],
            atol=0,
            rtol=1e-4,
        )
        step = np.array([1.0, 16.0])
        difference = (
            scipy.special.gammainc(a64 + step, x64)
            - scipy.special.gammainc(a64 - step, x64)
        ) / (2.0 * step)
        self.assertAllClose(
            grad_a,
            [difference[0], 0.0, 0.0, 0.0, difference[1]],
            atol=0,
            rtol=1e-3,
        )

    def test_infinite_input_gradient(self):
        # An infinite x or a must not put a nan in the other elements.
        a = mx.array([1024.0, 1024.0, mx.inf, 3.0])
        x = mx.array([1024.0, mx.inf, 5.0, mx.inf])
        grad_a, grad_x = mx.grad(
            lambda a, x: mx.sum(ops.gammainc(a, x)), argnums=(0, 1)
        )(a, x)
        self.assertAllClose(
            grad_a, [-0.012468, 0.0, 0.0, 0.0], atol=0, rtol=1e-3
        )
        self.assertAllClose(
            grad_x, [0.012463, 0.0, 0.0, 0.0], atol=0, rtol=1e-3
        )
