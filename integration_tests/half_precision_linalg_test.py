"""Tests linalg ops on float16 and bfloat16, which mlx itself rejects."""

import mlx.core as mx
import numpy as np
from absl.testing import parameterized

from keras import ops
from keras import tree
from keras.src import testing

RNG = np.random.RandomState(0)
A = RNG.uniform(-1.0, 1.0, (4, 4)).astype("float32")
B = RNG.uniform(-1.0, 1.0, (4, 2)).astype("float32")
SPD = A @ A.T + 4 * np.eye(4, dtype="float32")
CHOL = np.linalg.cholesky(SPD)

OPS = {
    "cholesky": (ops.cholesky, SPD),
    "cholesky_inverse": (ops.cholesky_inverse, CHOL),
    "eig": (ops.eig, SPD),
    "eigh": (ops.eigh, SPD),
    "inv": (ops.inv, SPD),
    "lstsq": (ops.lstsq, A, B),
    "lu_factor": (ops.lu_factor, A),
    "matrix_power": (lambda a: ops.matrix_power(a, -2), SPD),
    "matrix_rank": (ops.matrix_rank, A),
    "qr": (ops.qr, A),
    "qr_complete": (lambda a: ops.qr(a, mode="complete"), B),
    "solve": (ops.solve, SPD, B),
    "solve_vector": (ops.solve, SPD, B[:, 0]),
    "solve_triangular": (
        lambda a, b: ops.solve_triangular(a, b, lower=True),
        CHOL,
        B,
    ),
    "svd": (ops.svd, A),
    "svd_reduced": (lambda a: ops.svd(a, full_matrices=False), B),
    "singular_values": (lambda a: ops.svd(a, compute_uv=False), A),
}


class HalfPrecisionLinalgTest(testing.TestCase):
    @parameterized.named_parameters(
        (f"{name}_{dtype}", name, getattr(mx, dtype))
        for name in OPS
        for dtype in ("float16", "bfloat16")
    )
    def test_matches_float32(self, name, dtype):
        op, *arrays = OPS[name]
        inputs = [mx.array(x, dtype) for x in arrays]
        expected = op(*[x.astype(mx.float32) for x in inputs])
        outputs = op(*inputs)
        for x, y in zip(
            tree.flatten(outputs), tree.flatten(expected), strict=True
        ):
            # Complex and integer outputs have no half precision.
            self.assertEqual(
                x.dtype, dtype if y.dtype == mx.float32 else y.dtype
            )
            self.assertTrue(mx.array_equal(x, y.astype(x.dtype)))

    def test_rank_uses_the_input_precision(self):
        # The last direction is noise in bfloat16, but not in float32.
        x = mx.array([[1.0, 0.0], [0.0, 1e-3]])
        self.assertEqual(ops.matrix_rank(x), 2)
        self.assertEqual(ops.matrix_rank(x.astype(mx.bfloat16)), 1)

    @parameterized.parameters("float16", "bfloat16", "float32")
    def test_rank_of_large_matrices(self, dtype):
        rng = np.random.RandomState(0)
        x = rng.normal(size=(200, 20)) @ rng.normal(size=(20, 150)) / 20
        x = mx.array(x.astype("float32")).astype(getattr(mx, dtype))
        self.assertEqual(ops.matrix_rank(x), 20)

        ones = mx.ones((1100, 1), x.dtype)
        self.assertEqual(ops.matrix_rank(ones), 1)
        self.assertAllClose(ops.lstsq(ones, ones[:, 0]), [1.0], atol=1e-2)

    def test_lstsq_cutoff(self):
        # The bfloat16 cutoff is between the last two singular values.
        a = np.zeros((32, 3), "float32")
        np.fill_diagonal(a, [1, 1 / 8, 1 / 16])
        b = a.sum(axis=1)
        for dtype, expected in (
            (mx.bfloat16, [1.0, 1.0, 0.0]),
            (mx.float32, [1.0, 1.0, 1.0]),
        ):
            x = ops.lstsq(mx.array(a, dtype), mx.array(b, dtype))
            self.assertAllClose(x, expected, atol=1e-2)

    def test_lstsq_rejects_a_batch(self):
        a = mx.stack([mx.eye(2), 2 * mx.eye(2)])
        with self.assertRaisesRegex(ValueError, "must be 2D"):
            ops.lstsq(a, mx.eye(2))

    def test_real_outputs_of_complex_inputs(self):
        x = mx.array([[2, 1j], [-1j, 2]], mx.complex64)
        for values in (
            ops.svd(x)[1],
            ops.svd(x, compute_uv=False),
            ops.eigh(x)[0],
        ):
            self.assertEqual(values.dtype, mx.float32)
            self.assertAllClose(np.sort(values), [1.0, 3.0], atol=1e-5)

    def test_batched_cholesky_inverse(self):
        chol = mx.array(np.stack([CHOL, 2 * CHOL]))
        expected = np.linalg.inv(np.stack([SPD, 4 * SPD]))
        self.assertAllClose(ops.cholesky_inverse(chol), expected, atol=1e-5)

    def test_inv_gradient(self):
        x = mx.array(SPD, mx.float16)
        grad = mx.grad(lambda x: mx.sum(ops.inv(x).astype(mx.float32)))
        self.assertEqual(grad(x).dtype, mx.float16)
        self.assertAllClose(
            grad(x), grad(x.astype(mx.float32)), atol=1e-3, rtol=1e-3
        )
