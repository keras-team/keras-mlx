"""Tests that Python scalar operands stay weakly typed."""

import numpy as np
from absl.testing import parameterized

import keras
from keras import ops
from keras.src import testing


class PythonScalarPromotionTest(testing.TestCase):
    @parameterized.product(
        op=("dot", "inner", "kron", "vdot"),
        dtype=("bfloat16", "float16", "float32", "int8", "int32", "uint16"),
        scalar=(True, 2, 2.0),
    )
    def test_matches_symbolic_dtype(self, op, dtype, scalar):
        fn = getattr(ops, op)
        symbolic = keras.KerasTensor((1,), dtype=dtype)
        x = np.ones((1,), dtype)
        self.assertDType(fn(x, scalar), fn(symbolic, scalar).dtype)
        self.assertDType(fn(scalar, x), fn(scalar, symbolic).dtype)

    @parameterized.parameters("dot", "inner")
    def test_scalar_multiplies(self, op):
        fn = getattr(ops, op)
        x = np.array([3, 5], "float16")
        self.assertAllEqual(fn(x, 0.1), x * np.float16(0.1))
        # 2**24 + 1 is not a float32, so a float contraction would lose the 1.
        x = np.array([1, 2], "int32")
        self.assertAllEqual(fn(x, 2**24 + 1), [2**24 + 1, 2**25 + 2])
        self.assertAllEqual(fn(2**24 + 1, x), [2**24 + 1, 2**25 + 2])

    @parameterized.parameters("dot", "inner")
    def test_uint32_is_not_wrapped_before_the_contraction(self, op):
        x = np.array([2**31, 2**31 - 128], "uint32")
        y = np.array([1, -1], "int32")
        self.assertAllEqual(getattr(ops, op)(x, y), 128)

    def test_vdot_scalar(self):
        x = np.array([3], "float16")
        self.assertAllEqual(ops.vdot(x, 0.1), (x * np.float16(0.1))[0])

    def test_mod_of_bools_is_int32(self):
        x = np.array([True, False])
        symbolic = keras.KerasTensor((2,), dtype="bool")
        self.assertDType(ops.mod(x, x), ops.mod(symbolic, symbolic).dtype)
        self.assertDType(ops.mod(x, True), ops.mod(symbolic, True).dtype)
        self.assertAllEqual(ops.mod(x, True), [0, 0])

    def test_gammainc_computes_in_float32(self):
        # 2049 rounds to 2048 as a float16, so the operands are not cast first.
        a = np.array([2049], "uint16")
        x = np.array([2048], "float16")
        result = ops.gammainc(a, x)
        self.assertDType(result, "float16")
        self.assertAllClose(result, [0.4941], atol=2e-3)
