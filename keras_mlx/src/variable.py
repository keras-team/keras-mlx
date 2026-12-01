import mlx.core as mx
import numpy as np

from keras.src.backend.common import KerasVariable
from keras_mlx.src.ops.core import convert_to_numpy
from keras_mlx.src.ops.core import convert_to_tensor

# mlx raises these for traced or stale inputs before it runs anything.
_UNEVALUATED_INPUT_ERROR = "[eval] Attempting to eval an array"


class Variable(KerasVariable):
    def _initialize(self, value):
        value = convert_to_tensor(value, dtype=self._dtype)
        # mx.compile reruns the initializer each call if the value stays lazy.
        try:
            mx.eval(value)
        except (ValueError, RuntimeError) as e:
            if not str(e).startswith(_UNEVALUATED_INPUT_ERROR):
                raise
        self._value = value

    def _direct_assign(self, value):
        self._value = value

    def _convert_to_tensor(self, value, dtype=None):
        return convert_to_tensor(value, dtype=dtype)

    def __mlx_array__(self):
        return self.value

    def __complex__(self):
        # mlx tries complex() before __mlx_array__, making x * variable
        # complex64. Remove once mlx checks __mlx_array__ first.
        raise TypeError(
            "A Keras Variable cannot be converted to a Python complex. "
            "Use `ops.convert_to_numpy(variable)` to read its value."
        )

    def __array__(self, dtype=None, *, copy=None):
        # The base class reads the mlx array as numpy, which raises for
        # bfloat16. convert_to_numpy handles it and returns a new array.
        value = convert_to_numpy(self.value)
        if copy:
            # value is already a copy, so only a dtype change copies again.
            copy = None
        return np.array(value, dtype=dtype, copy=copy)
