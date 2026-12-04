import mlx.core as mx
import numpy as np

from keras.src.backend.common import KerasVariable
from keras.src.backend.common import global_state
from keras_mlx.src import distribution_lib
from keras_mlx.src.ops.core import convert_to_numpy
from keras_mlx.src.ops.core import convert_to_tensor


def _is_sharded(layout):
    """Return whether `layout` splits a tensor over several processes."""
    mesh = layout.device_mesh
    sizes = dict(zip(mesh.axis_names, mesh.shape))
    return any(sizes[axis] > 1 for axis in layout.axes if axis is not None)


class Variable(KerasVariable):
    def _initialize_layout(self):
        # keras.distribution imports the backend, so read the global state.
        distribution = global_state.get_global_attribute("distribution")
        if self._layout is None and distribution is not None:
            self._layout = distribution.get_variable_layout(self)
        if self._layout is not None and _is_sharded(self._layout):
            raise NotImplementedError(
                "The MLX backend only supports replicated variables. Every "
                "axis of the layout must be `None` or a device mesh axis of "
                f"size 1. Received: path={self.path}, shape={self.shape}, "
                f"layout={self._layout}"
            )

    def _initialize(self, value):
        # `get_variable_layout` reads the shape, so set it first.
        self._shape = self._validate_shape(value.shape)
        self._initialize_layout()
        self._direct_assign(convert_to_tensor(value, dtype=self._dtype))

    def _initialize_with_initializer(self, initializer):
        super()._initialize_with_initializer(initializer)
        # mx.compile reruns the initializer each call if the value stays lazy.
        mx.eval(self._value)

    def _direct_assign(self, value):
        if self._layout is not None:
            value = distribution_lib.distribute_tensor(value, self._layout)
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
