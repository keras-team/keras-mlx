import contextlib

import mlx.core as mx
import numpy as np

from keras.src.backend.common import KerasVariable
from keras.src.backend.common import global_state
from keras.src.backend.common.stateless_scope import get_stateless_scope
from keras.src.backend.common.stateless_scope import in_stateless_scope
from keras.src.backend.common.symbolic_scope import in_symbolic_scope
from keras_mlx.src import distribution_lib
from keras_mlx.src.ops.core import convert_to_numpy
from keras_mlx.src.ops.core import convert_to_tensor

# Set per thread while the optimizer updates tiles.
_TILE_SHAPES = "mlx_tile_shapes"


@contextlib.contextmanager
def tile_shapes():
    """Make sharded variables report their tile shape in this thread.

    The optimizer updates tiles in a `StatelessScope`, which checks each
    value against the shape of its variable.
    """
    previous = global_state.get_global_attribute(_TILE_SHAPES)
    global_state.set_global_attribute(_TILE_SHAPES, True)
    try:
        yield
    finally:
        global_state.set_global_attribute(_TILE_SHAPES, previous)


class Variable(KerasVariable):
    # The tile this process holds when the layout shards the variable.
    _shard = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._shard is not None:
            # The base class reads the shape back from the stored tile.
            self._shape = self._shard.shape

    def _initialize_layout(self):
        # keras.distribution imports the backend, so read the global state.
        distribution = global_state.get_global_attribute("distribution")
        if self._layout is None and distribution is not None:
            self._layout = distribution.get_variable_layout(self)
        if self._layout is not None:
            self._shard = distribution_lib.get_shard(
                self._layout, self._shape, self.path
            )

    @property
    def shape(self):
        if self._shard is not None and global_state.get_global_attribute(
            _TILE_SHAPES
        ):
            return self._shard.tile_shape
        return self._shape

    @property
    def value(self):
        if self._shard is None or self._value is None:
            return super().value
        if (
            in_stateless_scope()
            and get_stateless_scope().get_current_value(self) is not None
        ):
            return super().value
        if in_symbolic_scope():
            # Shapes need no values, and a process that builds alone would
            # wait forever in the gather.
            value = mx.zeros(self._shape, self._value.dtype)
        else:
            value = self._shard.gather(self._value)
        return self._maybe_autocast(value)

    @property
    def _local_value(self):
        """This process's tile, or the whole value when not sharded."""
        return self._value

    def _assign_local(self, value):
        """Store `value` as this process's tile, with no collective."""
        value = self._convert_to_tensor(value, dtype=self._dtype)
        shape = self._shape if self._shard is None else self._shard.tile_shape
        if tuple(value.shape) != tuple(shape):
            raise ValueError(
                f"The value must have the tile shape {shape}. "
                f"Received: value.shape={value.shape}"
            )
        self._value = value

    def _initialize(self, value):
        # `get_variable_layout` reads the shape, so set it first.
        self._shape = self._validate_shape(value.shape)
        self._initialize_layout()
        value = convert_to_tensor(value, dtype=self._dtype)
        if self._layout is not None and self._shard is None:
            # As on jax and torch. Here it only checks the layout against
            # the shape, so once at creation is enough. `get_shard` has
            # checked a sharded one.
            value = distribution_lib.distribute_tensor(value, self._layout)
        self._direct_assign(value)

    def _initialize_with_initializer(self, initializer):
        super()._initialize_with_initializer(initializer)
        # mx.compile reruns the initializer each call if the value stays lazy.
        mx.eval(self._value)

    def _direct_assign(self, value):
        if self._shard is not None:
            value = self._shard.local(value)
            # Evaluate now so the tile stops holding the whole value.
            mx.eval(value)
        self._value = value

    def _convert_to_tensor(self, value, dtype=None):
        return convert_to_tensor(value, dtype=dtype)

    def __mlx_array__(self):
        return self.value

    def __repr__(self):
        if self._shard is None or self._value is None:
            return super().__repr__()
        # The base class would print the tile next to the whole shape.
        return (
            f"<Variable path={self.path}, shape={self.shape}, "
            f"dtype={self.dtype}>"
        )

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
