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
from keras_mlx.src.ops.core import to_mlx_dtype

# Set per thread by `map_tiles`.
_MAPPED_TILES = "mlx_mapped_tiles"


@contextlib.contextmanager
def map_tiles(variables, values):
    """Yield `values` with each tile gathered, for a `StatelessScope`.

    A variable mapped to a gathered value still uses its tile. The gather is
    lazy, so it only runs if something reads the whole value.
    """
    previous = global_state.get_global_attribute(_MAPPED_TILES)
    tiles = dict(previous or {})
    mapped = []
    for variable, value in zip(variables, values):
        if variable._shard is not None and value.shape != variable.shape:
            tile = value
            value = variable._shard.gather(tile, variable._shard.axis)
            tiles[id(variable)] = value, tile
        mapped.append(value)
    global_state.set_global_attribute(_MAPPED_TILES, tiles)
    try:
        yield mapped
    finally:
        global_state.set_global_attribute(_MAPPED_TILES, previous)


class Variable(KerasVariable):
    # Set when the layout splits the variable. `_value` is then a tile.
    _shard = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._shard is not None:
            # The base class reads the shape back from the stored tile.
            self._shape = self._whole_shape

    def _initialize_layout(self):
        # keras.distribution imports the backend, so read the global state.
        distribution = global_state.get_global_attribute("distribution")
        if self._layout is None and distribution is not None:
            self._layout = distribution.get_variable_layout(self)
        self._shard = distribution_lib.get_shard(
            self._layout, self._shape, self.path
        )
        self._whole_shape = self._shape

    @property
    def _tile(self):
        """This process's tile, or `None` to use the whole `value`."""
        # A process can build alone, so shape inference runs no collective.
        if self._shard is None or in_symbolic_scope():
            return None
        tile = self._value
        if in_stateless_scope():
            value = get_stateless_scope().get_current_value(self)
            if value is not None:
                tiles = global_state.get_global_attribute(_MAPPED_TILES) or {}
                gathered, tile = tiles.get(id(self), (None, None))
                if value is not gathered:
                    # Assigned in the scope, so only the whole value is known.
                    return None
        return None if tile is None else self._maybe_autocast(tile)

    @property
    def value(self):
        tile = self._tile
        if tile is not None:
            return self._shard.gather(tile, self._shard.axis)
        if self._shard is not None and in_symbolic_scope():
            return self._maybe_autocast(
                mx.zeros(self._shape, to_mlx_dtype(self._dtype))
            )
        return super().value

    @property
    def _step_value(self):
        """The value that a compiled step takes, a tile if sharded."""
        tile = self._tile
        return self.value if tile is None else tile

    def _set_step_value(self, value):
        """Store a value that a compiled step returned."""
        if self._shard is not None and value.shape == self._shard.tile_shape:
            if not in_stateless_scope():
                self._value = value.astype(to_mlx_dtype(self._dtype))
                return
            value = self._shard.gather(value, self._shard.axis)
        self.assign(value)

    def _initialize(self, value):
        # `get_variable_layout` reads the shape, so set it first.
        self._shape = self._validate_shape(value.shape)
        self._initialize_layout()
        value = convert_to_tensor(value, dtype=self._dtype)
        if self._layout is not None and self._shard is None:
            # As on jax and torch. Here it only checks the layout against
            # the shape, so once at creation is enough.
            value = distribution_lib.distribute_tensor(value, self._layout)
        self._direct_assign(value)

    def _initialize_with_initializer(self, initializer):
        super()._initialize_with_initializer(initializer)
        # mx.compile reruns the initializer each call if the value stays lazy.
        mx.eval(self._value)

    def _direct_assign(self, value):
        if self._shard is not None:
            value = self._shard.local(value)
            # Evaluate now to free the whole value.
            mx.eval(value)
        self._value = value

    def _convert_to_tensor(self, value, dtype=None):
        return convert_to_tensor(value, dtype=dtype)

    def __mlx_array__(self):
        return self.value

    def __repr__(self):
        if self._shard is None:
            return super().__repr__()
        # The base class would print the tile next to the whole shape.
        return (
            f"<Variable path={self.path}, shape={self.shape}, "
            f"dtype={self.dtype}, layout={self._layout}>"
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
