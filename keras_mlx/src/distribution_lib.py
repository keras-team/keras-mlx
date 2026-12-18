"""Distributed training across processes with `mlx.core.distributed`.

MLX gives each process one device. The trainer averages the gradients of
replicated variables over all processes. Processes that read the same data
shard run the same steps.

With `ModelParallel`, a variable whose layout names a mesh axis of size
more than 1 holds only this process's tile. A train step gathers the whole
values for the forward pass, averages the gradients and updates the tiles, so
the weights are whole only during a step. The optimizer slots stay tiles,
except in the first broadcast when several processes hold the same tile.
Training sharded variables needs an optimizer that updates each element on
its own, with no `clipnorm`, `global_clipnorm` or constraint on them. Build
every layer inside the distribution scope. Training with sharded optimizer
slots raises on a layer built outside it, even when its slots fit. Layer
output layouts can split only the batch axis.

Reading a sharded variable outside a train step gathers it too, for example
with `numpy()`, `get_weights()`, `save()`, `evaluate()` or `predict()`, so
every process must make the same reads in the same order. Every process
saves, each to its own path, since they would all write a shared one at once.
Each process keeps its own tile of the initial value, so every process must
initialize a sharded variable to the same value.
`keras.distribution.initialize()` syncs the random seed for this.
In `evaluate()` and `predict()`, a callback that gets `self.model`, as one
that reads the weights does, makes the next batch gather the sharded variables
again. It must do so at the same batch on every process, and `predict()` then
needs the same number of batches on each. `predict()` on a model that is not
built yet hangs when a process has no batch, since the others build the model
and gather without it. Like replicated variables, `predict()` reads the
sharded ones after the callbacks of its first batch, so an assign made there
on every process reaches every batch.

`model.quantize("ternary")` raises when any `TernaryDense` has a sharded
kernel, even one that `filters` leaves out. Calling `quantize("ternary")` on
such a layer directly is not supported. It packs only the layer's tile.
"""

import json
import math
import numbers
import os
import tempfile

import mlx.core as mx
import numpy as np

from keras.src import tree
from keras.src.backend.common import global_state
from keras.src.random import seed_generator
from keras.src.utils import rng_utils


def list_devices(device_type=None):
    """Return one device per process, the global devices of the group."""
    if device_type is None:
        device_type = "gpu" if mx.is_available(mx.gpu) else "cpu"
    device_type = device_type.lower()
    if device_type not in ("cpu", "gpu"):
        raise ValueError(
            f"Unknown device type for MLX. Received: device_type={device_type}"
        )
    if not mx.is_available(getattr(mx, device_type)):
        return []
    return [f"{device_type}:{i}" for i in range(num_processes())]


def get_device_count(device_type=None):
    """Return the number of devices, one per process."""
    return len(list_devices(device_type))


def initialize(job_addresses=None, num_processes=None, process_id=None):
    """Join the process group.

    Args:
        job_addresses: Optional string, comma separated `host:port` addresses
            of every process in rank order, used to set up the ring backend.
            If `None`, the configuration `mlx.launch` puts in the environment
            is used.
        num_processes: Optional integer, the total number of processes.
        process_id: Optional integer, the rank of the current process.
    """
    if job_addresses and "MLX_HOSTFILE" in os.environ:
        raise ValueError(
            "Pass either `job_addresses` or set `MLX_HOSTFILE`, not both. "
            f"Received: job_addresses={job_addresses}, "
            f"MLX_HOSTFILE={os.environ['MLX_HOSTFILE']}"
        )
    hostfile = None
    backend = "any"
    if job_addresses:
        addresses = job_addresses.split(",")
        if num_processes is not None and len(addresses) != num_processes:
            raise ValueError(
                "The MLX ring backend needs the address of every process in "
                f"`job_addresses`. Received: job_addresses={job_addresses}, "
                f"num_processes={num_processes}"
            )
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f:
            json.dump([[address] for address in addresses], f)
        hostfile = f.name
        os.environ["MLX_HOSTFILE"] = hostfile
        backend = "ring"
    set_rank = process_id is not None and "MLX_RANK" not in os.environ
    if set_rank:
        os.environ["MLX_RANK"] = str(process_id)

    # A single process runs without a distributed backend.
    strict = "MLX_HOSTFILE" in os.environ
    try:
        group = mx.distributed.init(strict=strict, backend=backend)
    finally:
        # The ring backend reads these once, while connecting.
        if hostfile is not None:
            os.remove(hostfile)
            del os.environ["MLX_HOSTFILE"]
        if set_rank:
            del os.environ["MLX_RANK"]

    if num_processes is not None and group.size() != num_processes:
        raise ValueError(
            f"The MLX distributed group has {group.size()} processes. "
            f"Received: num_processes={num_processes}"
        )
    if process_id is not None and group.rank() != process_id:
        raise ValueError(
            f"The MLX distributed group gave this process rank "
            f"{group.rank()}. Received: process_id={process_id}"
        )
    initialize_rng()


def initialize_rng():
    """Give every process the same global seed, so weights start equal."""
    if rng_utils.get_random_seed() is not None:
        return
    group = mx.distributed.init()
    if group.size() == 1:
        return
    seed = mx.array(seed_generator.make_default_seed(), mx.int32)
    rng_utils.set_random_seed(broadcast(seed, group).item())


def all_sum(x, group):
    """Return the sum of `x` over `group`, as int32 for bools."""
    # Not every MLX distributed backend can sum bools.
    if x.dtype == mx.bool_:
        x = x.astype(mx.int32)
    return mx.distributed.all_sum(x, group=group)


def all_min(x, group):
    """Return the elementwise min of `x` over `group`."""
    return mx.distributed.all_min(x, group=group)


def broadcast(x, group):
    """Return process 0's value of `x` on every process of `group`."""
    # MLX has no broadcast, so sum process 0's value with zeros.
    # The same graph on every process keeps the collectives in order.
    value = mx.where(group.rank() == 0, x, mx.zeros_like(x))
    return all_sum(value, group).astype(x.dtype)


def num_processes():
    """Return the number of processes, 1 without a distributed backend."""
    return mx.distributed.init().size()


def process_id():
    """Return the rank of the current process."""
    return mx.distributed.init().rank()


def _is_sharded(layout, batch_axis=None):
    """Return whether `layout` splits a tensor over a mesh axis.

    `batch_axis` on the first dimension does not count. With no mesh, every
    named axis counts.
    """
    if layout is None:
        return False
    mesh = layout.device_mesh
    sizes = {} if mesh is None else dict(zip(mesh.axis_names, mesh.shape))
    return any(
        sizes.get(axis) != 1
        for i, axis in enumerate(layout.axes)
        if axis is not None and not (i == 0 and axis == batch_axis)
    )


def _check_layout(layout, shape, received):
    """Raise if `layout` does not fit a tensor of `shape`."""
    if len(layout.axes) > len(shape):
        raise ValueError(
            "The layout has more axes than the tensor has dimensions. "
            f"{received}"
        )
    mesh = layout.device_mesh
    if mesh is not None and len(set(mesh.axis_names)) != len(mesh.axis_names):
        # A repeated name would make the size of a layout axis ambiguous.
        raise ValueError(
            "The axes of the device mesh must have different names. "
            f"Received: axis_names={mesh.axis_names}"
        )
    named = [axis for axis in layout.axes if axis is not None]
    if len(set(named)) != len(named):
        raise ValueError(
            f"A layout can name each device mesh axis only once. {received}"
        )


def distribute_tensor(tensor, layout):
    """Return `tensor` unchanged, a process keeps its own part of the batch."""
    if layout is None:
        return tensor
    # A layer output can be a structure of tensors.
    for value in tree.flatten(tensor):
        shape = getattr(value, "shape", None)
        if shape is None and isinstance(value, numbers.Number):
            shape = ()
        if shape is not None:
            received = f"Received: shape={shape}, layout={layout}"
            _check_layout(layout, shape, received)
    distribution = global_state.get_global_attribute("distribution")
    batch_axis = None if distribution is None else distribution.batch_dim_name
    if batch_axis is None and layout.device_mesh is not None:
        # Keras distributions default the batch axis to the first mesh axis.
        batch_axis = layout.device_mesh.axis_names[0]
    if _is_sharded(layout, batch_axis):
        raise NotImplementedError(
            "The MLX backend only supports splitting a tensor over the batch "
            "axis on its first dimension. Every other axis of the layout must "
            "be `None` or a device mesh axis of size 1. A `LayoutMap` key "
            "also matches layer outputs, whose paths end in `/output`. "
            f"Received: layout={layout}"
        )
    return tensor


def get_shard(layout, shape, path):
    """Return the tile of a variable this process holds, `None` if whole."""
    received = f"Received: path={path}, shape={shape}, layout={layout}"
    _check_layout(layout, shape, received)
    if not _is_sharded(layout):
        return None
    mesh = layout.device_mesh
    sizes = dict(zip(mesh.axis_names, mesh.shape))
    # Like a jax PartitionSpec, the dimensions past the layout are whole.
    axes = tuple(layout.axes) + (None,) * (len(shape) - len(layout.axes))
    for size, axis in zip(shape, axes):
        if axis is not None and size % sizes[axis]:
            raise ValueError(
                "Each sharded dimension must split evenly over its device "
                f"mesh axis. {received}"
            )
    return _Shard(shape, axes, mesh)


class _Shard:
    """The tile of a sharded variable that this process holds."""

    def __init__(self, shape, axes, mesh):
        # list_devices() names the device of process i "<type>:i".
        ranks = [int(device.split(":")[-1]) for device in mesh.devices.flat]
        if sorted(ranks) != list(range(num_processes())):
            raise ValueError(
                "The device mesh must have one device per process. "
                f"Received: devices={mesh.devices.tolist()}, "
                f"num_processes={num_processes()}"
            )
        ranks = np.reshape(ranks, mesh.shape)
        coords = np.argwhere(ranks == process_id())[0]
        mesh_axes = [
            None if axis is None else list(mesh.axis_names).index(axis)
            for axis in axes
        ]
        self.shape = tuple(shape)
        self.tiles = tuple(1 if i is None else mesh.shape[i] for i in mesh_axes)
        self.tile_shape = tuple(s // n for s, n in zip(shape, self.tiles))
        self.slices = tuple(
            slice(0, size)
            if i is None
            else slice(coords[i] * size, (coords[i] + 1) * size)
            for size, i in zip(self.tile_shape, mesh_axes)
        )
        replicated = [i for i in range(ranks.ndim) if i not in mesh_axes]
        self.replicas = math.prod(mesh.shape[i] for i in replicated)
        self.owner = all(coords[i] == 0 for i in replicated)
        self.order = None
        if self.replicas == 1:
            # The rank holding each tile, since all_gather stacks by rank.
            order = np.empty(ranks.size, int)
            for index in np.ndindex(ranks.shape):
                tile = [0 if i is None else index[i] for i in mesh_axes]
                order[np.ravel_multi_index(tile, self.tiles)] = ranks[index]
            if (order != np.arange(order.size)).any():
                self.order = mx.array(order)

    def local(self, value):
        """Return this process's tile of the whole `value`."""
        # A slice keeps the whole buffer alive. A small contiguous slice
        # still shares it, since mlx only copies when that frees enough.
        return mx.contiguous(value[self.slices])

    def gather(self, tile):
        """Return the whole value from the tiles of every process."""
        group = mx.distributed.init()
        if self.replicas > 1:
            # all_gather would move every replica of a tile, all_sum moves
            # two copies of the value. -0.0 keeps the sign of a -0.0 tile.
            value = mx.full(self.shape, -0.0, tile.dtype)
            # `where` keeps the graph the same on every process. MLX pairs
            # collectives in graph order, so queued steps would mismatch.
            zeros = mx.full(tile.shape, -0.0, tile.dtype)
            value[self.slices] = mx.where(self.owner, tile, zeros)
            return all_sum(value, group).astype(tile.dtype)
        tiles = mx.distributed.all_gather(tile[None], group=group)
        if self.order is not None:
            tiles = tiles[self.order]
        # Pair each tile grid axis with its tile axis, then merge the pairs.
        tiles = tiles.reshape(*self.tiles, *self.tile_shape)
        ndim = len(self.shape)
        axes = [axis for i in range(ndim) for axis in (i, ndim + i)]
        return tiles.transpose(axes).reshape(self.shape)


def _to_backend_mesh(device_mesh):
    """Return `device_mesh` unchanged since MLX has no mesh object."""
    return device_mesh


def _to_backend_layout(tensor_layout):
    """Return `tensor_layout` unchanged since MLX has no layout object."""
    return tensor_layout
