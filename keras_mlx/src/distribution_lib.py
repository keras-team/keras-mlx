"""Distributed training across processes with `mlx.core.distributed`.

MLX gives each process one device. The trainer averages the gradients of
replicated variables over all processes. Processes that read the same data
shard run the same steps. Each process counts the same, as with
`tf.distribute`, so when the batches of a step differ in size, a sample in a
smaller one weighs more.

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

Outside a distribution scope, `fit()`, `train_on_batch()` and `evaluate()`
raise on a model with sharded variables. A train step there has no process
group, so it would take each tile for the whole variable. `evaluate()` there
runs each process on its own batches, and their counts can differ. A
callback's gather needs every process at the same batch, and voting on the
count would leave batches out of each process's metrics. Other reads of a
sharded variable gather it, for example `predict()`, `test_on_batch()`,
`numpy()`, `get_weights()`, `save()` or calling the model, so every process
must make the same reads in the same order. Every process saves, each to its
own path, since they would all write a shared one at once. Each process keeps
its own tile of the initial value, so every process must initialize a sharded
variable to the same value. `keras.distribution.initialize()` syncs the random
seed for this.

In `evaluate()` and `predict()`, a callback that gets `self.model` on any
process, as one that reads the weights does, makes every process gather the
sharded variables again before the step of that batch. In `evaluate()`, a
callback that assigns to a variable it kept, not one it got through
`self.model`, keeps the assign only on processes that got `self.model` first.
In the distribution scope, `predict()` raises on a model that is not built yet
when a process has no batch, since that process cannot build it. While Keras
infers shapes, as in the builds that `fit()`, `evaluate()` and `predict()`
run, a sharded variable that already holds a value reads as zeros, so a
`build()` that computes a weight from one gets zeros.

Every process must make the same calls on a model, in the same build state.
The processes vote where their collectives could still differ: on the batch
count of each `evaluate()` batch, on a callback sync in each `evaluate()` and
`predict()` batch, and on the sharded variables of a new train step. A train
step averages the float state that any process assigned in an earlier step.
A step that assigns such a value for the first time, on any process, runs
again on every process, Python code included. Later assigns to it do not
rerun the step. `evaluate()` and `predict()` average no state, so a value
their steps assign can differ between processes, and a sharded one ends up
with a tile from each process.

These break the contract and hang:

- Compiling the model again, or creating weights or replacing a layer, on
  one process alone. A layer with no weights can build on one process, but
  `predict()` hangs on a model with no weights built on some processes only.
- Different sharded layouts on each process. A train step raises on them
  after the optimizer builds, so `evaluate()`, `predict()` and an optimizer
  that reads the weights when it builds, such as `ScheduleFreeAdamW`, run
  mismatched collectives first, which hang or give wrong values.
- Input that makes Keras raise on one process before the first vote, such as
  an empty generator, or no batch on one process when the model, loss or
  metrics still have to build. An empty array on a built model only makes
  every process run no batches.
- In `predict()`, a callback that reads sharded weights at a batch that
  other processes do not have.
- Another `mx.compile` whose function gathers a sharded variable, or runs a
  collective on an array it closes over, traced again on one process alone.
  Such a collective runs once, in the trace. One on an argument of the
  function is part of the compiled graph and runs on every call.

`model.quantize("ternary")` raises when any `TernaryDense` has a sharded
kernel, even one that `filters` leaves out. Calling `quantize("ternary")` on
such a layer directly is not supported. It packs only the layer's tile.
"""

import contextlib
import itertools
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


# Depends on the last collective this process issued. MLX runs independent
# collectives in graph order and mx.compile drops unused ones, so each waits
# for the one before it.
_chain = None
# Whether the trainer is tracing a step under `_traced_chain()`.
_in_traced_chain = False


@contextlib.contextmanager
def _traced_chain(token):
    """Chain the collectives of a traced step after `token`, an input.

    Restores the chain on exit, since the trace leaves tracers in it.
    """
    global _chain, _in_traced_chain
    previous = _chain, _in_traced_chain
    _chain, _in_traced_chain = token, True
    try:
        yield
    finally:
        _chain, _in_traced_chain = previous


def _set_chain(token):
    """Make the next collective wait for `token`."""
    global _chain
    _chain = token


def _chained(collective, x, group):
    """Return `collective(x, group=group)`, run after the last collective.

    Then makes the next collective wait for this one, so every process runs
    them in the order its code issues them, whatever the graph of its step.
    One traced by an `mx.compile` the trainer does not run is not chained.
    """
    global _chain
    chained = x if _chain is None else mx.depends(x, _chain)
    if not _in_traced_chain:
        try:
            mx.eval(chained)
        except ValueError as error:
            # mlx has no way to ask whether it is tracing, so match its
            # refusal. Tracers must not reach the chain.
            if not str(error).startswith("[eval]"):
                raise
            return collective(x, group=group)
    result = collective(chained, group=group)
    # A scalar, so the chain does not keep the result alive once evaluated.
    _chain = mx.depends(mx.array(False), result)
    return result


def all_sum(x, group):
    """Return the sum of `x` over `group`, as int32 for bools."""
    # Not every MLX distributed backend can sum bools.
    if x.dtype == mx.bool_:
        x = x.astype(mx.int32)
    return _chained(mx.distributed.all_sum, x, group)


def all_min(x, group):
    """Return the elementwise min of `x` over `group`."""
    return _chained(mx.distributed.all_min, x, group)


def min_max(values, group):
    """Return the min and the max over `group` of each int or bool."""
    values = mx.array(values, mx.int32)
    # One collective, since the max is minus the min of the negatives.
    lows, highs = all_min(mx.stack([values, -values]), group).tolist()
    return lows, [-high for high in highs]


def all_gather(x, group):
    """Return the values of `x` of every process, stacked on the first axis."""
    return _chained(mx.distributed.all_gather, x, group)


# The size from which `all_mean` starts a new collective.
_ALL_MEAN_CHUNK_BYTES = 32 * 1024**2


def all_mean(values, group):
    """Return the mean of each array of `values` over `group`.

    Like `mlx.nn.average_gradients`, it sends runs of arrays of one dtype in
    collectives of about 32 MiB. That function cannot be reused since it
    does not chain its collectives to each other.
    """
    values = list(values)
    chunks = []
    size = 0
    for i, value in enumerate(values):
        if (
            not chunks
            or values[chunks[-1][-1]].dtype != value.dtype
            or size >= _ALL_MEAN_CHUNK_BYTES
        ):
            chunks.append([])
            size = 0
        chunks[-1].append(i)
        size += value.nbytes
    for chunk in chunks:
        flat = mx.concatenate([values[i].reshape(-1) for i in chunk])
        dtype = flat.dtype
        if dtype == mx.float16:
            # The sum can pass the float16 max before the division.
            flat = flat.astype(mx.float32)
        total = (all_sum(flat, group) / group.size()).astype(dtype)
        offsets = itertools.accumulate(values[i].size for i in chunk[:-1])
        for i, part in zip(chunk, mx.split(total, list(offsets))):
            values[i] = part.reshape(values[i].shape)
    return values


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


# Whether this process has sharded a variable, so local models skip looking.
_any_sharded = False


def get_shard(layout, shape, path):
    """Return the tile of a variable this process holds, `None` if whole."""
    global _any_sharded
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
    shard = _Shard(shape, axes, mesh)
    _any_sharded = True
    return shard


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
        tiles = all_gather(tile[None], group)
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
