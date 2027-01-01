"""Distributed training across processes with `mlx.core.distributed`.

MLX gives each process one device. Variables stay replicated and the trainer
averages the gradients over all processes. `ModelParallel` runs the same way
when every mesh axis its variable layouts name has size 1. Processes that read
the same data shard then run the same steps.

On a `(1, num_processes)` mesh, a layout can also split a variable into one tile
per process. `matmul`, `einsum` and `take` compute on the tile, and any other
read gathers the variable. Every process must then make the same calls.
"""

import json
import numbers
import os
import tempfile

import mlx.core as mx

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


def _batch_axis(layout):
    """Return the name of the mesh axis that splits the batch."""
    distribution = global_state.get_global_attribute("distribution")
    batch_axis = None if distribution is None else distribution.batch_dim_name
    if batch_axis is None and layout.device_mesh is not None:
        # Keras distributions default the batch axis to the first mesh axis.
        batch_axis = layout.device_mesh.axis_names[0]
    return batch_axis


def _check_layout(layout, shape, received):
    """Raise if `layout` does not fit a tensor of `shape`."""
    if len(layout.axes) > len(shape):
        raise ValueError(
            "The layout has more axes than the tensor has dimensions. "
            f"{received}"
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
    if _is_sharded(layout, _batch_axis(layout)):
        raise NotImplementedError(
            "The MLX backend only supports splitting a tensor over the batch "
            "axis on its first dimension. Every other axis of the layout must "
            "be `None` or a device mesh axis of size 1. A `LayoutMap` key "
            "also matches layer outputs, whose paths end in `/output`. "
            f"Received: layout={layout}"
        )
    return tensor


@mx.custom_function
def _gather(x):
    return mx.distributed.all_gather(x, group=mx.distributed.init())


@_gather.vmap
def _gather_vmap(x, axis):
    # The rule of MLX joins the processes along the mapped axis.
    return _gather(mx.moveaxis(x, axis, 1)), 1


@mx.custom_function
def _share(x):
    """Return `x`, with its gradient summed over the processes."""
    return x


@_share.vjp
def _share_vjp(x, cotangent, output):
    return mx.distributed.all_sum(cotangent, group=mx.distributed.init())


@_share.vmap
def _share_vmap(x, axis):
    # Without a rule, the gradient of a mapped function is not summed.
    return _share(x), axis


class Shard:
    """The split of a variable into one tile per process along `axis`."""

    def __init__(self, shape, axis):
        self.axis = axis
        self.size = shape[axis] // num_processes()
        self.start = process_id() * self.size
        self.tile_shape = (*shape[:axis], self.size, *shape[axis + 1 :])

    def split(self, x, axis):
        """Return this process's part of `x` along `axis`."""
        return mx.split(x, num_processes(), axis=axis)[process_id()]

    def local(self, value):
        """Return this process's tile of the whole `value`."""
        # A slice would keep the buffer of the whole value alive.
        return mx.contiguous(self.split(value, self.axis))

    def gather(self, x, axis):
        """Return the parts of every process, joined along `axis`."""
        return mx.moveaxis(_gather(mx.moveaxis(x, axis, 0)), 0, axis)

    def sum(self, x):
        """Return the sum of `x` over the processes."""
        return all_sum(x, mx.distributed.init()).astype(x.dtype)

    share = staticmethod(_share)


def get_shard(layout, shape, path):
    """Return the `Shard` of a variable, or `None` if it stays whole."""
    if not _is_sharded(layout):
        return None
    received = f"Received: path={path}, shape={shape}, layout={layout}"
    _check_layout(layout, shape, received)
    mesh = layout.device_mesh
    sizes = {} if mesh is None else dict(zip(mesh.axis_names, mesh.shape))
    split = [
        (i, axis)
        for i, axis in enumerate(layout.axes)
        if axis is not None and sizes.get(axis) != 1
    ]
    axis, name = split[0]
    if (
        len(split) > 1
        or name == _batch_axis(layout)
        or sizes.get(name) != num_processes()
    ):
        # MLX cannot split a process group on every distributed backend.
        raise NotImplementedError(
            "The MLX backend can split a variable only over a device mesh "
            "axis that holds every process and is not the batch axis, such "
            "as the second axis of a `(1, num_processes)` mesh. "
            f"{received}, num_processes={num_processes()}"
        )
    # list_devices() names the device of process i "<type>:i".
    ranks = [int(device.split(":")[-1]) for device in mesh.devices.flat]
    if ranks != list(range(num_processes())):
        raise ValueError(
            "The device mesh must list the device of each process in order. "
            f"Received: devices={mesh.devices.tolist()}"
        )
    if shape[axis] % len(ranks):
        raise ValueError(
            "A sharded dimension must split evenly over its device mesh "
            f"axis. {received}"
        )
    return Shard(shape, axis)


def _to_backend_mesh(device_mesh):
    """Return `device_mesh` unchanged since MLX has no mesh object."""
    return device_mesh


def _to_backend_layout(tensor_layout):
    """Return `tensor_layout` unchanged since MLX has no layout object."""
    return tensor_layout
