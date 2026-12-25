import contextlib
import itertools
import warnings
import weakref
import zlib

import mlx.core as mx
import numpy as np

from keras.src import callbacks as callbacks_module
from keras.src import optimizers as optimizers_module
from keras.src import tree
from keras.src.backend import config
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.backend.common.symbolic_scope import SymbolicScope
from keras.src.backend.common.symbolic_scope import in_symbolic_scope
from keras.src.distribution.distribution_lib import DataParallel
from keras.src.distribution.distribution_lib import ModelParallel
from keras.src.distribution.distribution_lib import distribution
from keras.src.ops.function import Function
from keras.src.trainers.data_adapters import array_slicing
from keras.src.trainers.data_adapters import data_adapter_utils
from keras.src.trainers.epoch_iterator import EpochIterator
from keras.src.trainers.trainer import BaseTrainer
from keras.src.utils import traceback_utils
from keras.src.utils.python_utils import pythonify_logs
from keras_mlx.src import distribution_lib
from keras_mlx.src.ops.core import UnboundedLoopError
from keras_mlx.src.ops.core import convert_to_numpy
from keras_mlx.src.ops.core import convert_to_tensor
from keras_mlx.src.ops.nn import fast_kernel_grads
from keras_mlx.src.random import in_compiled_step
from keras_mlx.src.random import tracing_compiled_step
from keras_mlx.src.variable import tile_shapes


def _replica_group():
    """Return the process group when training distributed, else `None`."""
    dist = distribution()
    if dist is None:
        return None
    if not isinstance(dist, (DataParallel, ModelParallel)):
        raise NotImplementedError(
            "The MLX backend only supports `keras.distribution.DataParallel` "
            "and `keras.distribution.ModelParallel`. "
            f"Received: distribution={dist}"
        )
    num_devices = dist.device_mesh.devices.size
    if num_devices != dist.num_processes:
        raise ValueError(
            "The device mesh must have one device per process. "
            f"Received: num_devices={num_devices}, "
            f"num_processes={dist.num_processes}"
        )
    if dist.num_processes == 1:
        return None
    return mx.distributed.init()


def _combine(value, aggregation, group, dist):
    """Return a metric variable's value combined over the data shards."""
    if aggregation == "only_first_replica":
        return distribution_lib.broadcast(value, group)
    num_shards = dist.num_data_shards
    if num_shards < group.size():
        # Processes that read the same shard hold the same state, so only
        # the first adds it. `where` keeps the graph the same on all.
        first = group.rank() == dist.data_shard_id * group.size() // num_shards
        value = mx.where(first, value, mx.zeros_like(value))
    # Most metric state is a sum over samples. "none" is summed too.
    total = distribution_lib.all_sum(value, group)
    if aggregation == "mean":
        total = total / num_shards
    # The cast makes a bool the OR of the processes.
    return total.astype(value.dtype)


# Optimizers that update each element on its own, so they can update tiles.
_ELEMENTWISE_OPTIMIZERS = (
    optimizers_module.Adadelta,
    optimizers_module.Adagrad,
    optimizers_module.Adam,
    optimizers_module.Adamax,
    optimizers_module.AdamW,
    optimizers_module.Ftrl,
    optimizers_module.Lion,
    optimizers_module.Nadam,
    optimizers_module.RMSprop,
    optimizers_module.ScheduleFreeAdamW,
    optimizers_module.SGD,
)


def _state_values(variables, tiles):
    """Return the values for a step, with sharded ones as tiles if `tiles`."""
    if tiles:
        return [
            v.value if v._shard is None else v._local_value for v in variables
        ]
    values = [v.value for v in variables]
    gathered = [
        value for v, value in zip(variables, values) if v._shard is not None
    ]
    if gathered:
        # Gather now, so every process runs the collectives in this order.
        # The chain token too, or it keeps the last gather alive.
        mx.eval(gathered, distribution_lib._chain)
    return values


def _gather(variables, tiles):
    """Return the whole values of `variables` from the train step's tiles."""
    return [
        value if v._shard is None else v._shard.gather(value)
        for v, value in zip(variables, tiles)
    ]


def _after(values, token):
    """Return the arrays of `values` computed after `token`."""
    # One node per array, since one node with n outputs costs n**2.
    return [
        mx.depends(value, token) if isinstance(value, mx.array) else value
        for value in values
    ]


def _after_chain(outputs, state):
    """Return the step results computed after its last collective.

    mx.compile drops a collective no output uses, and the other processes
    would wait for it. The callers evaluate the outputs, or the state.
    """
    token = distribution_lib._chain
    if token is None:
        return outputs, state
    leaves = tree.flatten(outputs)
    if any(isinstance(leaf, mx.array) for leaf in leaves):
        return tree.pack_sequence_as(outputs, _after(leaves, token)), state
    leaves = _after(tree.flatten(state), token)
    return outputs, tree.pack_sequence_as(state, leaves)


def _float_indices(values):
    """Return the indices of the float arrays of `values`."""
    return [
        i for i, v in enumerate(values) if mx.issubdtype(v.dtype, mx.floating)
    ]


def _to_tiles(variables, values):
    """Return `values` with those of sharded variables cut to this tile."""
    return [
        value if v._shard is None else v._shard.local(value)
        for v, value in zip(variables, values)
    ]


# Arrays layers picked up in a trace, global since layers can be shared.
# Weak values drop dead arrays, so no id is reused.
_TRACE_ARRAYS = weakref.WeakValueDictionary()


def _with_tracing_flag(step):
    # Runs while mx.compile traces the step.
    def traced_step(*args):
        with tracing_compiled_step():
            return step(*args)

    return traced_step


def _data_to_mlx(data):
    return tree.map_structure(convert_to_tensor, data, none_is_leaf=False)


class _State:
    """Step outputs kept for callbacks. Not a dict, the tracker walks those."""

    __slots__ = (
        "trainable_variables",
        "non_trainable_variables",
        "optimizer_variables",
        "metrics_variables",
    )

    def __init__(
        self,
        trainable_variables=None,
        non_trainable_variables=None,
        optimizer_variables=None,
        metrics_variables=None,
    ):
        self.trainable_variables = trainable_variables
        self.non_trainable_variables = non_trainable_variables
        self.optimizer_variables = optimizer_variables
        self.metrics_variables = metrics_variables


class Trainer(BaseTrainer):
    def __init__(self):
        super().__init__()
        self.train_function = None
        self.test_function = None
        self.predict_function = None
        self._state_synced = True
        # The variables sent from process 0, by id. Weak, so a replaced
        # optimizer is neither kept alive nor saved.
        self._broadcast_variables = weakref.WeakValueDictionary()
        # The indices of the non-trainable values the train step averages,
        # the float ones any process assigned in a step.
        self._agreed_assigned = ()
        # The share of processes that assigned each float non-trainable
        # value, which the train step leaves here for `_compile_step()`.
        self._step_shares = None
        self._train_variables = ()

    def _has_sharded_variables(self, optimizer=True):
        """Return whether a model variable, or optimizer one, is sharded."""
        # Not cached, since layers added later can bring sharded variables.
        variables = self.variables
        if optimizer:
            variables = variables + self.optimizer.variables
        return any(v._shard is not None for v in variables)

    def _gather_group(self):
        """Return the process group when a model variable is sharded."""
        # Reads gather in or out of a scope, so `predict()` votes with this.
        if not self._has_sharded_variables(optimizer=False):
            return None
        return mx.distributed.init()

    def state_sync(self):
        if not getattr(self, "_mlx_state", None) or self._state_synced:
            return

        trainable_variables = self._mlx_state.trainable_variables
        non_trainable_variables = self._mlx_state.non_trainable_variables
        optimizer_variables = self._mlx_state.optimizer_variables
        metrics_variables = self._mlx_state.metrics_variables
        # Only the train step has optimizer state, and its state holds tiles.
        tiles = optimizer_variables is not None

        def assign(variable, value):
            if tiles and variable._shard is not None:
                variable._assign_local(value)
            else:
                variable.assign(value)

        if trainable_variables:
            for ref_v, v in zip(self.trainable_variables, trainable_variables):
                assign(ref_v, v)
        if non_trainable_variables:
            for ref_v, v in zip(
                self.non_trainable_variables, non_trainable_variables
            ):
                assign(ref_v, v)
        if optimizer_variables:
            for ref_v, v in zip(self.optimizer.variables, optimizer_variables):
                assign(ref_v, v)
        if metrics_variables:
            for ref_v, v in zip(self.metrics_variables, metrics_variables):
                ref_v.assign(v)
        self._state_synced = True

    def _get_mlx_state(
        self,
        trainable_variables=False,
        non_trainable_variables=False,
        optimizer_variables=False,
        metrics_variables=False,
        purge_model_variables=False,
    ):
        # The train step takes sharded variables as tiles and gathers them
        # itself. The other steps take whole values, gathered here once.
        tiles = optimizer_variables
        state = []
        if trainable_variables:
            state.append(_state_values(self.trainable_variables, tiles))
        if non_trainable_variables:
            state.append(_state_values(self.non_trainable_variables, tiles))
        if optimizer_variables:
            state.append(_state_values(self.optimizer.variables, tiles))
        if metrics_variables:
            state.append([v.value for v in self.metrics_variables])
        if purge_model_variables:
            self._purge_model_variables(
                trainable_variables=trainable_variables,
                non_trainable_variables=non_trainable_variables,
                optimizer_variables=optimizer_variables,
                metric_variables=metrics_variables,
            )
        return tuple(state)

    def _purge_model_variables(
        self,
        trainable_variables=False,
        non_trainable_variables=False,
        optimizer_variables=False,
        metric_variables=False,
    ):
        """Remove all the model variables so they can be garbage collected and
        the memory reclaimed by MLX.

        Very similar to JAX we have a stateless training function and keeping
        an extra reference to the model weights means the memory cannot be
        reclaimed by MLX.

        When finished updating the model variables by training, then we can
        reattach them to the model with `state_sync()`.
        """
        if trainable_variables:
            for v in self.trainable_variables:
                v._value = None
        if non_trainable_variables:
            for v in self.non_trainable_variables:
                v._value = None
        if optimizer_variables:
            for v in self.optimizer.variables:
                v._value = None
        if metric_variables:
            for v in self.metrics_variables:
                v._value = None

    def compute_loss_and_updates(
        self,
        trainable_variables,
        non_trainable_variables,
        metrics_variables,
        x,
        y,
        sample_weight,
        training=False,
        optimizer_variables=None,
    ):
        """Similar to the jax trainer, this method is stateless and is intended
        for use with mx.value_and_grad."""
        kwargs = {}
        if self._call_has_training_arg:
            kwargs["training"] = training
        y_pred, non_trainable_variables, losses = self.stateless_call(
            trainable_variables,
            non_trainable_variables,
            x,
            return_losses=True,
            **kwargs,
        )
        if losses:
            # Make forward pass losses available to compute_loss.
            self._losses_override.clear()
            self._losses_override = losses

        loss, variables = self.stateless_compute_loss(
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
            x=x,
            y=y,
            y_pred=y_pred,
            sample_weight=sample_weight,
            training=training,
        )
        if losses:
            self._losses_override.clear()
        (trainable_variables, non_trainable_variables, metrics_variables) = (
            variables
        )
        unscaled_loss = loss
        if training and self.optimizer is not None:
            # Scale loss with a StatelessScope, to use an update scale variable.
            # `scale_loss` reads only scalars. Sharded slots are tiles here.
            mapping = [
                (ref_v, v)
                for ref_v, v in zip(
                    self.optimizer.variables, optimizer_variables
                )
                if ref_v._shard is None
            ]
            with StatelessScope(state_mapping=mapping):
                loss = self.optimizer.scale_loss(loss)

        return (
            loss,
            unscaled_loss,
            y_pred,
            non_trainable_variables,
            metrics_variables,
        )

    def _update_metrics_variables(
        self, metrics_variables, unscaled_loss, x, y, y_pred, sample_weight
    ):
        with StatelessScope(
            state_mapping=[
                (ref_v, v)
                for ref_v, v in zip(self.metrics_variables, metrics_variables)
            ]
        ) as scope:
            self._loss_tracker.update_state(
                unscaled_loss,
                sample_weight=next(
                    i for i in tree.flatten(x) if i is not None
                ).shape[0],
            )
            logs = self.compute_metrics(x, y, y_pred, sample_weight)

        new_metrics_variables = []
        for ref_v in self.metrics_variables:
            new_v = scope.get_current_value(ref_v)
            if new_v is None:
                new_v = ref_v.value
            new_metrics_variables.append(new_v)
        return logs, new_metrics_variables

    def _average(self, grads, non_trainable_variables, assigned, group):
        """Return the gradients and non-trainable values averaged over `group`.

        Every process must send the same values, so the step averages the
        agreed ones. It also sends which float values this process assigned,
        and `_compile_step()` runs it again when another process assigned
        one that is not agreed yet. Also returns `assigned` with the averaged
        values set.
        """
        floats = _float_indices(non_trainable_variables)
        if not grads and not floats:
            return grads, non_trainable_variables, assigned
        agreed = self._agreed_assigned
        values = list(grads) + [non_trainable_variables[i] for i in agreed]
        if floats:
            values.append(mx.array([float(assigned[i]) for i in floats]))
        averaged = distribution_lib.all_mean(values, group)
        shares = averaged.pop() if floats else mx.zeros((0,))
        # Left on self, since `train_step()` returns only logs and state. A
        # custom one can call this twice, so keep what either call assigned.
        if self._step_shares is not None:
            shares = mx.maximum(self._step_shares, shares)
        self._step_shares = shares
        grads = averaged[: len(grads)]
        non_trainable_variables = list(non_trainable_variables)
        assigned = list(assigned)
        positions = {index: i for i, index in enumerate(floats)}
        for index, mean in zip(agreed, averaged[len(grads) :]):
            # A process that did not assign it sends the value it kept. A
            # mean can round, so a value no process assigned keeps its bits.
            non_trainable_variables[index] = mx.where(
                shares[positions[index]] > 0,
                mean,
                non_trainable_variables[index],
            )
            assigned[index] = True
        return grads, non_trainable_variables, assigned

    def train_step(self, state, data):
        (
            trainable_variables,
            non_trainable_variables,
            optimizer_variables,
            metrics_variables,
        ) = state
        x, y, sample_weight = data_adapter_utils.unpack_x_y_sample_weight(data)
        group = _replica_group()
        assigned = []
        sharded = group is not None and self._has_sharded_variables()
        if sharded:
            # The state holds tiles. The forward pass needs whole values.
            tiles = trainable_variables
            non_trainable_tiles = non_trainable_variables
            trainable_variables = _gather(self.trainable_variables, tiles)
            non_trainable_variables = _gather(
                self.non_trainable_variables, non_trainable_tiles
            )

        def loss_and_updates(trainable, non_trainable, *args, **kwargs):
            outputs = self.compute_loss_and_updates(
                trainable, non_trainable, *args, **kwargs
            )
            _, _, _, new_non_trainable, _ = outputs
            # Unassigned variables, like frozen weights, come back as the
            # input arrays. mx.value_and_grad returns new array objects, so
            # compare them here.
            assigned[:] = [
                new is not old
                for new, old in zip(new_non_trainable, non_trainable)
            ]
            return outputs

        def grad_fn(*args, **kwargs):
            # mlx can't export a custom gradient, so only training uses one.
            with fast_kernel_grads():
                return mx.value_and_grad(loss_and_updates)(*args, **kwargs)

        if trainable_variables:
            (
                (
                    loss,
                    unscaled_loss,
                    y_pred,
                    non_trainable_variables,
                    metrics_variables,
                ),
                grads,
            ) = grad_fn(
                trainable_variables,
                non_trainable_variables,
                metrics_variables,
                x,
                y,
                sample_weight,
                training=True,
                optimizer_variables=optimizer_variables,
            )
            if group is not None:
                # Averages the float state the step assigned too, like the
                # BatchNormalization moving mean, so the replicas stay equal.
                grads, non_trainable_variables, assigned = self._average(
                    grads, non_trainable_variables, assigned, group
                )
            if sharded:
                # The optimizer updates this process's tiles.
                grads = _to_tiles(self.trainable_variables, grads)
                trainable_variables = tiles

            with tile_shapes() if sharded else contextlib.nullcontext():
                (
                    trainable_variables,
                    optimizer_variables,
                ) = self.optimizer.stateless_apply(
                    optimizer_variables, grads, trainable_variables
                )
        else:
            (
                loss,
                unscaled_loss,
                y_pred,
                non_trainable_variables,
                metrics_variables,
            ) = loss_and_updates(
                trainable_variables,
                non_trainable_variables,
                metrics_variables,
                x,
                y,
                sample_weight,
                training=True,
                optimizer_variables=optimizer_variables,
            )
            if group is not None:
                _, non_trainable_variables, assigned = self._average(
                    [], non_trainable_variables, assigned, group
                )

        if sharded:
            # The variables the step did not assign keep their tile.
            new_tiles = _to_tiles(
                self.non_trainable_variables, non_trainable_variables
            )
            non_trainable_variables = [
                new if changed else old
                for new, old, changed in zip(
                    new_tiles, non_trainable_tiles, assigned
                )
            ]

        logs, metrics_variables = self._update_metrics_variables(
            metrics_variables, unscaled_loss, x, y, y_pred, sample_weight
        )

        state = (
            trainable_variables,
            non_trainable_variables,
            optimizer_variables,
            metrics_variables,
        )
        return logs, state

    def test_step(self, state, data):
        (
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
        ) = state
        x, y, sample_weight = data_adapter_utils.unpack_x_y_sample_weight(data)
        (
            loss,
            unscaled_loss,
            y_pred,
            non_trainable_variables,
            metrics_variables,
        ) = self.compute_loss_and_updates(
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
            x,
            y,
            sample_weight,
            training=False,
        )

        logs, metrics_variables = self._update_metrics_variables(
            metrics_variables, unscaled_loss, x, y, y_pred, sample_weight
        )

        state = (
            trainable_variables,
            non_trainable_variables,
            metrics_variables,
        )
        return logs, state

    def predict_step(self, state, data):
        trainable_variables, non_trainable_variables = state
        kwargs = {}
        if self._call_has_training_arg:
            kwargs["training"] = False

        x, _, _ = data_adapter_utils.unpack_x_y_sample_weight(data)
        outputs, non_trainable_variables = self.stateless_call(
            trainable_variables, non_trainable_variables, x, **kwargs
        )
        return outputs, (trainable_variables, non_trainable_variables)

    def get_metrics_result(self):
        group = _replica_group()
        # Building the metrics needs only shapes, so skip the collective.
        if group is None or in_symbolic_scope():
            return super().get_metrics_result()
        dist = distribution()
        values = [
            _combine(v.value, v.aggregation, group, dist)
            for v in self.metrics_variables
        ]
        with StatelessScope(
            state_mapping=list(zip(self.metrics_variables, values))
        ):
            return super().get_metrics_result()

    def _check_sharded_metrics(self):
        # Runs before any collective, so every process raises the same error.
        sharded = [
            v.path for v in self.metrics_variables if v._shard is not None
        ]
        if sharded:
            # A gather would mix the tiles of processes that read other data.
            raise NotImplementedError(
                "Metric variables cannot be sharded on the MLX backend. "
                f"Received: paths={sharded}"
            )

    def _check_sharded_training(self):
        """Raise if the train step cannot update the sharded variables."""
        optimizer = self.optimizer
        step = getattr(self.train_step, "__func__", None)
        if step is not Trainer.train_step:
            # A custom step would get tiles in its state.
            raise NotImplementedError(
                "A custom `train_step` cannot train sharded variables on the "
                "MLX backend. "
                f"Received: train_step={type(self).__name__}.train_step"
            )
        if isinstance(optimizer, optimizers_module.LossScaleOptimizer):
            raise NotImplementedError(
                "Training sharded variables on the MLX backend does not "
                "support `LossScaleOptimizer`, which `compile()` adds under "
                "mixed precision policies such as `mixed_float16`. "
                f"Received: optimizer={type(optimizer).__name__}"
            )
        # The optimizer updates tiles, so it cannot use whole tensors.
        if type(optimizer) not in _ELEMENTWISE_OPTIMIZERS:
            raise NotImplementedError(
                "Training sharded variables on the MLX backend needs a "
                "built-in optimizer that updates each element on its own, "
                "such as `SGD` or `Adam`. "
                f"Received: optimizer={type(optimizer).__name__}"
            )
        # A slot copies the layout of its variable, so only a variable built
        # outside the distribution can have a slot sharded another way.
        if any(v._shard is not None for v in optimizer.variables):
            whole = [
                v.path for v in self.trainable_variables if v._layout is None
            ]
            if whole:
                raise NotImplementedError(
                    "Sharded optimizer variables on the MLX backend need every "
                    "layer built inside the distribution scope, so the "
                    "optimizer variables copy the layouts of the model "
                    f"variables. Received: paths={whole}"
                )

    def _check_sharded_scope(self, method):
        """Raise on every process if sharded variables cannot run `method`.

        Outside a distribution, a train step takes each tile for the whole
        variable, and `evaluate()` cannot keep the processes in step.
        """
        # Only a train step reads the optimizer variables.
        training = method in ("fit", "train_on_batch", "make_train_function")
        if not self._has_sharded_variables(optimizer=training):
            return
        if distribution() is None:
            raise ValueError(
                f"`{method}()` on a model with sharded variables needs a "
                "distribution. Call `keras.distribution.set_distribution()` "
                f"first, or call `{method}()` inside `distribution.scope()`. "
                "Received: distribution=None"
            )
        if training:
            self._check_sharded_training()
            self._check_sharded_options()

    def _build_and_check(self, method, iterator=None, data_batch=None):
        """Build like Keras, then check `method` again if anything built."""
        if not any(self._get_unbuilt_components()):
            return
        self._symbolic_build(iterator=iterator, data_batch=data_batch)
        # The build can add sharded variables.
        self._check_sharded_scope(method)

    def _check_sharded_options(self):
        # Options and constraints can change after the train function is made.
        for option in ("clipnorm", "global_clipnorm"):
            value = getattr(self.optimizer, option)
            if value:
                raise NotImplementedError(
                    f"`{option}` cannot be used when training sharded "
                    "variables on the MLX backend. "
                    f"Received: {option}={value}"
                )
        for v in self.trainable_variables:
            if v._shard is not None and v.constraint is not None:
                raise NotImplementedError(
                    "Constraints on sharded variables are not supported on "
                    f"the MLX backend. Received: path={v.path}, "
                    f"constraint={v.constraint}"
                )

    def _build_on(self, x):
        """Build the model by calling it on the batch `x`."""
        # A process can build a weightless layer alone, so run no collective.
        # Sharded variables read as zeros and gather outside a distribution.
        dist = distribution()
        symbolic = self._has_sharded_variables(optimizer=False) or (
            dist is not None and dist.num_processes > 1
        )
        scope = SymbolicScope if symbolic else contextlib.nullcontext
        with StatelessScope(), scope():
            self(x)

    def _not_broadcast(self, variables):
        """Return the variables of `variables` process 0 has not sent."""
        return [
            v
            for v in variables
            if self._broadcast_variables.get(id(v)) is not v
        ]

    def _broadcast_weights(self, optimizer=False):
        # Start every replica from the weights of process 0. Weights built
        # after an earlier call, or an optimizer's, go out when first seen.
        group = _replica_group()
        if group is None:
            return
        variables = self.trainable_variables + self.non_trainable_variables
        if optimizer:
            # Optimizers such as `ScheduleFreeAdamW` copy the weights when
            # built, so their state goes out too.
            variables += self.optimizer.variables
        variables = self._not_broadcast(variables)
        for v in variables:
            self._broadcast_variables[id(v)] = v
        for v in variables:
            if v._shard is None:
                v.assign(distribution_lib.broadcast(v.value, group))
            elif v._shard.replicas > 1:
                # The gather reads each tile from its first holder, so the
                # other holders of the tile take its values.
                v.assign(v.value)
        # Run the collectives now, while every process is here.
        mx.eval(_state_values(variables, tiles=True))

    def _make_function(self, step_function, concatenate_outputs=False):
        if self.steps_per_execution > 1:
            if concatenate_outputs:

                def concatenate(outputs):
                    return tree.map_structure(
                        lambda *xs: mx.concatenate(xs), *outputs
                    )

                if not self.run_eagerly and self.jit_compile:
                    concatenate = mx.compile(concatenate)

                def iterator_step(state, iterator):
                    data = next(iterator)
                    outputs, state = step_function(state, data)
                    outputs = [outputs]
                    try:
                        for _ in range(self.steps_per_execution - 1):
                            data = next(iterator)
                            _outputs, state = step_function(state, data)
                            outputs.append(_outputs)
                    except StopIteration:
                        pass
                    outputs = concatenate(outputs)
                    return outputs, state

            else:

                def iterator_step(state, iterator):
                    data = next(iterator)
                    outputs, state = step_function(state, data)
                    try:
                        for _ in range(self.steps_per_execution - 1):
                            data = next(iterator)
                            outputs, state = step_function(state, data)
                    except StopIteration:
                        pass
                    return outputs, state

        else:

            def iterator_step(state, iterator):
                return step_function(state, next(iterator))

        return iterator_step

    def _captured_arrays(self):
        # Lazy arrays outside variables, like adapt() state or the constants
        # of a functional graph, look uncaptured to mx.compile.
        captured = {}
        for layer in self._flatten_layers():
            # The arrays can sit inside list or dict attributes.
            values = tree.flatten(vars(layer))
            functions = [v for v in values if isinstance(v, Function)]
            if isinstance(layer, Function):
                functions.append(layer)
            for function in functions:
                # The graph keeps eager tensors passed to its ops.
                for nodes in function._nodes_by_depth.values():
                    for node in nodes:
                        values.extend(node.arguments._flat_arguments)
            for value in values:
                if isinstance(value, mx.array):
                    captured[id(value)] = value
        return captured

    def _eval_captured_arrays(self, captured):
        mx.eval(*(v for k, v in captured.items() if k not in _TRACE_ARRAYS))

    def _record_trace_arrays(self, before):
        # Arrays a layer kept from a trace can be tracers, which mx.eval
        # rejects in later traces.
        for key, value in self._captured_arrays().items():
            if key not in before:
                _TRACE_ARRAYS[key] = value

    def _chained_step(self, step, state, data):
        """Run `step`, then return its last collective and assigned shares."""
        self._step_shares = None
        try:
            outputs, state = _after_chain(*step(state, data))
            shares = self._step_shares
        finally:
            # A trace leaves a tracer here.
            self._step_shares = None
        if shares is None:
            shares = mx.zeros((0,))
        return outputs, state, distribution_lib._chain, shares

    def _mx_compile(self, function):
        # `mx.compile` for a function that runs the layers of the model.
        flagged_function = _with_tracing_flag(function)

        def function_with_evaluated_arrays(*args):
            # Runs on every trace. A later adapt() is seen on the next trace.
            before = self._captured_arrays()
            self._eval_captured_arrays(before)
            try:
                return flagged_function(*args)
            finally:
                self._record_trace_arrays(before)

        compiled = mx.compile(function_with_evaluated_arrays)

        def compiled_function(*args):
            if self.jit_compile:
                try:
                    return compiled(*args)
                except UnboundedLoopError as e:
                    # Every compiled function of the model reads this.
                    self.jit_compile = False
                    warnings.warn(
                        f"{e} The model runs without `mx.compile`. Pass "
                        "`maximum_iterations`, or `jit_compile=False` to "
                        "`compile()`, to silence this warning."
                    )
            return function(*args)

        return compiled_function

    def _compile_step(self, step, averages_state=False):
        def run_step(state, data, *chain):
            if not chain:
                return step(state, data)
            if not in_compiled_step():
                # The same collectives in the same order as the compiled step.
                return self._chained_step(step, state, data)
            # The agreed indices are only part of the cache key.
            token, _ = chain
            with distribution_lib._traced_chain(token):
                return self._chained_step(step, state, data)

        compiled_step = run_step
        if self.jit_compile and not self.run_eagerly:
            compiled_step = self._mx_compile(run_step)

        # Indices of the float non-trainable values the shares cover. New
        # variables make a new train function, so they are found once.
        floats = None

        def chained_step(state, data):
            nonlocal floats
            if _replica_group() is None:
                # Asked per call, since counting the processes would
                # initialize mlx distributed for a local model.
                return compiled_step(state, data)
            # The collectives of the step wait for those before it.
            token = distribution_lib._chain
            if token is None:
                token = mx.array(False)
            while True:
                agreed = self._agreed_assigned if averages_state else ()
                outputs, new_state, token, shares = compiled_step(
                    state, data, token, agreed
                )
                # There is a share for each float value, or none outside a
                # train step. Once all are agreed, no process can add one.
                if shares.size == len(agreed):
                    break
                if floats is None:
                    floats = _float_indices(state[1])
                # Reading the shares alone would split the step into two evals.
                mx.eval(outputs, new_state, shares)
                shares = np.asarray(shares)
                assigned = {floats[i] for i in np.flatnonzero(shares)}
                if assigned <= set(agreed):
                    break
                # A process assigned a value the others did not average. All
                # run the step again, averaging it from then on.
                self._agreed_assigned = tuple(sorted(assigned.union(agreed)))
            distribution_lib._set_chain(token)
            return outputs, new_state

        return chained_step

    def _is_traced_for(self, variables):
        """Return whether the train step was traced for `variables`."""
        previous = self._train_variables
        return len(previous) == len(variables) and all(
            ref() is v for ref, v in zip(previous, variables)
        )

    def _check_same_shards(self, variables, group):
        """Raise unless every process of `group` shards `variables` alike."""
        sharded = [
            (
                i,
                v._shard.tile_shape,
                tuple(v._layout.axes),
                # The mesh decides which process holds which tile.
                tuple(v._layout.device_mesh.axis_names),
                v._layout.device_mesh.devices.tolist(),
            )
            for i, v in enumerate(variables)
            if v._shard is not None
        ]
        digest = zlib.crc32(repr(sharded).encode()) >> 1
        lows, highs = distribution_lib.min_max([digest], group)
        if lows != highs:
            layouts = {variables[i].path: axes for i, _, axes, *_ in sharded}
            raise ValueError(
                "Every process must shard the same variables, so build the "
                "same model on each. "
                f"Received: process_id={distribution_lib.process_id()}, "
                f"layouts={layouts}"
            )

    def make_train_function(self, force=False):
        # Checked on every call, since layers can be added after a step.
        self._check_sharded_metrics()
        self._check_sharded_scope("make_train_function")
        group = _replica_group()
        if group is not None:
            variables = (
                self.trainable_variables
                + self.non_trainable_variables
                + self.optimizer.variables
            )
            # The train step is traced for the sharded variables and the
            # indices of the state it averages, so a change needs a new one.
            if (
                force
                or self.train_function is None
                or not self._is_traced_for(variables)
            ):
                # Weak, so a replaced layer's weights are not kept alive.
                self._train_variables = tuple(map(weakref.ref, variables))
                # Every process makes the same calls, so all vote here,
                # even one that shards nothing.
                self._check_same_shards(variables, group)
                force = True
        self._broadcast_weights(optimizer=True)
        if self.train_function is not None and not force:
            return
        self._agreed_assigned = ()
        train_step = self._compile_step(self.train_step, averages_state=True)

        step_function = self._make_function(train_step)
        self.train_function = step_function

    def make_test_function(self, force=False):
        self._check_sharded_metrics()
        self._broadcast_weights()
        if self.test_function is not None and not force:
            return
        test_step = self._compile_step(self.test_step)

        step_function = self._make_function(test_step)
        self.test_function = step_function

    def make_predict_function(self, force=False):
        self._broadcast_weights()
        if self.predict_function is not None and not force:
            return
        predict_step = self._compile_step(self.predict_step)

        step_function = self._make_function(
            predict_step, concatenate_outputs=True
        )

        self.predict_function = step_function

    @traceback_utils.filter_traceback
    def fit(
        self,
        x=None,
        y=None,
        batch_size=None,
        epochs=1,
        verbose="auto",
        callbacks=None,
        validation_split=0.0,
        validation_data=None,
        shuffle=True,
        class_weight=None,
        sample_weight=None,
        initial_epoch=0,
        steps_per_epoch=None,
        validation_steps=None,
        validation_batch_size=None,
        validation_freq=1,
    ):
        self._assert_compile_called("fit")
        # Possibly cap epochs for debugging runs.
        max_epochs = config.max_epochs()
        if max_epochs and max_epochs < epochs:
            warnings.warn("Limiting epochs to %d" % max_epochs)
            epochs = max_epochs

        # TODO: respect compiled trainable state
        self._eval_epoch_iterator = None
        if validation_split and validation_data is None:
            # Create the validation data using the training data. Only supported
            # for TF/numpy/jax arrays.
            (
                (
                    x,
                    y,
                    sample_weight,
                ),
                validation_data,
            ) = array_slicing.train_validation_split(
                (x, y, sample_weight), validation_split=validation_split
            )

        if validation_data is not None:
            (
                val_x,
                val_y,
                val_sample_weight,
            ) = data_adapter_utils.unpack_x_y_sample_weight(validation_data)

        # Before the iterator, which can take batches from a generator, and
        # the build, since some optimizers read the weights when they build.
        self._check_sharded_scope("fit")
        # Create an iterator that yields batches for one epoch.
        epoch_iterator = MLXEpochIterator(
            x=x,
            y=y,
            sample_weight=sample_weight,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            shuffle=shuffle,
            class_weight=class_weight,
            steps_per_execution=self.steps_per_execution,
        )

        self._build_and_check("fit", iterator=epoch_iterator)
        epoch_iterator.reset()
        # Set after the build, so building runs no collective.
        epoch_iterator.group = _replica_group()

        # Container that configures and calls callbacks.
        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_history=True,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=epochs,
                steps=epoch_iterator.num_batches,
                model=self,
            )

        self.stop_training = False
        self.make_train_function()
        training_logs = {}
        callbacks.on_train_begin()
        initial_epoch = self._initial_epoch or initial_epoch
        training_finished = False
        try:
            for epoch in range(initial_epoch, epochs):
                self.reset_metrics()
                callbacks.on_epoch_begin(epoch)

                self._state_synced = True
                with epoch_iterator.catch_stop_iteration():
                    for begin_step, end_step, data in epoch_iterator:
                        # Callbacks
                        callbacks.on_train_batch_begin(begin_step)
                        # Train step
                        if self._state_synced:
                            # The state may have been synced by a callback.
                            state = self._get_mlx_state(
                                trainable_variables=True,
                                non_trainable_variables=True,
                                optimizer_variables=True,
                                metrics_variables=True,
                                purge_model_variables=True,
                            )
                            # The finally sync restores these if a step raises.
                            self._mlx_state = _State(*state)
                            self._state_synced = False

                        logs, state = self.train_function(state, iter(data))
                        mx.eval(logs, state)
                        (
                            trainable_variables,
                            non_trainable_variables,
                            optimizer_variables,
                            metrics_variables,
                        ) = state

                        # Setting _mlx_state lets callbacks force a state sync
                        # if they need to.
                        self._mlx_state = _State(
                            trainable_variables,
                            non_trainable_variables,
                            optimizer_variables,
                            metrics_variables,
                        )

                        # Callbacks
                        callbacks.on_train_batch_end(end_step, logs)
                        if self.stop_training:
                            epoch_iterator.stop()
                            break
                if epoch_iterator.stopped:
                    self.stop_training = True

                # Reattach state to model variables.
                self.state_sync()

                # Override with model metrics instead of last step logs
                epoch_logs = pythonify_logs(
                    self._get_metrics_result_or_logs(logs)
                )

                # Run validation.
                if validation_data is not None and self._should_eval(
                    epoch, validation_freq
                ):
                    # Create EpochIterator for evaluation and cache it.
                    if getattr(self, "_eval_epoch_iterator", None) is None:
                        self._eval_epoch_iterator = MLXEpochIterator(
                            x=val_x,
                            y=val_y,
                            sample_weight=val_sample_weight,
                            batch_size=validation_batch_size or batch_size,
                            steps_per_execution=self.steps_per_execution,
                            steps_per_epoch=validation_steps,
                            shuffle=False,
                        )
                    val_logs = self.evaluate(
                        x=val_x,
                        y=val_y,
                        sample_weight=val_sample_weight,
                        batch_size=validation_batch_size or batch_size,
                        steps=validation_steps,
                        callbacks=callbacks,
                        return_dict=True,
                        _use_cached_eval_dataset=True,
                    )
                    val_logs = {
                        "val_" + name: val for name, val in val_logs.items()
                    }
                    epoch_logs.update(val_logs)

                callbacks.on_epoch_end(epoch, epoch_logs)
                training_logs = epoch_logs
                # A callback may stop only this process.
                self.stop_training = epoch_iterator.agree_stop(
                    self.stop_training
                )
                if self.stop_training:
                    break

            training_finished = True
        finally:
            # Reattach state and finalize even if an epoch raises.
            self.state_sync()
            if (
                isinstance(self.optimizer, optimizers_module.Optimizer)
                and epochs > 0
            ):
                self.optimizer.finalize_variable_values(self.trainable_weights)
            if getattr(self, "_eval_epoch_iterator", None) is not None:
                del self._eval_epoch_iterator
            if training_finished:
                callbacks.on_train_end(logs=training_logs)
            self._mlx_state = None
        return self.history

    @traceback_utils.filter_traceback
    def evaluate(
        self,
        x=None,
        y=None,
        batch_size=None,
        verbose="auto",
        sample_weight=None,
        steps=None,
        callbacks=None,
        return_dict=False,
        **kwargs,
    ):
        self._assert_compile_called("evaluate")
        # TODO: respect compiled trainable state
        use_cached_eval_dataset = kwargs.pop("_use_cached_eval_dataset", False)
        if kwargs:
            raise ValueError(f"Arguments not recognized: {kwargs}")
        # Before the iterator, which can take batches from a generator.
        self._check_sharded_scope("evaluate")
        if use_cached_eval_dataset:
            epoch_iterator = self._eval_epoch_iterator
            # Clear the last validation's group so the build doesn't vote.
            epoch_iterator.group = None
        else:
            # Create an iterator that yields batches of input/target data.
            epoch_iterator = MLXEpochIterator(
                x=x,
                y=y,
                sample_weight=sample_weight,
                batch_size=batch_size,
                steps_per_epoch=steps,
                shuffle=False,
                steps_per_execution=self.steps_per_execution,
            )

        self._build_and_check("evaluate", iterator=epoch_iterator)
        epoch_iterator.reset()
        # Set after the build, so building runs no collective.
        epoch_iterator.group = _replica_group()

        # Container that configures and calls callbacks.
        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_history=True,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=1,
                steps=epoch_iterator.num_batches,
                model=self,
            )

        self.make_test_function()
        self.stop_evaluating = False
        callbacks.on_test_begin()
        logs = {}
        self.reset_metrics()

        # A callback sync on any process makes all gather the sharded
        # variables again, so each batch votes once more after its count.
        gather_group = None
        if self._has_sharded_variables(optimizer=False):
            gather_group = epoch_iterator.group
        self._state_synced = True
        try:
            with epoch_iterator.catch_stop_iteration():
                for begin_step, end_step, data in epoch_iterator:
                    callbacks.on_test_batch_begin(begin_step)

                    synced = self._state_synced
                    if gather_group is not None:
                        _, highs = distribution_lib.min_max(
                            [synced], gather_group
                        )
                        synced = bool(highs[0])
                    if synced:
                        # The state may have been synced by a callback.
                        self.state_sync()
                        state = self._get_mlx_state(
                            trainable_variables=True,
                            non_trainable_variables=True,
                            metrics_variables=True,
                            purge_model_variables=True,
                        )
                        # The finally sync restores these if a step raises.
                        self._mlx_state = _State(
                            state[0], state[1], metrics_variables=state[2]
                        )
                        self._state_synced = False

                    logs, state = self.test_function(state, iter(data))
                    mx.eval(logs, state)
                    (
                        trainable_variables,
                        non_trainable_variables,
                        metrics_variables,
                    ) = state

                    # Modifying non trainable model state during evaluate()
                    # is unusual but allowed, so it is synced back too.
                    self._mlx_state = _State(
                        trainable_variables,
                        non_trainable_variables,
                        metrics_variables=metrics_variables,
                    )
                    callbacks.on_test_batch_end(end_step, logs)
                    if self.stop_evaluating:
                        epoch_iterator.stop()
                        break
            if epoch_iterator.stopped:
                self.stop_evaluating = True
        finally:
            # Reattach the purged variables even if a step or callback raises.
            self.state_sync()
            self._mlx_state = None
        logs = pythonify_logs(self._get_metrics_result_or_logs(logs))
        callbacks.on_test_end(logs)

        if return_dict:
            return logs
        return self._flatten_metrics_in_order(logs)

    @traceback_utils.filter_traceback
    def predict(
        self, x, batch_size=None, verbose="auto", steps=None, callbacks=None
    ):
        # Create an iterator that yields batches of input data.
        epoch_iterator = MLXEpochIterator(
            x=x,
            batch_size=batch_size,
            steps_per_epoch=steps,
            shuffle=False,
            steps_per_execution=self.steps_per_execution,
        )

        group = _replica_group()
        unbuilt = not all(layer.built for layer in self._flatten_layers())
        first = None
        if unbuilt:
            # Build the model on one batch of data.
            for _, _, data in epoch_iterator:
                first = data[0]
                break
            epoch_iterator.reset()
        # A process with no batch cannot build the model and would miss the
        # broadcast. Weights go out everywhere at once, so all agree on this.
        # Not on every call, since a process can predict alone after that.
        weights = self.trainable_variables + self.non_trainable_variables
        if group is not None and (
            self._not_broadcast(weights) or (unbuilt and not weights)
        ):
            _, highs = distribution_lib.min_max(
                [unbuilt and first is None], group
            )
            if highs[0]:
                raise ValueError(
                    "`predict()` on a model that is not built needs a batch "
                    "on every process to build it. Build the model first, "
                    "for example by calling it on one batch. Received: "
                    f"process_id={distribution_lib.process_id()}, "
                    f"built={not unbuilt}"
                )
        if first is not None:
            x, _, _ = data_adapter_utils.unpack_x_y_sample_weight(first)
            self._build_on(x)

        # Container that configures and calls callbacks.
        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=1,
                steps=epoch_iterator.num_batches,
                model=self,
            )

        def append_to_outputs(batch_outputs, outputs):
            if outputs is None:
                outputs = tree.map_structure(
                    lambda batch_output: [batch_output],
                    batch_outputs,
                )
            else:
                tree.map_structure_up_to(
                    batch_outputs,
                    lambda output, batch_output: output.append(batch_output),
                    outputs,
                    batch_outputs,
                )
            return outputs

        self.make_predict_function()
        self.stop_predicting = False
        callbacks.on_predict_begin()

        def get_state():
            state = self._get_mlx_state(
                trainable_variables=True,
                non_trainable_variables=True,
            )
            self._purge_model_variables(non_trainable_variables=True)
            # The finally sync restores these if a step raises.
            self._mlx_state = _State(non_trainable_variables=state[1])
            self._state_synced = False
            return state

        # The processes gather the sharded variables together, so they vote
        # on each batch, also once out of batches.
        gather_group = self._gather_group()

        def vote(running):
            """Return whether any process runs, and whether any synced."""
            if gather_group is None:
                return running, self._state_synced
            _, highs = distribution_lib.min_max(
                [running, self._state_synced], gather_group
            )
            return [bool(high) for high in highs]

        self._state_synced = True
        outputs = None
        non_trainable_variables = None
        try:
            with epoch_iterator.catch_stop_iteration():
                for begin_step, end_step, data in epoch_iterator:
                    callbacks.on_predict_batch_begin(begin_step)
                    if vote(True)[1]:
                        # The state may have been synced by a callback.
                        self.state_sync()
                        state = get_state()
                    batch_outputs, state = self.predict_function(
                        state, iter(data)
                    )
                    mx.eval(batch_outputs, state)
                    (trainable_variables, non_trainable_variables) = state
                    outputs = append_to_outputs(batch_outputs, outputs)

                    # Modifying non trainable model state during predict() is
                    # unusual but allowed, so it is synced back too.
                    self._mlx_state = _State(
                        non_trainable_variables=non_trainable_variables
                    )
                    callbacks.on_predict_batch_end(
                        end_step, {"outputs": batch_outputs}
                    )
                    if self.stop_predicting:
                        break
            # Out of batches, gather with the processes that still have some.
            while gather_group is not None:
                running, synced = vote(False)
                if not running:
                    break
                if synced:
                    self.state_sync()
                    get_state()
        finally:
            # Reattach the purged variables even if a step or callback raises.
            self.state_sync()
            self._mlx_state = None
        # Every process runs the callbacks, which can gather the variables.
        callbacks.on_predict_end()
        if outputs is None:
            # No outputs to concatenate or to take a structure from.
            if group is None and gather_group is None:
                raise ValueError(
                    "`predict()` needs at least one batch of input. "
                    "Received: num_batches=0"
                )
            raise ValueError(
                "`predict()` needs at least one batch of input on every "
                "process. Received: num_batches=0, "
                f"process_id={distribution_lib.process_id()}"
            )
        # np.concatenate cannot read bfloat16 mx arrays, so convert first.
        outputs = tree.map_structure(convert_to_numpy, outputs)
        return tree.map_structure_up_to(batch_outputs, np.concatenate, outputs)

    def train_on_batch(
        self,
        x,
        y=None,
        sample_weight=None,
        class_weight=None,
        return_dict=False,
    ):
        self._assert_compile_called("train_on_batch")
        if class_weight is not None:
            if sample_weight is not None:
                raise ValueError(
                    "Arguments `sample_weight` and `class_weight` "
                    "cannot be specified at the same time. "
                    f"Received: sample_weight={sample_weight}, "
                    f"class_weight={class_weight}"
                )
            sample_weight = data_adapter_utils.class_weight_to_sample_weights(
                y, class_weight
            )

        def data():
            packed_data = data_adapter_utils.pack_x_y_sample_weight(
                x, y=y, sample_weight=sample_weight
            )
            yield _data_to_mlx(packed_data)

        self._check_sharded_scope("train_on_batch")
        # Maybe build model
        self._build_and_check("train_on_batch", data_batch=next(data()))
        self.make_train_function()
        self.reset_metrics()

        state = self._get_mlx_state(
            trainable_variables=True,
            non_trainable_variables=True,
            optimizer_variables=True,
            metrics_variables=True,
            purge_model_variables=False,
        )
        self._state_synced = False
        logs, state = self.train_function(state, data())
        mx.eval(logs, state)

        # State sync
        (
            trainable_variables,
            non_trainable_variables,
            optimizer_variables,
            metrics_variables,
        ) = state
        self._mlx_state = _State(
            trainable_variables,
            non_trainable_variables,
            optimizer_variables,
            metrics_variables,
        )
        self.state_sync()

        logs = pythonify_logs(logs)
        if return_dict:
            return logs
        return self._flatten_metrics_in_order(logs)

    def test_on_batch(
        self,
        x,
        y=None,
        sample_weight=None,
        return_dict=False,
    ):
        self._assert_compile_called("test_on_batch")

        def data():
            packed_data = data_adapter_utils.pack_x_y_sample_weight(
                x, y=y, sample_weight=sample_weight
            )
            yield _data_to_mlx(packed_data)

        # Maybe build model
        self._symbolic_build(data_batch=next(data()))
        self.make_test_function()
        self.reset_metrics()

        # Test step
        state = self._get_mlx_state(
            trainable_variables=True,
            non_trainable_variables=True,
            metrics_variables=True,
            purge_model_variables=False,
        )
        self._state_synced = False
        logs, state = self.test_function(state, data())
        mx.eval(logs, state)

        # State sync
        trainable_variables, non_trainable_variables, metrics_variables = state
        self._mlx_state = _State(
            trainable_variables,
            non_trainable_variables,
            metrics_variables=metrics_variables,
        )
        self.state_sync()
        # It holds the gathered sharded variables.
        self._mlx_state = None

        logs = pythonify_logs(logs)
        if return_dict:
            return logs
        return self._flatten_metrics_in_order(logs)

    def predict_on_batch(self, x):
        if not all(layer.built for layer in self._flatten_layers()):
            self._build_on(x)
        self.make_predict_function()
        state = self._get_mlx_state(
            trainable_variables=True,
            non_trainable_variables=True,
            metrics_variables=False,
            purge_model_variables=False,
        )
        self._state_synced = False

        x = _data_to_mlx(x)

        def data():
            yield (x,)

        batch_outputs, state = self.predict_function(state, data())
        mx.eval(batch_outputs, state)
        trainable_variables, non_trainable_variables = state
        self._mlx_state = _State(
            non_trainable_variables=non_trainable_variables
        )
        self.state_sync()
        # It holds the gathered sharded variables.
        self._mlx_state = None
        # Copy so the user's numpy array never shares a buffer with mlx.
        batch_outputs = tree.map_structure(convert_to_numpy, batch_outputs)
        return batch_outputs

    def _check_quantize_args(self, mode, compute_dtype):
        super()._check_quantize_args(mode, compute_dtype)
        if mode != "ternary":
            return
        from keras.src.layers import TernaryDense

        # Its quantizer packs `kernel._value`, the local tile when sharded.
        sharded = [
            layer.path
            for layer in self._flatten_layers()
            if isinstance(layer, TernaryDense)
            # An unbuilt layer has no kernel yet.
            and layer.built
            and not layer._is_quantized
            and layer._kernel._shard is not None
        ]
        if sharded:
            raise NotImplementedError(
                "`TernaryDense` layers with a sharded kernel cannot be "
                "quantized on the MLX backend. "
                f"Received: paths={sharded}"
            )


class MLXEpochIterator(EpochIterator):
    """Epoch iterator that keeps the processes of `group` in step.

    With a `group`, the processes agree on each step before running it, so
    none waits alone in a collective when another stops or runs out of data.
    """

    def __init__(
        self,
        x,
        y=None,
        sample_weight=None,
        batch_size=None,
        steps_per_epoch=None,
        shuffle=False,
        class_weight=None,
        steps_per_execution=1,
    ):
        super().__init__(
            x,
            y=y,
            sample_weight=sample_weight,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            shuffle=shuffle,
            class_weight=class_weight,
            steps_per_execution=steps_per_execution,
        )
        self.group = None
        # Set when another process stops the loop.
        self.stopped = False

    def __next__(self):
        if self.group is None:
            return self._next_chunk()
        try:
            begin_step, end_step, data = self._next_chunk()
        except StopIteration:
            data = []
        # Every process sends its batch count, or -1 from stop(), and all
        # run the fewest.
        count = self._vote(len(data))
        self.stopped = count < 0
        if 0 <= count < len(data):
            # Processes that read the same data shard have the same batches.
            num_shards = distribution().num_data_shards
            warnings.warn(
                "This process has more batches than another process and "
                "leaves the extra ones out of training and metrics. Make the "
                "number of batches a multiple of the number of data shards. "
                f"Received: num_data_shards={num_shards}",
                stacklevel=2,
            )
            if count == 0:
                self._end_epoch()
        if count <= 0:
            raise StopIteration
        return begin_step, end_step, data[:count]

    def stop(self):
        """Send this process's stop in place of its next batch count."""
        if self.group is not None:
            self._vote(-1)

    def agree_stop(self, stop):
        """Return whether any process of `group` stops."""
        if self.group is None:
            return stop
        return self._vote(-1 if stop else 0) < 0

    def _vote(self, count):
        """Return the fewest `count` of the processes."""
        count = distribution_lib.all_min(mx.array(count), self.group)
        return count.item()

    def _end_epoch(self):
        # Close the epoch like running out of data, so the next starts fresh.
        self._current_iterator = None
        self.data_adapter.on_epoch_end()

    def _next_chunk(self):
        begin_step, end_step, iterator = next(self._epoch_iterator)
        with self.catch_stop_iteration():
            buffer = next(iterator)
            return (
                begin_step,
                end_step,
                _data_to_mlx(buffer),
            )
        raise StopIteration

    def _get_iterator(self):
        # Yield whole chunks so only an exhausted iterator ends the epoch, the
        # base __next__ also ends it on a short last chunk.
        iterator = iter(self.data_adapter.get_native_iterator())
        while True:
            buffer = list(itertools.islice(iterator, self.steps_per_execution))
            if not buffer:
                return
            yield buffer
