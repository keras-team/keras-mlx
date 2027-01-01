"""Hooks that KerasHub looks up on the MLX backend."""

import itertools

import mlx.core as mx

from keras.src import tree
from keras.src.backend.common.stateless_scope import StatelessScope
from keras_mlx.src import distribution_lib
from keras_mlx.src.ops import core
from keras_mlx.src.random import in_compiled_step
from keras_mlx.src.variable import map_tiles


def _new_array(x):
    # `+x` shares the buffer of `x` and keeps its gradient.
    return +x if isinstance(x, mx.array) else x


def _agree_on_integers(model, body):
    """Return `body` with its integer outputs, the tokens, from process 0.

    Machines can round differently, and the processes must stop together.
    """

    def agreeing_body(*loop_vars):
        outputs = body(*loop_vars)
        # Checked here, as the first iteration can build the model.
        if all(v._shard is None for v in model.variables):
            return outputs
        outputs = tree.flatten(outputs)
        indices = [
            i
            for i, x in enumerate(outputs)
            if isinstance(x, mx.array)
            and not mx.issubdtype(x.dtype, mx.inexact)
        ]
        # One collective for all of them.
        flat = [outputs[i].reshape(-1).astype(mx.int32) for i in indices]
        if flat:
            sizes = list(itertools.accumulate(x.size for x in flat))
            flat = distribution_lib.broadcast(
                mx.concatenate(flat), mx.distributed.init()
            )
            for i, part in zip(indices, mx.split(flat, sizes[:-1])):
                x = outputs[i]
                outputs[i] = part.reshape(x.shape).astype(x.dtype)
        return tuple(tree.pack_sequence_as(loop_vars, outputs))

    return agreeing_body


def _shapes(loop_vars):
    # `body` can return Python numbers, which are constants of the trace.
    return [
        (v.shape, v.dtype) if isinstance(v, mx.array) else v
        for v in tree.flatten(loop_vars)
    ]


def _compile_body(model, body):
    # A sampler can be a plain function, with no variables.
    sampler = getattr(model, "sampler", None)
    variables = [*getattr(sampler, "variables", ()), *model.variables]

    variable_ids = {id(v) for v in variables}

    def step(values, loop_vars):
        with (
            map_tiles(variables, values) as mapped,
            StatelessScope(zip(variables, mapped)) as scope,
        ):
            outputs = body(*loop_vars)
        if not scope.state_mapping.keys() <= variable_ids:
            raise ValueError(
                "The loop body of `generate()` assigned a variable that "
                "neither the model nor its sampler lists in `variables`, "
                "such as the seed of a sampler that another sampler calls. "
                "`mx.compile` would drop the new value. Add it to the "
                "`variables` of the sampler, or pass `run_eagerly=True` to "
                "`compile()`."
            )
        # Generation leaves the weights alone, so return only what the
        # body assigns, such as the sampler seed.
        new_values = [scope.get_current_value(v) for v in variables]
        assigned = [
            (i, new_value)
            for i, new_value in enumerate(new_values)
            if new_value is not mapped[i]
        ]
        return assigned, outputs

    compiled = model._mx_compile(step)

    def compiled_body(*loop_vars):
        # `mx.compile` rejects an input that the body also reads from its
        # closure, like a mask passed as a loop variable, so pass new arrays.
        inputs = ([v._step_value for v in variables], loop_vars)
        assigned, outputs = compiled(*tree.map_structure(_new_array, inputs))
        return [(variables[i], value) for i, value in assigned], outputs

    return compiled_body


def make_generate_function(model, generate_step, static_argnames=()):
    """Compiles the body of each outermost `ops.while_loop` in `generate_step`.

    KerasHub compiles the whole `generate_step` with `jax.jit` on the JAX
    backend. Under `mx.compile` a loop with a data dependent `cond` would
    run all of its `maximum_iterations`, so only the loop body is compiled
    here, and the loop still stops at the first end token.

    As with `jax.jit`, the sampler and model variables are inputs of the
    compiled body, the other values it closes over are constants, and
    code that `mx.compile` cannot trace raises an error. The first
    iteration of each loop runs eagerly, so that layers build and the
    arrays the body closes over are evaluated outside the trace. The
    second iteration traces the body, on every call, and so does an
    iteration whose loop variables change shape. As in a compiled
    training step, a body with an inner loop that has a data dependent
    `cond` and no `maximum_iterations` turns compilation off for the
    model with a warning.

    Reading `cond` waits for the device, so once the body is compiled the
    next iteration is queued first, and dropped if the loop stops.

    Args:
        model: The KerasHub task model.
        generate_step: The function to run, such as `model.generate_step`.
        static_argnames: Names of the arguments that are Python values.
            Unused, as every closed over value is a constant of the trace.

    Returns:
        A function with the signature of `generate_step`.
    """

    def wrap_loop(cond, body, maximum_iterations):
        compiled_body = None
        traced_shapes = None
        ahead = None

        def wrapped_cond(*loop_vars):
            nonlocal ahead
            pred = cond(*loop_vars)
            # Tracing can raise, so leave it to an iteration that is kept.
            # Without a maximum, `body` may not be safe to run past the end.
            if (
                maximum_iterations is None
                or not model.jit_compile
                or _shapes(loop_vars) != traced_shapes
            ):
                return pred
            try:
                mx.async_eval(pred, loop_vars)
            except ValueError:
                # Not allowed inside `mx.grad` or `mx.vmap`.
                return pred
            ahead = compiled_body(*loop_vars)
            mx.async_eval(ahead[1])
            return pred

        def wrapped_body(*loop_vars):
            nonlocal compiled_body, traced_shapes, ahead
            if compiled_body is None:
                outputs = body(*loop_vars)
                # After the first iteration, to see the variables it made.
                compiled_body = _compile_body(model, body)
                return outputs
            assigned, outputs = ahead or compiled_body(*loop_vars)
            ahead = None
            for variable, value in assigned:
                variable.assign(value)
            traced_shapes = _shapes(loop_vars)
            return outputs

        return wrapped_cond, wrapped_body

    def generate_function(*args, **kwargs):
        if in_compiled_step():
            # The sampler seed would be a constant of that trace.
            raise ValueError(
                "`generate()` cannot run inside a function compiled with "
                "`mx.compile`, such as the loop body of another "
                "`generate()`. Pass `run_eagerly=True` to `compile()` on "
                "the model whose compiled function calls it."
            )
        eager = model.run_eagerly or not model.jit_compile

        def wrapper(cond, body, maximum_iterations):
            body = _agree_on_integers(model, body)
            if eager:
                return cond, body
            return wrap_loop(cond, body, maximum_iterations)

        with core.wrap_while_loop(wrapper):
            return generate_step(*args, **kwargs)

    return generate_function
