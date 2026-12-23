"""Hooks that KerasHub looks up on the MLX backend."""

import mlx.core as mx

from keras.src import tree
from keras.src.backend.common.stateless_scope import StatelessScope
from keras_mlx.src.ops import core
from keras_mlx.src.random import in_compiled_step


def _new_array(x):
    # `+x` shares the buffer of `x` and keeps its gradient.
    return +x if isinstance(x, mx.array) else x


def _compile_body(model, body):
    # A sampler can be a plain function, with no variables.
    sampler = getattr(model, "sampler", None)
    variables = [*getattr(sampler, "variables", ()), *model.variables]

    variable_ids = {id(v) for v in variables}

    def step(values, loop_vars):
        with StatelessScope(zip(variables, values)) as scope:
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
            if new_value is not values[i]
        ]
        return assigned, outputs

    compiled = model._mx_compile(step)

    def compiled_body(*loop_vars):
        # `mx.compile` rejects an input that the body also reads from its
        # closure, like a mask passed as a loop variable, so pass new arrays.
        inputs = ([v.value for v in variables], loop_vars)
        assigned, outputs = compiled(*tree.map_structure(_new_array, inputs))
        for i, value in assigned:
            variables[i].assign(value)
        return outputs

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

    Args:
        model: The KerasHub task model.
        generate_step: The function to run, such as `model.generate_step`.
        static_argnames: Names of the arguments that are Python values.
            Unused, as every closed over value is a constant of the trace.

    Returns:
        A function with the signature of `generate_step`.
    """

    def wrap_body(body):
        compiled_body = None

        def wrapped_body(*loop_vars):
            nonlocal compiled_body
            if compiled_body is None:
                outputs = body(*loop_vars)
                # After the first iteration, to see the variables it made.
                compiled_body = _compile_body(model, body)
                return outputs
            return compiled_body(*loop_vars)

        return wrapped_body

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
        # `None` clears the wrapper of a model that calls this one.
        with core.wrap_while_loop_body(None if eager else wrap_body):
            return generate_step(*args, **kwargs)

    return generate_function
