import contextlib
import math
import threading

import mlx.core as mx

from keras.src.backend import config
from keras.src.backend.common import global_state
from keras.src.backend.common.stateless_scope import get_stateless_scope
from keras.src.backend.common.stateless_scope import in_stateless_scope
from keras.src.random.seed_generator import SeedGenerator
from keras.src.random.seed_generator import draw_seed
from keras.src.random.seed_generator import make_default_seed  # noqa: F401
from keras_mlx.src.ops.core import convert_to_tensor
from keras_mlx.src.ops.core import to_mlx_dtype

# Rejection rounds for the Marsaglia and Tsang gamma sampler. Acceptance
# is worst at alpha = 1, where it is about 0.952 per round, so 24 rounds
# leave a rejection probability near 1e-31.
GAMMA_ROUNDS = 24


# Set per thread while the trainer traces a compiled step.
_TRACING_COMPILED_STEP = "mlx_tracing_compiled_step"

# Only the drawing thread can evaluate the lazy state it assigns, so draws
# take turns. Reentrant, a deferred initializer can draw in a trainer read.
_DRAW_SEED_LOCK = threading.RLock()


def _in_mapping(variable):
    if not in_stateless_scope():
        return False
    return get_stateless_scope().get_current_value(variable) is not None


def _evaluate_seed_state(seed_generator):
    try:
        mx.eval(seed_generator.state._value)
    except ValueError as e:
        # MLX refuses an eval under compile or vmap and has no check for it.
        if "during function transformations" not in str(e):
            raise


def seed_dtype():
    # mlx random seed uses uint32.
    return "uint32"


@contextlib.contextmanager
def tracing_compiled_step():
    previous = global_state.get_global_attribute(_TRACING_COMPILED_STEP)
    global_state.set_global_attribute(_TRACING_COMPILED_STEP, True)
    try:
        yield
    finally:
        global_state.set_global_attribute(_TRACING_COMPILED_STEP, previous)


def in_compiled_step():
    """Return whether the trainer is tracing a compiled step."""
    return bool(global_state.get_global_attribute(_TRACING_COMPILED_STEP))


def mlx_draw_seed(seed):
    if isinstance(seed, mx.array):
        return seed
    if seed is None and in_compiled_step():
        # Unseeded draws would be baked into the compiled step as constants.
        raise ValueError(
            "[MLX RNG] When compiling a function with `mx.compile`, "
            "you should only use seeded random ops, e.g. you should "
            "create a `SeedGenerator` instance, attach it to your "
            "layer/model, and pass the instance as the `seed` argument when "
            "calling random ops. Unseeded random ops would become constant "
            "after compilation. Example:\n\n"
            "```\n"
            "# Make sure to set the seed generator as a layer attribute\n"
            "self.seed_generator = keras.random.SeedGenerator(seed=1337)\n"
            "...\n"
            "out = keras.random.normal(shape=(1,), seed=self.seed_generator)\n"
            "```"
        )
    if not isinstance(seed, SeedGenerator) or _in_mapping(seed.state):
        # Ints, mapped states and the per thread global generator need no lock.
        return draw_seed(seed)
    # A scope reads an unmapped state from the shared variable, so it waits.
    with _DRAW_SEED_LOCK:
        try:
            return draw_seed(seed)
        finally:
            if not in_stateless_scope():
                # Other threads read the state. A scope keeps it in this
                # thread, and the trainer evaluates it after the step.
                _evaluate_seed_state(seed)


def normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = dtype or config.floatx()
    dtype = to_mlx_dtype(dtype)
    seed = mlx_draw_seed(seed)
    return mx.random.normal(
        shape=shape, loc=mean, scale=stddev, dtype=dtype, key=seed
    )


def uniform(shape, minval=0.0, maxval=1.0, dtype=None, seed=None):
    dtype = dtype or config.floatx()
    dtype = to_mlx_dtype(dtype)
    seed = mlx_draw_seed(seed)
    return mx.random.uniform(
        low=minval, high=maxval, shape=shape, dtype=dtype, key=seed
    )


def categorical(logits, num_samples, dtype="int32", seed=None):
    logits = convert_to_tensor(logits)
    seed = mlx_draw_seed(seed)
    output = mx.random.categorical(logits, num_samples=num_samples, key=seed)
    return output.astype(to_mlx_dtype(dtype))


def randint(shape, minval, maxval, dtype="int32", seed=None):
    seed = mlx_draw_seed(seed)
    dtype = to_mlx_dtype(dtype)
    shape = tuple(shape)
    # mx.random.randint skips integers past 2**24, split returns raw bits.
    words = mx.random.split(seed, math.prod(shape)).astype(mx.uint64)
    bits = ((words[:, 0] << 32) | words[:, 1]).reshape(shape)
    # The bounds fit int32 like on jax. Their difference may not.
    low = convert_to_tensor(minval).astype(mx.int64)
    high = convert_to_tensor(maxval).astype(mx.int64)
    # An empty range returns minval.
    span = mx.where(high > low, high - low, 1).astype(mx.uint64)
    offset = mx.remainder(bits, span).astype(mx.int64)
    return (low + offset).astype(dtype)


def truncated_normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = dtype or config.floatx()
    dtype = to_mlx_dtype(dtype)
    seed = mlx_draw_seed(seed)
    sample = mx.random.truncated_normal(
        lower=-2.0, upper=2.0, shape=shape, dtype=dtype, key=seed
    )
    return sample * stddev + mean


def _get_concrete_noise_shape(inputs, noise_shape):
    if noise_shape is None:
        return inputs.shape

    concrete_inputs_shape = inputs.shape
    concrete_noise_shape = []
    for i, value in enumerate(noise_shape):
        concrete_noise_shape.append(
            concrete_inputs_shape[i] if value is None else value
        )
    return concrete_noise_shape


def dropout(inputs, rate, noise_shape=None, seed=None):
    inputs = convert_to_tensor(inputs)
    if rate == 1.0:
        return mx.zeros_like(inputs)
    if rate == 0.0:
        return inputs
    seed = mlx_draw_seed(seed)
    keep_prob = 1.0 - rate
    # The `noise_shape` may contain `None` so we need to convert it
    # into a concrete shape before passing it on to mlx.
    noise_shape = _get_concrete_noise_shape(inputs, noise_shape)
    mask = mx.random.bernoulli(p=keep_prob, shape=noise_shape, key=seed)
    mask = mx.broadcast_to(mask, inputs.shape)
    return mx.where(mask, inputs / keep_prob, mx.zeros_like(inputs))


def shuffle(x, axis=0, seed=None):
    seed = mlx_draw_seed(seed)
    x = convert_to_tensor(x)
    return mx.random.permutation(x, axis=axis, key=seed)


def gamma(shape, alpha, dtype=None, seed=None):
    # Ref: jax.random.gamma, Marsaglia and Tsang method for gamma variables.
    if isinstance(shape, int):
        shape = (shape,)

    dtype = to_mlx_dtype(dtype or config.floatx())

    # The sampler below is elementwise, so broadcast alpha over the lanes and
    # an array alpha costs no more than a scalar one. Flatten a single
    # element first, its rank may exceed the output rank.
    alpha = mx.array(alpha).astype(mx.float32)
    if alpha.size == 1:
        alpha = alpha.reshape(())
    alpha = mx.broadcast_to(alpha, shape)
    # Split the boost key up front. The loop can stop early, so a key taken
    # after it would depend on how many rounds ran.
    key, boost_key = mx.random.split(mlx_draw_seed(seed), 2)

    # Gamma(alpha) = Gamma(alpha + 1) * U ** (1 / alpha) below 1, so sample
    # the boosted shape and correct after. Selected with `where` rather than
    # branched on, so alpha may be traced.
    below_one = alpha < 1.0
    boosted = mx.where(below_one, alpha + 1.0, alpha)

    d = boosted - 1.0 / 3.0
    c = 1.0 / mx.sqrt(9.0 * d)
    done = mx.zeros(shape, dtype=mx.bool_)
    results = mx.zeros(shape, dtype=mx.float32)
    # A fixed round count keeps the rejection loop a static graph instead of
    # a data dependent `while`, which cannot be traced. See GAMMA_ROUNDS.
    for _ in range(GAMMA_ROUNDS):
        key, key_x, key_u = mx.random.split(key, 3)

        x = mx.random.normal(key=key_x, shape=shape)
        u = mx.random.uniform(key=key_u, shape=shape)

        # A non positive v_ would make log(v) undefined, so mask those lanes
        # out and keep a harmless value in them.
        v_ = 1.0 + c * x
        usable = mx.logical_and(v_ > 0.0, mx.logical_not(done))
        v = mx.where(usable, v_, 1.0) ** 3

        # log(u) < 0.5 * x^2 + d * (1 - v + log(v))
        accept = mx.logical_and(
            usable, mx.log(u) < 0.5 * x * x + d * (1.0 - v + mx.log(v))
        )
        results = mx.where(accept, d * v, results)
        done = mx.logical_or(done, accept)

        # Stop once every lane is done. The read also frees intermediates,
        # keeping large shapes under the Metal limit. While tracing it raises
        # ValueError, so all rounds run.
        try:
            if bool(mx.all(done)):
                break
        except ValueError:
            pass

    # d sits near the centre of the boosted distribution, a harmless stand in
    # for the vanishingly rare lanes that never accepted.
    results = mx.where(done, results, d)

    # The correction is a no op once alpha reaches 1, so skip the extra draw
    # when alpha is concrete. While tracing the value cannot be read, so it
    # is built and selected with `where` instead.
    try:
        needs_correction = bool(mx.any(below_one))
    except ValueError:
        needs_correction = True
    if not needs_correction:
        return results.astype(dtype)

    u = mx.random.uniform(key=boost_key, shape=shape)
    correction = mx.where(below_one, u ** (1.0 / alpha), 1.0)
    # A non positive alpha has no gamma distribution. jax, torch and
    # tensorflow return nan there rather than raising, so match them.
    results = mx.where(alpha > 0.0, results * correction, mx.array(mx.nan))
    return results.astype(dtype)


def beta(shape, alpha, beta, dtype=None, seed=None):
    # beta distribution using Gamma(alpha) / (Gamma(alpha) + Gamma(beta))
    dtype = to_mlx_dtype(dtype or config.floatx())

    if isinstance(shape, int):
        shape = (shape,)

    # No range check, reading the values is illegal while tracing and jax,
    # torch and tensorflow do not validate either.
    alpha_arr = mx.array(alpha, dtype=mx.float32)
    beta_arr = mx.array(beta, dtype=mx.float32)

    key = mlx_draw_seed(seed)
    key_x, key_y = mx.random.split(key, 2)
    x = gamma(shape, alpha_arr, dtype=dtype, seed=key_x)
    y = gamma(shape, beta_arr, dtype=dtype, seed=key_y)
    # Both draws can underflow to zero for a small alpha, and 0/0 is nan,
    # which is outside the support. jax and numpy return zero there.
    total = x + y
    nonzero = total > 0
    ratio = x / mx.where(nonzero, total, 1)
    return mx.where(nonzero, ratio, 0).astype(dtype)


def binomial(shape, counts, probabilities, dtype=None, seed=None):
    # Binomial(n, p) distribution by summing n Bernoulli(p) samples
    dtype = to_mlx_dtype(dtype or config.floatx())
    key = mlx_draw_seed(seed)

    if isinstance(shape, int):
        shape = (shape,)

    counts_arr = mx.array(counts, dtype=mx.float32)
    probs_arr = mx.array(probabilities, dtype=mx.float32)

    # One sync for both checks and the largest count.
    bad_counts = mx.any(counts_arr < 0.0)
    bad_probs = mx.any(mx.logical_or(probs_arr < 0.0, probs_arr > 1.0))
    counts_arr = counts_arr.astype(mx.int32)
    max_count = mx.max(counts_arr)
    mx.eval(bad_counts, bad_probs, max_count)
    if bad_counts:
        raise ValueError(
            "Invalid value for argument `counts`. All counts "
            f"must be >= 0, received counts={counts}"
        )
    if bad_probs:
        raise ValueError(
            "Invalid value for argument `probabilities`. "
            "All probabilities must be in [0, 1], received "
            f"probabilities={probabilities}"
        )

    # Draw the largest count for every element and drop the draws past
    # each element's own count.
    max_count = max_count.item()
    draws = mx.random.bernoulli(
        p=probs_arr,
        shape=(max_count,) + tuple(shape),
        key=key,
    )
    trials = mx.arange(max_count).reshape((max_count,) + (1,) * len(shape))
    draws = mx.logical_and(draws, trials < counts_arr)
    return mx.sum(draws, axis=0).astype(dtype)
