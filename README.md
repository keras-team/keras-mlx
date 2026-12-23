# Keras MLX: MLX backend for Keras

Keras MLX runs Keras 3 on [MLX](https://github.com/ml-explore/mlx), Apple's
array framework. On a Mac with Apple silicon, models train and run on the GPU
through Metal. On Linux they run on the CPU.

You write the same Keras code as on any other backend and pick MLX with the
`KERAS_BACKEND` environment variable. KerasHub runs on it too, and CI runs the
KerasHub tests listed in
[`keras_hub_tests_whitelist.txt`](https://github.com/keras-team/keras-mlx/blob/main/keras_hub_tests_whitelist.txt).

## Quick links

- [Getting started with Keras](https://keras.io/getting_started/)
- [MLX documentation](https://ml-explore.github.io/mlx/)
- [Compatibility](#compatibility)
- [Known limitations](#known-limitations)

## Quickstart

### Train a model

Choose the backend:

```python
import os

os.environ["KERAS_BACKEND"] = "mlx"
```

Import Keras and other libraries:

```python
import keras
import numpy as np
```

Define a simple model:

```python
model = keras.Sequential(
    [
        keras.Input(shape=(784,)),
        keras.layers.Dense(512, activation="relu"),
        keras.layers.Dense(10),
    ]
)
```

Compile the model:

```python
model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
```

Call `model.fit()` on dummy data:

```python
x = np.random.rand(1024, 784).astype("float32")
y = np.random.randint(0, 10, 1024)
model.fit(x, y, batch_size=128, epochs=2)
```

### Generate text with KerasHub

Install KerasHub:

```shell
pip install keras-hub
```

Load GPT-2 and generate text:

```python
import os

os.environ["KERAS_BACKEND"] = "mlx"

import keras_hub

causal_lm = keras_hub.models.CausalLM.from_preset("gpt2_base_en")
print(causal_lm.generate("The quick brown fox", max_length=30))
```

With KerasHub 0.34 or later, `generate()` compiles the decoding loop with
`mx.compile`. Pass `run_eagerly=True` or `jit_compile=False` to `compile()`
to turn that off.

## Installation

Keras MLX is on PyPI as `keras-mlx`, and as an extra of Keras:

```shell
pip install "keras[mlx]>=3.16"
```

The nightly package depends on the Keras nightly. Install it in a fresh
environment, since a stable `keras` installed later, for example by
`keras-hub`, replaces the nightly one:

```shell
pip install keras-mlx-nightly
```

## Compatibility

The Keras MLX version follows Keras, so each release goes with the Keras
release of the same number.

| Keras MLX | Keras   | MLX             | Python        |
| --------- | ------- | --------------- | ------------- |
| 3.16      | 3.16    | 0.32.5 or later | 3.11 or later |
| nightly   | nightly | 0.32.5 or later | 3.11 or later |

| Platform                                   | Device      | Tested in CI |
| ------------------------------------------ | ----------- | ------------ |
| macOS 15 or later on Apple silicon         | GPU (Metal) | Yes          |
| Linux with glibc 2.39 or later, x86-64     | CPU         | Yes          |
| Linux with glibc 2.39 or later, arm64      | CPU         | No           |

Windows and Intel Macs are not supported.

## Configuring your backend

Set the `KERAS_BACKEND` environment variable:

```shell
export KERAS_BACKEND=mlx
```

Or in Python, before importing Keras:

```python
import os

os.environ["KERAS_BACKEND"] = "mlx"

import keras
```

You can also set `"backend": "mlx"` in `~/.keras/keras.json`.

Set the backend before importing any Keras library. Keras reads it once, on
the first import.

## Known limitations

- 64-bit dtypes are capped to 32 bits on CPU and on Metal, like the JAX
  backend with x64 off, so `int64` gives `int32` and `float64` gives
  `float32`. `convert_to_tensor` raises `OverflowError` for a Python int that
  does not fit the dtype. In ops on integer arrays, a Python int that fits
  neither the array dtype nor int32 raises the same error, and one that fits
  only int32 wraps into the array dtype.
- `float8` dtypes and quantization, sparse tensors and ragged tensors are not
  supported.
- Unseeded random ops raise inside a compiled `fit`, `evaluate` or `predict`,
  as on the JAX backend. Pass a `keras.random.SeedGenerator` as the seed.
- A custom `train_step`, `test_step` or `predict_step` takes `(state, data)`,
  as on the JAX backend.
- `keras.distribution.DataParallel` is supported, with one process per
  device. `ModelParallel` works when every variable layout is replicated, that
  is each axis is `None` or a device mesh axis of size 1.
- Data pipeline workers, such as `PyDataset` workers or a Grain `map`, should
  return NumPy arrays, because MLX only evaluates an array on the thread that
  built it. `image_dataset_from_directory` and similar Keras utilities return
  MLX arrays from their workers with `format="grain"` and can fail, so keep
  the default `format="tf"`.
- The model and data pipeline workers can't share a layer that has state, such
  as a random layer. Create a separate instance for the workers.
- `adapt()` can leave the statistics of a layer such as `Normalization`
  unevaluated. Call the layer once on the main thread before data pipeline
  workers use it, for example `keras.ops.convert_to_numpy(layer(x))`.
- Evaluating MLX arrays in a forked process can hang, so use the `spawn`
  start method with `multiprocessing`.
- `RandomCrop` fails in training mode when the input is larger than the crop,
  because MLX takes only Python ints as slice bounds.

The Keras test suite runs against this backend in CI on Linux and macOS. The
tests it skips, each with its reason, are in
[`excluded_tests.txt`](https://github.com/keras-team/keras-mlx/blob/main/excluded_tests.txt).

## Local development

For development, you need the `keras` repository and the `keras-mlx`
repository checked out locally. That's because the unit tests code is in the
keras repository.

We first check out the main `keras` repository. Then, we install the required
dependencies.

```
gh repo clone keras-team/keras
cd keras
pip install -r requirements-common.txt
cd ..
```

Assuming you have a fork of `keras-mlx`, you will run the following. This also
installs `keras-mlx` locally so that `keras` can find and import the
`keras-mlx` module.

```
gh repo clone <your_github_handle>/keras-mlx
cd keras-mlx
pip install -r requirements.txt
pip install -e .
cd ..
```

Running tests happens from the root of the `keras` repository.

```
cd keras
KERAS_BACKEND=mlx pytest keras --ignore=keras/src/applications
```

## Formatting the code

The code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/), run
through `pre-commit`. The first time you are setting up the repo, please run
`pre-commit install`. Note that this needs to be done only once at the
beginning.

Now, whenever you run `git commit -m "<message>"`, the code is automatically
formatted and linted. If there's any error, the commit will not go through.
Please fix the error (most of the times, the error is fixed automatically by the
formatter/linter) and re-run the following:

```
git add .
git commit -m "<message>"
```

In case you want to run the above manually on all files, you can do the
following:

```
pre-commit run --all-files
```
