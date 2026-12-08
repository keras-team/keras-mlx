# MLX backend implementation for Keras

`keras-mlx` lets Keras run on [MLX](https://github.com/ml-explore/mlx), Apple's
array framework. On a Mac with Apple silicon, models train and run on the GPU
through Metal. On Linux they run on the CPU.

## Installation

`keras-mlx` needs Keras 3.16 or later and Python 3.11 or later. Its version
follows Keras, so `keras-mlx` 3.16 goes with Keras 3.16.

```
pip install "keras[mlx]>=3.16"
```

## Usage

Select the backend with the `KERAS_BACKEND` environment variable before
importing Keras, or set `"backend": "mlx"` in `~/.keras/keras.json`.

```python
import os

os.environ["KERAS_BACKEND"] = "mlx"

import keras
import numpy as np

model = keras.Sequential(
    [
        keras.Input(shape=(784,)),
        keras.layers.Dense(512, activation="relu"),
        keras.layers.Dense(10),
    ]
)
model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
x = np.random.rand(1024, 784).astype("float32")
y = np.random.randint(0, 10, 1024)
model.fit(x, y, batch_size=128, epochs=2)
```

## Limitations

- 64-bit dtypes are capped to 32 bits on CPU and on Metal, like the JAX
  backend with x64 off, so `int64` gives `int32` and `float64` gives
  `float32`. `convert_to_tensor` raises `OverflowError` for a Python int that
  does not fit the dtype. In ops on integer arrays, a Python int outside the
  int32 range raises the same error, and one inside it wraps into the array
  dtype.
- `float8` quantization, sparse tensors and ragged tensors are not supported.
- Unseeded random ops raise inside a compiled `fit`, `evaluate` or `predict`,
  as on the JAX backend. Pass a `keras.random.SeedGenerator` as the seed.
- A custom `train_step` or `test_step` takes `(state, data)`, as on the JAX
  backend.
- `keras.distribution.DataParallel` is supported, with one process per
  device. `ModelParallel` works when every variable layout is replicated, that
  is each axis is `None` or a device mesh axis of size 1.
- Evaluating MLX arrays in a forked process can hang, so use the `spawn`
  start method with `multiprocessing`.

The Keras tests excluded for this backend are listed in
[`excluded_tests.txt`](https://github.com/keras-team/keras-mlx/blob/main/excluded_tests.txt), each with its reason.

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
