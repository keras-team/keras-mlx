# keras_mlx.src imports keras, which imports keras_mlx.src back as its
# backend. Importing keras first lets it finish before the plugin loads.
import keras
from keras_mlx.src.version import __version__
