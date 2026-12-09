# check_parity.py

# print only errors from tensorflow
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# import numpy and path
import numpy as np
from pathlib import Path
# import keras to load the original model
from tensorflow import keras
# import the numpy version
from numpy_model import NumpyModel

# the project folder
ROOT = Path(__file__).resolve().parent
# load the original keras model and the numpy copy
keras_model = keras.models.load_model(ROOT / "models" / "workout_cnn.keras")
np_model = NumpyModel(ROOT / "models" / "weights.npz")
# load the scaler saved during training
sc = np.load(ROOT / "models" / "scaler.npz")
# load the dataset windows
X = np.load(ROOT / "data" / "dataset.npz")["X"]
# pick 300 random windows
idx = np.random.default_rng(0).choice(len(X), 300, replace=False)
# standardise them exactly as training did
x = (X[idx] - sc["mean"]) / sc["std"]
# the keras predictions
pk = keras_model.predict(x, verbose=0)
# the numpy predictions, one window at a time
pn = np.stack([np_model.predict(w) for w in x])
# the largest difference between any two probabilities
print(f"max probability difference: {np.abs(pk - pn).max():.2e}")
# how often the two models pick the same class
print(f"same predicted class: {np.mean(pk.argmax(1) == pn.argmax(1)):.1%}")