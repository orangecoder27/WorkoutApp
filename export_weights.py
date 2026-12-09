# export_weights.py

# print only errors from tensorflow
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# import numpy to save the weights and path for file paths
import numpy as np
from pathlib import Path
# import keras to load the trained model
from tensorflow import keras

# the folder holding the trained model
MODEL_DIR = Path(__file__).resolve().parent / "models"
# load the trained model
model = keras.models.load_model(MODEL_DIR / "workout_cnn.keras")
# collect the layers of each type, in order
convs = [l for l in model.layers if isinstance(l, keras.layers.Conv1D)]
bns = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
denses = [l for l in model.layers if isinstance(l, keras.layers.Dense)]
# stop loudly if the architecture is not the one numpy_model.py expects
assert len(convs) == 3 and len(bns) == 2 and len(denses) == 2, "model layout changed; update numpy_model.py"

# a dictionary that will hold every array to save
out = {}
# save each convolution's kernel and bias
for i, l in enumerate(convs):
    # get the two weight arrays
    w, b = l.get_weights()
    # store them under clear names
    out[f"conv{i}_w"], out[f"conv{i}_b"] = w, b
# save each batch normalisation's four arrays and its epsilon
for i, l in enumerate(bns):
    # scale, shift, running mean and running variance
    g, b, m, v = l.get_weights()
    # store them under clear names
    out[f"bn{i}_g"], out[f"bn{i}_b"], out[f"bn{i}_m"], out[f"bn{i}_v"] = g, b, m, v
    # store the small constant used for numerical safety
    out[f"bn{i}_eps"] = np.float32(l.epsilon)
# save each dense layer's weights and bias
for i, l in enumerate(denses):
    # get the two weight arrays
    w, b = l.get_weights()
    # store them under clear names
    out[f"dense{i}_w"], out[f"dense{i}_b"] = w, b
# write everything to one small file
np.savez(MODEL_DIR / "weights.npz", **out)
# confirm what was saved
print("saved", MODEL_DIR / "weights.npz", f"({sum(a.size for a in out.values())} numbers)")