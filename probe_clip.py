# probe_clip.py

# import system tools, numpy and path
import sys
import numpy as np
from pathlib import Path
# import the feature code and the numpy model
from pose_features import clip_to_windows
from numpy_model import NumpyModel

# the project folder
ROOT = Path(__file__).resolve().parent
# load the model and the scaler
model = NumpyModel(ROOT / "models" / "weights.npz")
sc = np.load(ROOT / "models" / "scaler.npz")
# the exercise names in model order
classes = [str(c) for c in sc["classes"]]
# load the clip given on the command line
raw = np.load(sys.argv[1])
# cut it into windows, one every 5 frames
wins = clip_to_windows(raw, stride=5)
# get the probabilities for every window
probs = np.stack([model.predict(((w - sc["mean"]) / sc["std"]).astype(np.float32)) for w in wins])
# the most likely class in each window
top = probs.argmax(1)
# print how many windows there are
print(f"{len(wins)} windows")
# print, for each class, how often it was the top choice and how often it was above 0.6
for i, c in enumerate(classes):
    # windows where this class came first
    n = int((top == i).sum())
    # windows where it was first and confident
    n6 = int(((top == i) & (probs[:, i] >= 0.6)).sum())
    # print the counts and the average probability
    print(f"  {c:13s} top in {n:3d} windows ({n6:3d} above 0.6)   mean prob {probs[:, i].mean():.2f}")