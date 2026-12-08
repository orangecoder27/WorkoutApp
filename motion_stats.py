# motion_stats.py

# import numpy for the maths
import numpy as np
# import path for file paths
from pathlib import Path

# load the dataset made by build_dataset.py
d = np.load(Path(__file__).resolve().parent / "data" / "dataset.npz")
# the windows, labels, sources and class names
X, y, sources, classes = d["X"], d["y"], d["sources"], [str(c) for c in d["classes"]]
# motion per window: the average size of the velocity features (columns 26 to 51)
motion = np.abs(X[:, :, 26:52]).mean(axis=(1, 2))

# loop over your own clips first, then the public ones
for name, mask in (("own", sources == "own"), ("public", sources != "own")):
    # print a heading
    print(f"\n{name} clips: motion at the 10th / 50th / 90th percentile")
    # loop over the classes
    for i, c in enumerate(classes):
        # pick the windows of this class and source group
        m = motion[(y == i) & mask]
        # skip classes with no windows here
        if len(m):
            # print the three percentiles
            print(f"  {c:14s} {np.percentile(m, 10):.4f}  {np.percentile(m, 50):.4f}  {np.percentile(m, 90):.4f}   ({len(m)} windows)")