# build_dataset.py

# import csv to read the manifest, random to sample windows
import csv, random
# import numpy for arrays
import numpy as np
# import path for file paths
from pathlib import Path
# import our feature code
from pose_features import clip_to_windows

# the project folder
PROJECT_ROOT = Path(__file__).resolve().parent
# the manifest file
MANIFEST = PROJECT_ROOT / "data" / "manifest.csv"
# where the extracted keypoints are
KEYPOINT_DIR = PROJECT_ROOT / "data" / "keypoints"
# where the finished dataset will be saved
OUT_PATH = PROJECT_ROOT / "data" / "dataset.npz"
# the most windows we keep from any single clip
MAX_WINDOWS_PER_CLIP = 20

# make the random sampling repeatable
random.seed(0)
# read the manifest rows
with open(MANIFEST, newline="") as fh:
    # each row becomes a dictionary
    rows = list(csv.DictReader(fh))

# the sorted list of exercise names, so class numbers are stable
classes = sorted({r["label"] for r in rows})
# map each exercise name to a number
class_to_id = {c: i for i, c in enumerate(classes)}

# lists that will collect the windows and their information
X, y, groups, sources, clips = [], [], [], [], []
# counters for clips we could not use
missing, dropped = 0, 0

# loop over every clip in the manifest
for r in rows:
    # rebuild the keypoint filename (must match extract_keypoints.py)
    name = r["clip_path"].replace("/", "__").rsplit(".", 1)[0] + ".npy"
    # full path to the keypoint file
    p = KEYPOINT_DIR / r["label"] / name
    # skip clips that have not been extracted yet
    if not p.exists():
        # count it as missing
        missing += 1
        # next clip
        continue
    # load the raw landmarks and turn them into feature windows
    wins = clip_to_windows(np.load(p))
    # skip clips that gave no windows
    if len(wins) == 0:
        # count it as dropped
        dropped += 1
        # next clip
        continue
    # if the clip gave too many windows, keep a random sample of them
    if len(wins) > MAX_WINDOWS_PER_CLIP:
        # choose which windows to keep, in order
        keep = sorted(random.sample(range(len(wins)), MAX_WINDOWS_PER_CLIP))
        # apply the choice
        wins = wins[keep]
    # store the windows
    X.append(wins)
    # store one label number per window
    y += [class_to_id[r["label"]]] * len(wins)
    # store the person/session group per window (used for splitting)
    groups += [r["group_id"]] * len(wins)
    # store the data source per window
    sources += [r["source"]] * len(wins)
    # store the original clip path per window
    clips += [r["clip_path"]] * len(wins)

# join all windows into one big array
X = np.concatenate(X)
# save everything in one compressed file
np.savez_compressed(OUT_PATH, X=X, y=np.array(y), groups=np.array(groups),
                    sources=np.array(sources), clips=np.array(clips), classes=np.array(classes))

# print a summary
print(f"windows: {X.shape}  (windows, frames, features)")
# print how many clips were unusable
print(f"clips missing keypoints: {missing}, clips with no usable windows: {dropped}")
# print windows per exercise
print("\nwindows per class:")
# loop over the classes
for c in classes:
    # count windows with this label
    print(f"  {c:14s} {int(np.sum(np.array(y) == class_to_id[c]))}")
# print windows per source
print("\nwindows per source:")
# loop over each distinct source
for s in sorted(set(sources)):
    # count windows from this source
    print(f"  {s:14s} {int(np.sum(np.array(sources) == s))}")