# train.py

# import os so we can quieten tensorflow's startup messages
import os
# set tensorflow to print only errors (this must happen before importing tensorflow)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# import numpy for arrays
import numpy as np
# import path for file paths
from pathlib import Path
# import tensorflow and keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
# import the feature layout from our feature code
from pose_features import KEEP, ANGLES, N_FEATURES

# the project folder
PROJECT_ROOT = Path(__file__).resolve().parent
# the dataset made by build_dataset.py
DATASET = PROJECT_ROOT / "data" / "dataset.npz"
# where the trained model will be saved
MODEL_DIR = PROJECT_ROOT / "models"
# a fixed seed so results are repeatable
SEED = 0
# classes where all of your own recordings are held out as the test set
OWN_TEST_CLASSES = {"squat", "pushup", "jumping_jack", "lunge", "bicep_curl"}

# set the random seed for numpy, python and tensorflow
keras.utils.set_random_seed(SEED)
# create a random number generator for choosing groups
rng = np.random.default_rng(SEED)

# load the dataset file
d = np.load(DATASET)
# the feature windows, labels, group ids and sources
X, y, groups, sources = d["X"], d["y"], d["groups"], d["sources"]
# the exercise names as plain strings
classes = [str(c) for c in d["classes"]]
# how many classes there are
n_classes = len(classes)

# an array that will say "train", "val" or "test" for every window
split = np.full(len(y), "", dtype="<U5")
# loop over each exercise class
for ci, cname in enumerate(classes):
    # positions of all windows of this class
    idx_c = np.where(y == ci)[0]
    # which of them come from your own recordings
    own_mask = sources[idx_c] == "own"
    # windows from your own recordings
    own_idx = idx_c[own_mask]
    # windows from the public datasets
    pub_idx = idx_c[~own_mask]
    # your own windows for classes with public data go straight to the test set
    if cname in OWN_TEST_CLASSES:
        # mark them as test
        split[own_idx] = "test"
    # split the public windows by group, so a group never appears in two sets
    if len(pub_idx):
        # the list of distinct groups for this class
        g = np.unique(groups[pub_idx])
        # shuffle the groups
        rng.shuffle(g)
        # take about 15% of the groups (at least one) for validation
        n_val = max(1, int(round(len(g) * 0.15)))
        # mark validation windows, and the rest as train
        split[pub_idx] = np.where(np.isin(groups[pub_idx], g[:n_val]), "val", "train")
    # classes with no public data (rest) are split by their own groups
    if cname not in OWN_TEST_CLASSES and len(own_idx):
        # the sorted list of your own groups for this class
        g = np.unique(groups[own_idx])
        # we need at least three groups for train, val and test
        if len(g) < 3:
            # stop with a clear message
            raise SystemExit(f"class '{cname}' has only {len(g)} group(s); it needs at least 3 "
                             "(see the rest groups fix, then re-run manifest.py and build_dataset.py)")
        # how many groups go to test and to validation
        n_hold = max(1, len(g) // 3)
        # the last groups become test
        test_g = g[-n_hold:]
        # the groups just before them become validation
        val_g = g[-2 * n_hold:-n_hold]
        # everything starts as train
        split[own_idx] = "train"
        # mark the validation groups
        split[own_idx[np.isin(groups[own_idx], val_g)]] = "val"
        # mark the test groups
        split[own_idx[np.isin(groups[own_idx], test_g)]] = "test"

# make sure every window got assigned
assert (split != "").all()
# print how many windows each class has in each split
print("windows per class and split:")
# loop over the classes
for ci, cname in enumerate(classes):
    # count windows in train, val and test
    n = [int(np.sum((y == ci) & (split == s))) for s in ("train", "val", "test")]
    # print one line per class
    print(f"  {cname:14s} train {n[0]:5d}   val {n[1]:5d}   test {n[2]:5d}")


# define a function that flips a window left-to-right (a mirror image of the person)
def mirror(A):
    # start with every feature staying in place
    perm = np.arange(N_FEATURES)
    # start with every feature keeping its sign
    sgn = np.ones(N_FEATURES, dtype=np.float32)
    # the number of position features (x and y for each kept landmark)
    pos_len = len(KEEP) * 2
    # the pairs of left and right landmarks, as positions in the KEEP list
    pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
    # loop over positions (offset 0) and velocities (offset pos_len)
    for off in (0, pos_len):
        # loop over each left-right pair
        for a, b in pairs:
            # loop over the x and y entries
            for c in (0, 1):
                # the left landmark takes the right one's values
                perm[off + 2 * a + c] = off + 2 * b + c
                # the right landmark takes the left one's values
                perm[off + 2 * b + c] = off + 2 * a + c
        # loop over every kept landmark
        for i in range(len(KEEP)):
            # flip the sign of the x entry, because left becomes right
            sgn[off + 2 * i] = -1
    # the angle features start after positions and velocities
    ang0 = pos_len * 2
    # swap each left angle with its right angle (elbows, shoulders, hips, knees)
    for k in range(0, len(ANGLES), 2):
        # left angle takes the right one's place
        perm[ang0 + k] = ang0 + k + 1
        # right angle takes the left one's place
        perm[ang0 + k + 1] = ang0 + k
    # apply the swap and the sign flips
    return A[..., perm] * sgn


# pick out the windows for each split
tr, va, te = split == "train", split == "val", split == "test"
# build the training set from the real windows plus mirrored copies
X_tr = np.concatenate([X[tr], mirror(X[tr])])
# the labels are the same for the mirrored copies
y_tr = np.concatenate([y[tr], y[tr]])
# the validation windows and labels
X_va, y_va = X[va], y[va]
# the test windows and labels
X_te, y_te = X[te], y[te]

# compute the average of each feature over the training data
mean = X_tr.mean(axis=(0, 1))
# compute the spread of each feature over the training data
std = X_tr.std(axis=(0, 1)) + 1e-6
# standardise the training data
X_tr = (X_tr - mean) / std
# standardise the validation data using the training numbers
X_va = (X_va - mean) / std
# standardise the test data using the training numbers
X_te = (X_te - mean) / std

# count training windows per class
counts = np.bincount(y_tr, minlength=n_classes)
# give rarer classes a bigger weight so they are not ignored
cw = {i: len(y_tr) / (n_classes * counts[i]) for i in range(n_classes)}

# the model input is 30 frames of 61 features
inputs = keras.Input(shape=(X.shape[1], X.shape[2]))
# add a little random noise while training so the model is less brittle
h = layers.GaussianNoise(0.05)(inputs)
# first convolution: finds short motion patterns across 5 frames
h = layers.Conv1D(64, 5, padding="same", activation="relu")(h)
# keep the numbers well behaved
h = layers.BatchNormalization()(h)
# halve the length in time
h = layers.MaxPooling1D(2)(h)
# second convolution: combines short patterns into longer ones
h = layers.Conv1D(128, 5, padding="same", activation="relu")(h)
# keep the numbers well behaved
h = layers.BatchNormalization()(h)
# halve the length in time again
h = layers.MaxPooling1D(2)(h)
# third convolution: a final pattern layer
h = layers.Conv1D(128, 3, padding="same", activation="relu")(h)
# average over time to get one summary per window
h = layers.GlobalAveragePooling1D()(h)
# randomly switch off units while training to reduce overfitting
h = layers.Dropout(0.4)(h)
# a small decision layer
h = layers.Dense(64, activation="relu")(h)
# the output: one probability per exercise
outputs = layers.Dense(n_classes, activation="softmax")(h)
# assemble the model
model = keras.Model(inputs, outputs)
# choose how the model learns
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# print the model structure
model.summary()

# stop early when validation loss stops improving, and keep the best version
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
# train the model
model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=60, batch_size=64,
          class_weight=cw, callbacks=[stop], verbose=2)


# define a function that prints accuracy, a confusion matrix and recall for one split
def report(name, Xs, ys):
    # skip if there is nothing in this split
    if len(ys) == 0:
        # say so and leave
        print(f"\n{name}: no windows")
        return
    # the predicted class for every window
    pred = model.predict(Xs, verbose=0).argmax(axis=1)
    # the overall accuracy
    acc = float(np.mean(pred == ys))
    # print the headline
    print(f"\n{name}: accuracy {acc:.1%} on {len(ys)} windows")
    # an empty confusion matrix
    cm = np.zeros((n_classes, n_classes), dtype=int)
    # count each (true, predicted) pair
    for t, p in zip(ys, pred):
        # add one to that cell
        cm[t, p] += 1
    # explain how to read the matrix
    print("confusion matrix (rows = true, columns = predicted):")
    # print the column names
    print(" " * 14 + " ".join(f"{c[:6]:>6s}" for c in classes))
    # print one row per true class
    for i, c in enumerate(classes):
        # the class name followed by its counts
        print(f"{c:14s}" + " ".join(f"{cm[i, j]:6d}" for j in range(n_classes)))
    # collect the recall of each class
    recalls = []
    # print a heading
    print("recall per class:")
    # loop over the classes
    for i, c in enumerate(classes):
        # how many windows of this class were in the split
        n = cm[i].sum()
        # only report classes that appear
        if n:
            # the share of this class that was identified correctly
            r = cm[i, i] / n
            # remember it for the average
            recalls.append(r)
            # print it
            print(f"  {c:14s} {r:.1%}  ({n} windows)")
    # the average recall across classes (not skewed by big classes)
    print(f"average recall across classes: {np.mean(recalls):.1%}")


# evaluate on the validation set (public data the model never trained on)
report("validation (held-out public groups)", X_va, y_va)
# evaluate on the test set (your own recordings)
report("test (your own recordings)", X_te, y_te)

# make sure the models folder exists
MODEL_DIR.mkdir(exist_ok=True)
# save the trained model
model.save(MODEL_DIR / "workout_cnn.keras")
# save the scaling numbers and class names, which the live app needs too
np.savez(MODEL_DIR / "scaler.npz", mean=mean, std=std, classes=np.array(classes))
# confirm where everything was saved
print(f"\nsaved model and scaler to {MODEL_DIR}")