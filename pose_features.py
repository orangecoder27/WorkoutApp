# pose_features.py

# import numpy for the array maths
import numpy as np

# mediapipe landmark numbers for the body parts we use
NOSE = 0
# left and right shoulder
L_SH, R_SH = 11, 12
# left and right elbow
L_EL, R_EL = 13, 14
# left and right wrist
L_WR, R_WR = 15, 16
# left and right hip
L_HIP, R_HIP = 23, 24
# left and right knee
L_KN, R_KN = 25, 26
# left and right ankle
L_AN, R_AN = 27, 28

# the 13 landmarks we keep as position features
KEEP = [NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]

# the joint angles to compute, written as (point a, joint b, point c) with the angle at b
ANGLES = [
    # elbows
    (L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR),
    # shoulders
    (L_EL, L_SH, L_HIP), (R_EL, R_SH, R_HIP),
    # hips
    (L_SH, L_HIP, L_KN), (R_SH, R_HIP, R_KN),
    # knees
    (L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN),
]

# frames per second used everywhere (must match extract_keypoints.py)
FPS = 15
# how many frames go into one window (30 frames = 2 seconds)
WINDOW = 30
# how many frames to move forward between windows
STRIDE = 10
# features per frame: 26 positions + 26 velocities + 8 angles + 1 torso lean
N_FEATURES = len(KEEP) * 2 * 2 + len(ANGLES) + 1


# define a function that fills in frames where no person was detected
def fill_gaps(arr, min_detected=0.7):
    # work on a copy so the original is untouched
    arr = arr.copy()
    # mark which frames have a detected person
    ok = ~np.isnan(arr[:, 0, 0])
    # give up if too few frames were detected
    if ok.mean() < min_detected:
        # signal that this clip is unusable
        return None
    # frame numbers 0, 1, 2, ...
    idx = np.arange(len(arr))
    # loop over each landmark
    for j in range(arr.shape[1]):
        # loop over x, y, z and visibility
        for c in range(arr.shape[2]):
            # interpolate across the missing frames (edges copy the nearest good frame)
            arr[:, j, c] = np.interp(idx, idx[ok], arr[ok, j, c])
    # return the repaired array
    return arr


# define a function that measures the angle at point b, for every frame at once
def angle(a, b, c):
    # vector from b to a
    v1 = a - b
    # vector from b to c
    v2 = c - b
    # cosine of the angle between the two vectors (tiny number avoids dividing by zero)
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    # convert to degrees, clipping to avoid rounding errors
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


# define a function that turns raw landmarks (frames, 33, 4) into features (frames, 61)
def make_features(raw):
    # keep only x and y (pixel coordinates)
    xy = raw[:, :, :2]
    # the midpoint between the hips for every frame
    hip_mid = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    # the midpoint between the shoulders for every frame
    sh_mid = (xy[:, L_SH] + xy[:, R_SH]) / 2
    # torso length for every frame
    torso = np.linalg.norm(sh_mid - hip_mid, axis=-1)
    # one scale value for the whole window (median is robust to glitches)
    scale = np.median(torso) + 1e-6
    # centre everything on the hips and divide by the scale
    norm = (xy - hip_mid[:, None, :]) / scale
    # keep the 13 chosen landmarks and flatten to (frames, 26)
    pos = norm[:, KEEP, :].reshape(len(raw), -1)
    # velocity: change from the previous frame (first frame gets zeros)
    vel = np.vstack([np.zeros((1, pos.shape[1])), np.diff(pos, axis=0)])
    # all joint angles, scaled to roughly 0-1
    ang = np.stack([angle(xy[:, a], xy[:, b], xy[:, c]) for a, b, c in ANGLES], axis=1) / 180.0
    # direction from hips to shoulders
    d = sh_mid - hip_mid
    # torso lean from vertical (image y points down, so upright is negative y)
    lean = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1])) / 180.0
    # join all the parts side by side into one feature table
    return np.concatenate([pos, vel, ang, lean[:, None]], axis=1).astype(np.float32)


# define a function that cuts a clip into fixed-length windows
def make_windows(raw, win=WINDOW, stride=STRIDE):
    # number of frames in the clip
    T = len(raw)
    # drop clips that are far too short
    if T < int(win * 0.6):
        # no windows
        return []
    # if the clip is a bit short, loop it until it fills one window
    if T < win:
        # pad by wrapping around to the start
        raw = np.pad(raw, ((0, win - T), (0, 0), (0, 0)), mode="wrap")
        # update the length
        T = win
    # return every window as a slice of the clip
    return [raw[s:s + win] for s in range(0, T - win + 1, stride)]


# define the main helper: raw clip in, array of feature windows out
def clip_to_windows(raw, win=WINDOW, stride=STRIDE):
    # repair missing detections
    filled = fill_gaps(raw)
    # an empty result with the right shape, for unusable clips
    empty = np.zeros((0, win, N_FEATURES), np.float32)
    # unusable clip
    if filled is None:
        # return nothing
        return empty
    # cut into windows
    wins = make_windows(filled, win, stride)
    # too short to make any window
    if not wins:
        # return nothing
        return empty
    # compute features for each window separately and stack them
    return np.stack([make_features(w) for w in wins])