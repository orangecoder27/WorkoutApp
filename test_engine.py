# test_engine.py

# import system tools and file searching
import sys, glob, os
# import numpy
import numpy as np
# import the engine and the frame rate
from engine import Engine, PREDICT_EVERY
from pose_features import FPS

# the argument is either a path to a .npy file or an exercise name like squat
arg = sys.argv[1] if len(sys.argv) > 1 else "squat"
# if it is an exercise name, use the longest clip of that exercise
if not arg.endswith(".npy"):
    # find the clips of that exercise
    files = glob.glob(f"data/keypoints/{arg}/*.npy")
    # take the largest file (the most frames)
    arg = max(files, key=os.path.getsize)
# say which clip is being replayed
print("replaying", arg)
# load the saved landmarks, shaped (frames, 33, 4) at 15 fps
raw = np.load(arg)
# create the engine and a session
engine = Engine()
session = engine.get("test")
# send the clip in batches of 5 frames
for i in range(0, len(raw), PREDICT_EVERY):
    # build the batch as (time, landmarks or none) pairs
    batch = [((i + j) / FPS, None if np.isnan(raw[i + j, 0, 0]) else raw[i + j])
             for j in range(min(PREDICT_EVERY, len(raw) - i))]
    # push the batch and get the current state
    out = session.push(batch)
    # print what the page would see
    print(f"t={i / FPS:5.1f}s  {out['label']:13s} {out['confidence']:4.0%}  counting={out['counting']}  reps={out['reps']}")
# build the final report
rep = engine.finish("test")
# print the total duration and the time spent on each label
print("\nduration:", rep["duration_s"], "s | time by label:", rep.get("time_by_label"))