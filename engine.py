# engine.py

# import time for the idle clean-up, and deque for the rolling buffer
import time
from collections import deque
# import path and numpy
from pathlib import Path
import numpy as np
# reuse the same feature code as training
from pose_features import clip_to_windows, WINDOW, FPS
# reuse the label smoothing, rep counting and session report code
from decision import LabelSmoother
from reps import RepTracker
from session import SessionLog
# the numpy version of the model
from numpy_model import NumpyModel

# the folder holding the model files
MODEL_DIR = Path(__file__).resolve().parent / "models"
# frames per prediction (the browser sends this many at a time); keep in sync with live_test.py
PREDICT_EVERY = 5
# how many predictions are averaged
SMOOTH = 5
# the confidence needed to trust a prediction
THRESHOLD = 0.6
# seconds of "unsure" before the label becomes rest
HOLD_SECONDS = 3.0
# below this motion level the person counts as resting
MOTION_REST = 0.004
# forget a session after this many seconds without data
IDLE_SECONDS = 600
# refuse new sessions beyond this many, to protect the small free server
MAX_SESSIONS = 20


# one person's workout session
class Session:
    # set up the state for a new session
    def __init__(self, engine):
        # remember the shared engine
        self.e = engine
        # the rolling buffer of recent landmark arrays
        self.buffer = deque(maxlen=WINDOW)
        # the label smoother
        self.smoother = LabelSmoother(engine.classes, step_seconds=PREDICT_EVERY / FPS,
                                      threshold=THRESHOLD, smooth=SMOOTH,
                                      hold_seconds=HOLD_SECONDS, motion_rest=MOTION_REST)
        # the rep tracker
        self.tracker = RepTracker()
        # the session log used for the report
        self.log = SessionLog(step=PREDICT_EVERY / FPS)
        # what is currently shown
        self.label, self.conf, self.motion = "warming up", 0.0, 0.0
        # when data last arrived
        self.last_seen = time.time()

    # take a batch of (time in seconds, landmarks or none) pairs and return the current state
    def push(self, frames):
        # the time of the last frame in the batch
        last_t = 0.0
        # loop over the frames in the batch
        for t, arr in frames:
            # a missing person becomes a frame of nan, as in training
            if arr is None:
                # build the empty frame
                arr = np.full((33, 4), np.nan, dtype=np.float32)
            # add the frame to the rolling buffer
            self.buffer.append(arr)
            # let the rep tracker see the frame, using the current label
            self.tracker.update(self.label, arr, t)
            # remember the time
            last_t = t
        # predict once the buffer is full
        if len(self.buffer) == WINDOW:
            # turn the buffer into feature windows, using the training code
            wins = clip_to_windows(np.stack(self.buffer))
            # no windows means too few frames had a person in them
            if len(wins) == 0:
                # forget old predictions
                self.smoother.reset()
                # show that nobody is visible
                self.label, self.conf = "no person", 0.0
            # otherwise predict
            else:
                # standardise with the training numbers
                x = ((wins[0] - self.e.mean) / self.e.std).astype(np.float32)
                # get the class probabilities
                p = self.e.model.predict(x)
                # how much the body moved in this window (the velocity features)
                self.motion = float(np.abs(wins[0][:, 26:52]).mean())
                # let the smoother decide what to show
                self.label, self.conf = self.smoother.update(p, self.motion)
            # record this prediction for the report
            self.log.add(last_t, self.label, self.motion)
        # return what the page needs to display
        return {"label": self.label, "confidence": round(self.conf, 3),
                "counting": self.tracker.committed, "reps": dict(self.tracker.totals),
                "motion": round(self.motion, 4)}

    # build the final report
    def report(self):
        # the summary has the timeline and the time spent on each exercise and rest
        return self.log.summary(self.tracker.totals)


# the shared engine: one model, many sessions
class Engine:
    # load the model and scaler
    def __init__(self):
        # the numpy model
        self.model = NumpyModel(MODEL_DIR / "weights.npz")
        # the scaling numbers saved during training
        sc = np.load(MODEL_DIR / "scaler.npz")
        # the average and spread of each feature
        self.mean, self.std = sc["mean"], sc["std"]
        # the exercise names in model order
        self.classes = [str(c) for c in sc["classes"]]
        # the active sessions, by id
        self.sessions = {}

    # get a session by id, creating it if needed
    def get(self, sid):
        # the current time
        now = time.time()
        # drop sessions that have been idle too long
        for k in [k for k, s in self.sessions.items() if now - s.last_seen > IDLE_SECONDS]:
            # remove the idle session
            del self.sessions[k]
        # create a new session if this id is new
        if sid not in self.sessions:
            # refuse if the server is full
            if len(self.sessions) >= MAX_SESSIONS:
                # signal that the server is busy
                raise RuntimeError("server busy")
            # create the session
            self.sessions[sid] = Session(self)
        # the session for this id
        s = self.sessions[sid]
        # note that it was just used
        s.last_seen = now
        # return it
        return s

    # end a session and return its report
    def finish(self, sid):
        # remove the session if it exists
        s = self.sessions.pop(sid, None)
        # return its report, or nothing
        return s.report() if s else None