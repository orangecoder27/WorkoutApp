# reps.py

# import deque, a list that drops old items when it is full
from collections import deque
# import numpy for the maths
import numpy as np
# reuse the angle function and landmark numbers from the feature code
from pose_features import (angle, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR,
                           L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN)
# reuse the sample rate from the feature code
from pose_features import FPS

# how many seconds of recent frames are kept for replaying
HISTORY_SECONDS = 8
# how long a different label must persist before we switch to counting that exercise
SWITCH_SECONDS = 1.0
# how long no counted exercise must show before counting stops
STOP_SECONDS = 2.5
# how many seconds of recent frames are replayed into a newly started counter
REPLAY_SECONDS = 6.0

# a small class that counts repetitions of one movement from a single signal
class RepCounter:
    # set up the thresholds
    def __init__(self, enter, exit_, active_high=False, min_interval=0.5, smooth=3):
        # flip the signal if the active phase is a high value, so the logic below always works on "low is active"
        self.flip = -1.0 if active_high else 1.0
        # the level the signal must pass to start a rep
        self.enter = enter * self.flip
        # the level the signal must return past to finish a rep
        self.exit = exit_ * self.flip
        # the shortest time allowed between two reps, in seconds
        self.min_interval = min_interval
        # recent values, averaged to reduce jitter
        self.values = deque(maxlen=smooth)
        # whether we are in the middle of a rep
        self.active = False
        # the time of the last counted rep
        self.last_rep = -1e9

    # forget the current state (used when the exercise changes)
    def reset(self):
        # clear the recent values
        self.values.clear()
        # we are not in the middle of a rep
        self.active = False

    # take one new value and return true if a rep was just completed
    def update(self, value, t):
        # ignore missing values
        if value is None or np.isnan(value):
            # nothing counted
            return False
        # remember the value
        self.values.append(value)
        # average the recent values and apply the flip
        v = float(np.mean(self.values)) * self.flip
        # if we are not in a rep, check whether one has started
        if not self.active:
            # the signal went past the enter level
            if v < self.enter:
                # we are now in a rep
                self.active = True
        # if we are in a rep, check whether it has finished
        elif v > self.exit and t - self.last_rep >= self.min_interval:
            # the rep is complete
            self.active = False
            # remember when it happened
            self.last_rep = t
            # report a counted rep
            return True
        # nothing counted this time
        return False


# the average angle of both knees
def knee_mean(frame):
    # keep only x and y
    xy = frame[:, :2]
    # left knee angle
    l = angle(xy[L_HIP], xy[L_KN], xy[L_AN])
    # right knee angle
    r = angle(xy[R_HIP], xy[R_KN], xy[R_AN])
    # the average of the two
    return (l + r) / 2


# the smaller of the two knee angles (the knee that is bent most)
def knee_min(frame):
    # keep only x and y
    xy = frame[:, :2]
    # left knee angle
    l = angle(xy[L_HIP], xy[L_KN], xy[L_AN])
    # right knee angle
    r = angle(xy[R_HIP], xy[R_KN], xy[R_AN])
    # the smaller of the two
    return min(l, r)


# the smaller of the two elbow angles (the arm that is curled most)
def elbow_min(frame):
    # keep only x and y
    xy = frame[:, :2]
    # left elbow angle
    l = angle(xy[L_SH], xy[L_EL], xy[L_WR])
    # right elbow angle
    r = angle(xy[R_SH], xy[R_EL], xy[R_WR])
    # the smaller of the two
    return min(l, r)


# the elbow angle of whichever arm the camera sees better (for push-ups filmed from the side)
def elbow_best_side(frame):
    # keep only x and y
    xy = frame[:, :2]
    # the visibility scores
    vis = frame[:, 3]
    # how visible the left arm is
    left_vis = vis[[L_SH, L_EL, L_WR]].mean()
    # how visible the right arm is
    right_vis = vis[[R_SH, R_EL, R_WR]].mean()
    # use the left arm if it is at least as visible
    if left_vis >= right_vis:
        # left elbow angle
        return angle(xy[L_SH], xy[L_EL], xy[L_WR])
    # otherwise use the right elbow angle
    return angle(xy[R_SH], xy[R_EL], xy[R_WR])


# how high the wrists are above the shoulders, measured in torso lengths
def wrists_above_shoulders(frame):
    # keep only x and y
    xy = frame[:, :2]
    # the midpoint between the shoulders
    sh = (xy[L_SH] + xy[R_SH]) / 2
    # the midpoint between the hips
    hip = (xy[L_HIP] + xy[R_HIP]) / 2
    # the torso length, used as the unit of measurement
    torso = np.linalg.norm(sh - hip) + 1e-6
    # the average wrist height in the image (y grows downwards)
    wrist_y = (xy[L_WR][1] + xy[R_WR][1]) / 2
    # positive when the wrists are above the shoulders
    return (sh[1] - wrist_y) / torso


# the settings for each exercise: (signal function, enter level, exit level, active when high)
CONFIG = {
    "squat": (knee_mean, 110, 155, False),
    "lunge": (knee_min, 115, 155, False),
    "pushup": (elbow_best_side, 100, 150, False),
    "bicep_curl": (elbow_min, 70, 130, False),
    "jumping_jack": (wrists_above_shoulders, 0.6, 0.0, True),
}


# a class that keeps a rep counter for every exercise and a running total
class RepTracker:
    # set up the counters and totals
    def __init__(self):
        # one counter per exercise
        self.counters = {name: RepCounter(e, x, ah) for name, (fn, e, x, ah) in CONFIG.items()}
        # the number of reps counted so far for each exercise
        self.totals = {name: 0 for name in CONFIG}
        # the exercise currently being counted (none when idle)
        self.committed = None
        # an exercise the label has switched to, waiting to be confirmed
        self.candidate = None
        # when the candidate first appeared
        self.candidate_since = 0.0
        # when the label was last the exercise being counted
        self.last_active = -1e9
        # recent frames kept as (time, landmarks) pairs
        self.history = deque(maxlen=int(HISTORY_SECONDS * FPS))
        # the latest signal value, for showing on screen while calibrating
        self.signal = None

    # feed one frame to one exercise's counter and return the signal value
    def _feed(self, name, frame, t):
        # skip frames where nobody was detected
        if np.isnan(frame[:, :2]).any():
            # no signal for this frame
            return None
        # compute the signal for this exercise
        sig = CONFIG[name][0](frame)
        # count a rep if one was just completed
        if self.counters[name].update(sig, t):
            # add it to the total
            self.totals[name] += 1
        # return the signal value
        return sig

    # take the current label and the latest landmarks, at time t in seconds
    def update(self, label, frame, t):
        # remember this frame so it can be replayed later
        self.history.append((t, frame))
        # nothing to show yet
        self.signal = None
        # the label is an exercise we know how to count
        if label in CONFIG:
            # it is the exercise we are already counting
            if label == self.committed:
                # nothing is waiting to be confirmed
                self.candidate = None
                # note that the exercise is still showing
                self.last_active = t
            # it is a different exercise from the one being counted
            else:
                # a new candidate appeared, so start timing it
                if label != self.candidate:
                    # remember the candidate
                    self.candidate = label
                    # remember when it first appeared
                    self.candidate_since = t
                # the candidate has lasted long enough, so switch to it
                if t - self.candidate_since >= SWITCH_SECONDS:
                    # start counting the new exercise
                    self.committed = label
                    # nothing is waiting any more
                    self.candidate = None
                    # note that the exercise is showing
                    self.last_active = t
                    # start its counter from a clean state
                    self.counters[label].reset()
                    # replay the recent past, so reps during the label lag still count
                    for ft, ff in list(self.history):
                        # use only recent frames, and not the current one (it is fed below)
                        if ft < t and t - ft <= REPLAY_SECONDS:
                            # feed the old frame to the new counter
                            self._feed(label, ff, ft)
        # the label is rest, unsure, no person, and so on
        else:
            # nothing is waiting to be confirmed
            self.candidate = None
            # stop counting once no exercise has shown for a while
            if self.committed and t - self.last_active >= STOP_SECONDS:
                # clear the counter's state
                self.counters[self.committed].reset()
                # we are idle now
                self.committed = None
        # keep counting the exercise we are committed to
        if self.committed:
            # feed the current frame and keep the signal for the display
            self.signal = self._feed(self.committed, frame, t)