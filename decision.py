# decision.py

# import deque, a list that drops old items when it is full
from collections import deque
# import numpy for averaging
import numpy as np


# a small class that turns raw model outputs into a stable label
class LabelSmoother:
    # set up the smoother with its settings
    def __init__(self, classes, step_seconds, threshold=0.6, smooth=5,
                 hold_seconds=3.0, motion_rest=None, rest_name="rest"):
        # the exercise names in model order
        self.classes = classes
        # seconds between predictions
        self.step = step_seconds
        # minimum confidence needed to trust a prediction
        self.threshold = threshold
        # how long "unsure" must last before it counts as rest
        self.hold = hold_seconds
        # below this motion level the person counts as resting (none switches the rule off)
        self.motion_rest = motion_rest
        # the name used for the resting label
        self.rest_name = rest_name
        # recent probability vectors, which get averaged
        self.history = deque(maxlen=smooth)
        # the label currently shown
        self.current = None
        # seconds spent in "unsure" so far
        self.unsure_time = 0.0

    # forget everything (used when nobody is in view)
    def reset(self):
        # clear the recent predictions
        self.history.clear()
        # clear the current label
        self.current = None
        # restart the unsure timer
        self.unsure_time = 0.0

    # work out the probability of the label being shown
    def _prob(self, avg, label):
        # return that class's averaged probability, or 0 for labels like "unsure"
        return float(avg[self.classes.index(label)]) if label in self.classes else 0.0

    # take one prediction and return (label, probability of that label)
    def update(self, probs, motion=None):
        # add this prediction to the history
        self.history.append(probs)
        # average the recent predictions to reduce flicker
        avg = np.mean(self.history, axis=0)
        # the best class and its confidence
        k = int(avg.argmax())
        conf = float(avg[k])
        # very little movement counts as rest, whatever the model says
        if self.motion_rest is not None and motion is not None and motion < self.motion_rest:
            # show rest
            self.current = self.rest_name
            # restart the unsure timer
            self.unsure_time = 0.0
            # return the label
            return self.current, self._prob(avg, self.current)
        # a confident prediction replaces the current label
        if conf >= self.threshold:
            # show the predicted exercise
            self.current = self.classes[k]
            # restart the unsure timer
            self.unsure_time = 0.0
            # return the label and its confidence
            return self.current, conf
        # otherwise the model is unsure, so count how long this has lasted
        self.unsure_time += self.step
        # unsure for long enough means the person is probably not exercising
        if self.unsure_time >= self.hold:
            # switch to rest
            self.current = self.rest_name
        # short gaps keep the previous label, so transitions do not flicker
        label = self.current or "unsure"
        # return the label and its probability
        return label, self._prob(avg, label)