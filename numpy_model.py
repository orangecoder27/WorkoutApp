# numpy_model.py

# import numpy, the only dependency
import numpy as np


# a function that applies a 1d convolution with "same" padding to one window
def conv1d_same(x, w, b):
    # the kernel size
    k = w.shape[0]
    # the total padding needed, split between the start and the end like tensorflow does
    left = (k - 1) // 2
    right = (k - 1) - left
    # pad the time axis with zeros
    xp = np.pad(x, ((left, right), (0, 0)))
    # the number of time steps
    t = x.shape[0]
    # indices that gather every sliding window of k steps
    idx = np.arange(t)[:, None] + np.arange(k)[None, :]
    # the windows, shaped (time, kernel, channels)
    win = xp[idx]
    # multiply the windows by the kernel and add the bias
    return np.tensordot(win, w, axes=([1, 2], [0, 1])) + b


# a function that halves the time axis by taking the larger of each pair
def maxpool2(x):
    # the number of complete pairs (an odd leftover step is dropped, like keras does)
    t = x.shape[0] // 2
    # group the steps in pairs and take the maximum of each
    return x[:t * 2].reshape(t, 2, x.shape[1]).max(axis=1)


# the exercise model, running on numpy only
class NumpyModel:
    # load the saved weights
    def __init__(self, path):
        # open the weights file
        z = np.load(path)
        # keep every array in a dictionary, as 32-bit floats
        self.p = {k: z[k].astype(np.float32) for k in z.files}

    # apply batch normalisation (the inference version) with the saved statistics
    def _bn(self, h, i):
        # the arrays for this layer
        p = self.p
        # normalise with the running mean and variance, then scale and shift
        return (h - p[f"bn{i}_m"]) / np.sqrt(p[f"bn{i}_v"] + p[f"bn{i}_eps"]) * p[f"bn{i}_g"] + p[f"bn{i}_b"]

    # take one standardised window shaped (frames, features) and return class probabilities
    def predict(self, x):
        # the arrays
        p = self.p
        # first convolution, relu, batch norm, pool
        h = self._bn(np.maximum(conv1d_same(x, p["conv0_w"], p["conv0_b"]), 0), 0)
        h = maxpool2(h)
        # second convolution, relu, batch norm, pool
        h = self._bn(np.maximum(conv1d_same(h, p["conv1_w"], p["conv1_b"]), 0), 1)
        h = maxpool2(h)
        # third convolution and relu
        h = np.maximum(conv1d_same(h, p["conv2_w"], p["conv2_b"]), 0)
        # average over time to get one summary vector
        h = h.mean(axis=0)
        # the hidden dense layer with relu
        h = np.maximum(h @ p["dense0_w"] + p["dense0_b"], 0)
        # the output layer
        z = h @ p["dense1_w"] + p["dense1_b"]
        # softmax, shifted by the maximum for numerical safety
        e = np.exp(z - z.max())
        # return probabilities that add up to one
        return e / e.sum()