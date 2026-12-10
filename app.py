# app.py

# import os to read the port setting, and threading for a lock
import os, threading
# import the flask pieces we need
from flask import Flask, jsonify, render_template, request
# import numpy to build landmark arrays
import numpy as np
# import the engine that holds the model and the per-user sessions
from engine import Engine

# create the web app
app = Flask(__name__)
# refuse requests bigger than 256 kb, to protect the small server
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
# load the model and create the shared engine once, at startup
engine = Engine()
# a lock so two requests never change the engine's state at the same moment
lock = threading.Lock()


# the main page
@app.route("/")
def index():
    # send the page to the browser
    return render_template("index.html")


# a tiny page the browser (or a monitor) can call to check the server is awake
@app.route("/healthz")
def healthz():
    # reply with plain text
    return "ok"


# the browser sends a batch of frames here, and gets the current label back
@app.route("/api/predict", methods=["POST"])
def predict():
    # read the json body (or an empty dictionary if it was not valid json)
    data = request.get_json(silent=True) or {}
    # the session id made by the browser, capped in length
    sid = str(data.get("sid", ""))[:64]
    # the list of frames
    frames_in = data.get("frames")
    # reject requests that are missing the id or have a silly number of frames
    if not sid or not isinstance(frames_in, list) or not (0 < len(frames_in) <= 30):
        # tell the browser the request was bad
        return jsonify(error="bad request"), 400
    # the cleaned frames, as (time, landmarks or none) pairs
    frames = []
    # check and convert every frame
    try:
        # loop over the frames
        for f in frames_in:
            # the time of the frame in seconds
            t = float(f["t"])
            # the landmarks, or none if nobody was detected
            lm = f.get("lm")
            # a frame with nobody in it
            if lm is None:
                # keep it as none
                frames.append((t, None))
            # a frame with landmarks
            else:
                # convert to a float array
                arr = np.asarray(lm, dtype=np.float32)
                # it must be 33 landmarks of 4 numbers each, with no nan or infinity
                if arr.shape != (33, 4) or not np.isfinite(arr).all():
                    # treat it as a bad frame
                    raise ValueError("bad landmarks")
                # keep the frame
                frames.append((t, arr))
    # catch anything wrong with the frame data
    except (KeyError, TypeError, ValueError, AttributeError):
        # tell the browser the frames were bad
        return jsonify(error="bad frames"), 400
    # run the engine for this session
    try:
        # only one request at a time may change the engine
        with lock:
            # find (or create) the session and process the frames
            out = engine.get(sid).push(frames)
    # the engine raises this when too many sessions are open
    except RuntimeError:
        # tell the browser the server is full
        return jsonify(error="server busy"), 503
    # send the current label, confidence and reps back
    return jsonify(out)


# the browser calls this when the workout is over, to get the report
@app.route("/api/finish", methods=["POST"])
def finish():
    # read the json body
    data = request.get_json(silent=True) or {}
    # the session id
    sid = str(data.get("sid", ""))[:64]
    # end the session and build its report
    with lock:
        # the report, or none if the session is unknown
        report = engine.finish(sid)
    # the session did not exist (for example the server restarted)
    if report is None:
        # tell the browser
        return jsonify(error="unknown session"), 404
    # send the report back
    return jsonify(report)


# run the development server when this file is run directly
if __name__ == "__main__":
    # use the port from the environment if there is one, otherwise 8000
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8000)), debug=False)