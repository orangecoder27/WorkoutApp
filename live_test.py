# live_test.py

# import os so we can quieten tensorflow's startup messages
import os
# print only errors from tensorflow (this must happen before importing tensorflow)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# import argparse to read options typed in the terminal, and time for the clock
import argparse, time
# import deque, a list that drops old items when it is full
from collections import deque
# import path for file paths
from pathlib import Path
# import cv2 for the webcam and drawing, numpy for arrays
import cv2
import numpy as np
# import mediapipe for the image wrapper
import mediapipe as mp
# import keras to load the trained model
from tensorflow import keras
# reuse the exact pose model setup that was used for training
from extract_keypoints import ensure_model, make_landmarker, TARGET_FPS
# reuse the exact feature code that was used for training
from pose_features import clip_to_windows, WINDOW
# import the label smoothing logic
from decision import LabelSmoother
# import the rep counting logic
from reps import RepTracker
# import the session log
from session import SessionLog

# the project folder
PROJECT_ROOT = Path(__file__).resolve().parent
# where the trained model and scaler are saved
MODEL_DIR = PROJECT_ROOT / "models"
# where finished session reports are saved
SESSION_DIR = PROJECT_ROOT / "sessions"
# run the model once every this many sampled frames (5 frames at 15 fps is about 3 times a second)
PREDICT_EVERY = 5
# how many recent predictions are averaged together
SMOOTH = 5
# below this confidence the model counts as unsure
THRESHOLD = 0.6
# how many seconds of continuous "unsure" it takes to switch the label to rest
HOLD_SECONDS = 3.0
# below this motion level the person counts as resting (calibrated from your live readings)
MOTION_REST = 0.004
# pairs of landmark numbers to join with lines when drawing the skeleton
BONES = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28)]


# define the main function
def main(camera, width, height):
    # make sure the pose model file is downloaded
    ensure_model()
    # load the trained exercise model
    model = keras.models.load_model(MODEL_DIR / "workout_cnn.keras")
    # load the scaling numbers saved during training
    sc = np.load(MODEL_DIR / "scaler.npz")
    # the average and spread of each feature
    mean, std = sc["mean"], sc["std"]
    # the exercise names in the order the model uses
    classes = [str(c) for c in sc["classes"]]
    # open the webcam (the directshow backend is usually faster on windows)
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    # ask for the chosen frame width
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    # ask for the chosen frame height
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # stop with a clear message if the camera could not be opened
    if not cap.isOpened():
        # exit and explain
        raise SystemExit(f"could not open camera {camera}; try --camera 1")
    # the time gap between sampled frames
    step = 1.0 / TARGET_FPS
    # the rolling buffer of the last 30 landmark arrays
    buffer = deque(maxlen=WINDOW)
    # create the label smoother that handles averaging, unsure and rest
    smoother = LabelSmoother(classes, step_seconds=PREDICT_EVERY / TARGET_FPS,
                             threshold=THRESHOLD, smooth=SMOOTH,
                             hold_seconds=HOLD_SECONDS, motion_rest=MOTION_REST)
    # create the rep tracker
    tracker = RepTracker()
    # create the session log that records the workout for the report
    session = SessionLog(step=PREDICT_EVERY / TARGET_FPS)
    # the times of recent sampled frames, used to measure the real sample rate
    sample_times = deque(maxlen=30)
    # what is shown on screen at the start
    label, conf = "warming up", 0.0
    # the latest motion level, shown on screen and logged
    motion = 0.0
    # the latest detected skeleton points (none yet)
    last_pts = None
    # a counter of sampled frames
    n_samples = 0
    # the start time, the time of the next sample, and the last mediapipe timestamp
    t0 = time.time()
    next_sample = t0
    last_ts = -1
    # create the pose detector
    with make_landmarker() as lm:
        # keep going until we quit
        while True:
            # read the next webcam frame
            ok, frame = cap.read()
            # stop if the camera stopped giving frames
            if not ok:
                # leave the loop
                break
            # the current time
            now = time.time()
            # only process the frame if it is time for the next sample
            if now >= next_sample:
                # schedule the next sample (and never fall behind the clock)
                next_sample = max(next_sample + step, now)
                # the frame size in pixels
                h, w = frame.shape[:2]
                # convert from bgr to rgb for mediapipe
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # wrap the frame in a mediapipe image
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # the timestamp in milliseconds, which must always increase
                ts = int((now - t0) * 1000)
                # make sure it really did increase
                if ts <= last_ts:
                    # nudge it forward by one millisecond
                    ts = last_ts + 1
                # remember this timestamp
                last_ts = ts
                # run the pose detector
                res = lm.detect_for_video(mp_img, ts)
                # check whether a person was found
                if res.pose_landmarks:
                    # take the 33 landmarks of the first person
                    pts = res.pose_landmarks[0]
                    # store x and y in pixels (same as training), plus z and visibility
                    arr = np.array([[p.x * w, p.y * h, p.z * w, p.visibility] for p in pts],
                                   dtype=np.float32)
                    # keep the x and y points for drawing
                    last_pts = arr[:, :2]
                # otherwise nobody was found
                else:
                    # fill the frame with nan, as in training
                    arr = np.full((33, 4), np.nan, dtype=np.float32)
                    # nothing to draw
                    last_pts = None
                # add the frame to the rolling buffer
                buffer.append(arr)
                # update the rep count using the current label and this frame's landmarks
                tracker.update(label, arr, now)
                # remember when this sample happened
                sample_times.append(now)
                # count the sample
                n_samples += 1
                # predict once the buffer is full, and only every few samples
                if len(buffer) == WINDOW and n_samples % PREDICT_EVERY == 0:
                    # turn the buffer into feature windows with the training code
                    wins = clip_to_windows(np.stack(buffer))
                    # no windows means too few frames had a person in them
                    if len(wins) == 0:
                        # forget old predictions and the current label
                        smoother.reset()
                        # show that nobody is visible
                        label, conf = "no person", 0.0
                    # otherwise we have a usable window
                    else:
                        # scale the features with the training numbers
                        x = (wins - mean) / std
                        # get the probability of each exercise
                        p = model(x, training=False).numpy()[0]
                        # how much the body moved in this window (the velocity features, columns 26 to 51)
                        motion = float(np.abs(wins[0][:, 26:52]).mean())
                        # let the smoother decide what to show
                        label, conf = smoother.update(p, motion)
                    # record this prediction in the session log
                    session.add(now, label, motion)
            # draw the skeleton on the unflipped frame
            if last_pts is not None:
                # draw each bone as a line
                for a, b in BONES:
                    # line between the two landmarks
                    cv2.line(frame, tuple(last_pts[a].astype(int)), tuple(last_pts[b].astype(int)),
                             (255, 200, 0), 2)
                # draw a dot on each landmark we use
                for j in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                    # small filled circle
                    cv2.circle(frame, tuple(last_pts[j].astype(int)), 4, (0, 255, 255), -1)
            # flip the picture so it looks like a mirror (after detection, so the model never sees it flipped)
            shown = cv2.flip(frame, 1)
            # measure the real sample rate from recent samples
            fps = 0.0
            # we need at least two samples to measure
            if len(sample_times) > 1:
                # samples per second over the recent window
                fps = (len(sample_times) - 1) / (sample_times[-1] - sample_times[0])
            # green when we have a real label, orange while warming up, unsure or nobody is visible
            color = (0, 200, 0) if label in classes else (0, 165, 255)
            # draw the label and confidence
            cv2.putText(shown, f"{label}  {conf:.0%}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            # draw the sample rate (it should stay close to 15)
            cv2.putText(shown, f"sample rate: {fps:.1f} fps (target {TARGET_FPS})", (15, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            # draw the motion level and the rest threshold
            cv2.putText(shown, f"motion: {motion:.4f} (rest gate {MOTION_REST})", (15, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            # the signal value used for counting, or a dash when there is none
            sig = "-" if tracker.signal is None else f"{tracker.signal:.2f}"
            # draw the exercise being counted, its reps, and the signal value
            cv2.putText(shown, f"counting: {tracker.committed or '-'}  reps: {tracker.totals.get(tracker.committed, 0)}   signal: {sig}",
                        (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            # show the window
            cv2.imshow("workout mirror test (press q to quit)", shown)
            # quit when q is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                # leave the loop
                break
    # release the camera
    cap.release()
    # close the window
    cv2.destroyAllWindows()
    # save the session report and show a short summary
    path, report = session.save(SESSION_DIR, tracker.totals)
    # print where the report was saved
    print(f"\nsession saved to {path}")
    # print the total duration
    print(f"duration {report['duration_s']}s")
    # print the time spent on each exercise and on rest
    print("time by label (s):", report.get("time_by_label", {}))


# run this block only when the file is run directly
if __name__ == "__main__":
    # create the argument parser
    ap = argparse.ArgumentParser()
    # which camera to use (0 is usually the built-in webcam)
    ap.add_argument("--camera", type=int, default=0)
    # the frame width to request
    ap.add_argument("--width", type=int, default=640)
    # the frame height to request
    ap.add_argument("--height", type=int, default=480)
    # read what was typed in the terminal
    args = ap.parse_args()
    # run the main function
    main(args.camera, args.width, args.height)