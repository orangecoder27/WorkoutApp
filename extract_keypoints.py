# extract_keypoints.py

# import argparse to read options typed in the terminal
import argparse
# import csv to read the manifest and write a log, urllib to download the model file
import csv, urllib.request
# import path for working with file paths
from pathlib import Path
# import cv2 to read video frames and numpy to store the landmarks
import cv2
import numpy as np
# import mediapipe and its pose landmarker classes
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# the project folder is the folder this file sits in
PROJECT_ROOT = Path(__file__).resolve().parent
# where the raw videos live
DATASET_ROOT = Path("C:/Users/Admin/Desktop/workoutvids")
# the manifest made by manifest.py
MANIFEST = PROJECT_ROOT / "data" / "manifest.csv"
# where the extracted keypoint files will be saved
KEYPOINT_DIR = PROJECT_ROOT / "data" / "keypoints"
# a log of what happened to every clip
LOG_PATH = PROJECT_ROOT / "data" / "extraction_log.csv"
# where the pose model file is stored
MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_full.task"
# the download address for the pose model (check the mediapipe pose landmarker docs if this ever fails)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
# every clip is resampled to this many frames per second
TARGET_FPS = 15


# define a function that downloads the pose model the first time
def ensure_model():
    # do nothing if the model file is already there
    if MODEL_PATH.exists():
        # leave the function early
        return
    # create the models folder if needed
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # tell the user the download is starting
    print("downloading pose model (one time only)...")
    # download the model file to the chosen path
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


# define a function that creates a fresh pose detector
def make_landmarker():
    # set up the detector options
    options = vision.PoseLandmarkerOptions(
        # tell it which model file to load
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        # video mode lets it track the person from frame to frame
        running_mode=vision.RunningMode.VIDEO,
        # we only expect one person in the frame
        num_poses=1)
    # build and return the detector
    return vision.PoseLandmarker.create_from_options(options)


# define a function that turns one video into an array of landmarks
def process_clip(video_path):
    # stop with a clear message if the video file does not exist
    if not Path(video_path).exists():
        # raise an error that gets logged
        raise FileNotFoundError(f"video not found: {video_path}")
    # open the video file
    cap = cv2.VideoCapture(str(video_path))
    # read the original frames per second (0 if unknown)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    # stop early if the frame rate is unreadable
    if src_fps <= 0:
        # release the file and report failure
        cap.release()
        # raise an error that gets logged
        raise ValueError("unreadable fps")
    # the time gap between the frames we want to keep
    step = 1.0 / TARGET_FPS
    # the time (in seconds) of the next frame we want to keep
    next_t = 0.0
    # counter for frames read from the video
    i = 0
    # list that will hold one landmark array per kept frame
    out = []
    # create a fresh detector for this clip so tracking starts clean
    with make_landmarker() as lm:
        # keep reading frames until the video ends
        while True:
            # read the next frame
            ok, frame = cap.read()
            # stop when there are no more frames
            if not ok:
                # leave the loop
                break
            # work out the time of this frame in seconds
            t = i / src_fps
            # move the frame counter forward
            i += 1
            # skip this frame if it is earlier than the next one we want
            if t + 1e-6 < next_t:
                # go to the next frame
                continue
            # schedule the next frame we want to keep
            next_t += step
            # get the frame height and width in pixels
            h, w = frame.shape[:2]
            # convert from opencv's bgr colours to rgb, which mediapipe expects
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # wrap the frame in a mediapipe image object
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # make a timestamp in milliseconds that always increases
            ts_ms = int(len(out) * 1000 / TARGET_FPS)
            # run the pose detector on this frame
            res = lm.detect_for_video(mp_img, ts_ms)
            # check whether a person was found
            if res.pose_landmarks:
                # take the 33 landmarks of the first person
                pts = res.pose_landmarks[0]
                # store x and y in pixels (fixes aspect ratio), plus z and visibility
                arr = np.array([[p.x * w, p.y * h, p.z * w, p.visibility] for p in pts],
                               dtype=np.float32)
            # otherwise no person was found
            else:
                # fill the frame with nan so we can spot and repair it later
                arr = np.full((33, 4), np.nan, dtype=np.float32)
            # add this frame to the output list
            out.append(arr)
    # close the video file
    cap.release()
    # stop with an error if no frames were read at all
    if not out:
        # raise an error that gets logged
        raise ValueError("no frames read")
    # stack the frames into one array shaped (frames, 33, 4)
    return np.stack(out)


# define the main function that loops over the manifest
def main(label_filter, limit):
    # make sure the pose model is downloaded
    ensure_model()
    # read every row of the manifest into a list
    with open(MANIFEST, newline="") as fh:
        # use the header row as the column names
        rows = list(csv.DictReader(fh))
    # keep only one exercise if the user asked for that
    if label_filter:
        # filter the rows by label
        rows = [r for r in rows if r["label"] == label_filter]
    # keep only the first few clips if the user asked for a quick test
    if limit:
        # cut the list down to the limit
        rows = rows[:limit]
    # make sure the log file's folder exists
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # remember whether the log already exists so we only write the header once
    new_log = not LOG_PATH.exists()
    # open the log in append mode so reruns add to it
    log_fh = open(LOG_PATH, "a", newline="")
    # create a csv writer for the log
    log = csv.writer(log_fh)
    # write the header row if this is a new log file
    if new_log:
        # write the column names
        log.writerow(["clip_path", "label", "frames", "detected_fraction", "status"])
    # counters for the final summary
    done, skipped, failed, low_detect = 0, 0, 0, []
    # loop over every clip with a running number
    for k, r in enumerate(rows, 1):
        # build a unique output filename from the clip path
        name = r["clip_path"].replace("/", "__").rsplit(".", 1)[0] + ".npy"
        # build the full output path inside a folder named after the label
        out_path = KEYPOINT_DIR / r["label"] / name
        # skip clips that were already processed, so the script can be restarted safely
        if out_path.exists():
            # count it as skipped
            skipped += 1
            # go to the next clip
            continue
        # try to process the clip, and keep going if one fails
        try:
            # extract the landmarks for this clip
            arr = process_clip(DATASET_ROOT / r["clip_path"])
            # make the label folder if it does not exist yet
            out_path.parent.mkdir(parents=True, exist_ok=True)
            # save the array to disk
            np.save(out_path, arr)
            # work out what fraction of frames had a detected person
            det = float(np.mean(~np.isnan(arr[:, 0, 0])))
            # write a success line to the log
            log.writerow([r["clip_path"], r["label"], len(arr), round(det, 3), "ok"])
            # make sure the log is saved even if the script is stopped later
            log_fh.flush()
            # count this clip as done
            done += 1
            # remember clips where detection was poor
            if det < 0.8:
                # add to the low detection list
                low_detect.append(r["clip_path"])
            # print progress
            print(f"[{k}/{len(rows)}] {r['clip_path']} -> {len(arr)} frames, {det:.0%} detected")
        # catch any error for this clip
        except Exception as e:
            # count the failure
            failed += 1
            # write the error to the log
            log.writerow([r["clip_path"], r["label"], 0, 0, f"error: {e}"])
            # make sure the log is saved
            log_fh.flush()
            # print the error
            print(f"[{k}/{len(rows)}] {r['clip_path']} FAILED: {e}")
    # close the log file
    log_fh.close()
    # print the final summary
    print(f"\ndone: {done}, already existed: {skipped}, failed: {failed}")
    # print the clips where the person was missed in more than 20% of frames
    print(f"clips with under 80% detection: {len(low_detect)}")
    # list each of those clips so you can look at them
    for p in low_detect:
        # print one clip path per line
        print("  ", p)


# run this block only when the file is run directly
if __name__ == "__main__":
    # create the argument parser
    ap = argparse.ArgumentParser()
    # optional: only process one exercise, like --label squat
    ap.add_argument("--label", default=None)
    # optional: only process the first n clips, like --limit 5
    ap.add_argument("--limit", type=int, default=None)
    # read what was typed in the terminal
    args = ap.parse_args()
    # run the main function
    main(args.label, args.limit)