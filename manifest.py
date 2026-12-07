# ml/build_manifest.py

# import argparse so we can read options typed in the terminal
import argparse
# import csv to write the manifest file, re for pattern matching, cv2 to read video info
import csv, re, cv2
# import counter to count things easily (clips per label, skipped files)
from collections import Counter
# import path for working with file and folder paths in a clean way
from pathlib import Path

# find the project folder: this file's folder, then one level up
PROJECT_ROOT = Path(__file__).resolve().parent
# default location of the videos: the workout-videos folder on the desktop
DEFAULT_DATASET = Path.home() / "Desktop" / "workoutvids"
# the video file types we are willing to read
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


# define a function that turns a folder name into one of our labels
def label_for(folder_name):
    # lowercase the name and strip everything except letters, so "Push-Ups" becomes "pushups"
    k = re.sub(r"[^a-z]", "", folder_name.lower())
    # folders like other_candidates are not training data, so return no label
    if "other" in k:                     return None
    # any folder with "curl" in the name (barbell or hammer) becomes bicep_curl
    if "curl" in k:                      return "bicep_curl"
    # any folder with "squat" in the name becomes squat
    if "squat" in k:                     return "squat"
    # the ucf101 jumping jack folder becomes jumping_jack
    if "jumpingjack" in k:               return "jumping_jack"
    # lunge folders become lunge
    if "lunge" in k:                     return "lunge"
    # push up folders become pushup, but wall and handstand push ups are different exercises
    if "pushup" in k and "wall" not in k and "handstand" not in k:
        # return the pushup label
        return "pushup"
    # a folder named exactly rest becomes the rest label (for your own recordings)
    if k == "rest":                      return "rest"
    # anything else is not one of our classes, so return no label
    return None


# define a function that works out which person/session a clip belongs to
def group_id(source, path):
    # check if the source folder is ucf101 (covers the ufc/ucf spelling)
    if source.lower().startswith(("uf", "uc")):
        # ucf101 filenames look like v_lunges_g03_c02.avi, so pull out the class and group number
        m = re.search(r"v_(\w+?)_g(\d+)_", path.name)
        # only continue if the filename matched the pattern
        if m:
            # build an id like ucf_lunges_g03
            return f"ucf_{m.group(1)}_g{m.group(2)}"
    # handle your own recordings
    if source.lower() == "own":
        # the person's name is everything before the first underscore
        person = path.stem.split("_")[0]
        # rest clips are split into batches, so rest has more than one group
        if path.parent.name == "rest":
            # find the last number in the filename, like 07 in alice_rest_07
            nums = re.findall(r"\d+", path.stem)
            # use 1 if the filename has no number
            num = int(nums[-1]) if nums else 1
            # batches of 9 clips: clips 1-9 are batch 0, 10-18 batch 1, and so on
            return f"own_{person}_rest_b{(num - 1) // 9}"
        # all other own clips are grouped by person
        return f"own_{person}"
    # for sources without group info, treat each video as its own group
    return f"{source}_{path.stem}"


# define the main function that scans the videos and writes the manifest
def main(dataset_root, out_path):
    # make an empty list for the manifest rows and a counter for skipped files
    rows, skipped = [], Counter()
    # loop over each source folder (like ufc101 and huggingface) in alphabetical order
    for src_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        # loop over every file anywhere inside this source folder
        for f in src_dir.rglob("*"):
            # skip anything that is not a video file
            if f.suffix.lower() not in VIDEO_EXT:
                # move on to the next file
                continue
            # get the first folder name under the source, which is the exercise category
            top = f.relative_to(src_dir).parts[0]
            # turn that folder name into one of our labels
            label = label_for(top)
            # check if the folder is not one we want
            if label is None:
                # remember that we skipped a file from this folder
                skipped[(src_dir.name, top)] += 1
                # move on to the next file
                continue
            # open the video so we can read its properties
            cap = cv2.VideoCapture(str(f))
            # read the frames per second (or 0 if it could not be read)
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            # read the total number of frames (or 0 if it could not be read)
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            # close the video file
            cap.release()
            # check if the video was unreadable or has no frames
            if fps <= 0 or n <= 0:
                # record it as an unreadable file
                skipped[(src_dir.name, "UNREADABLE")] += 1
                # move on to the next file
                continue
            # store the path relative to the dataset folder so the project still works if the videos move
            rel = f.relative_to(dataset_root).as_posix()
            # add one row: path, label, source, group id, fps and duration in seconds
            rows.append([rel, label, src_dir.name, group_id(src_dir.name, f),
                         round(fps, 1), round(n / fps, 1)])

    # create the output folder (like data/) if it does not exist yet
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # open the manifest file for writing
    with open(out_path, "w", newline="") as fh:
        # create a csv writer for that file
        w = csv.writer(fh)
        # write the column names as the first row
        w.writerow(["clip_path", "label", "source", "group_id", "fps", "duration_s"])
        # write all the clip rows
        w.writerows(rows)

    # print how many clips were found and where the file was saved
    print(f"\n{len(rows)} clips written to {out_path}\n")
    # print a heading for the per-label breakdown
    print("per label / source:")
    # count clips for each (label, source) pair and loop over them in order
    for (lab, src), c in sorted(Counter((r[1], r[2]) for r in rows).items()):
        # print the label, the source and the clip count
        print(f"  {lab:14s} {src:12s} {c}")
    # print a heading for the group counts
    print("\nunique groups per label:")
    # loop over every label that appears in the rows
    for lab in sorted({r[1] for r in rows}):
        # print how many different groups (people/sessions) that label has
        print(f"  {lab:14s} {len({r[3] for r in rows if r[1] == lab})}")
    # print how many clips are shorter than 1.5 seconds
    print("\nshort clips (<1.5s):", sum(1 for r in rows if r[5] < 1.5))
    # print the skipped folders and unreadable files
    print("skipped:", dict(skipped))


# run the code below only when this file is run directly, not when it is imported
if __name__ == "__main__":
    # create the command line argument parser
    ap = argparse.ArgumentParser()
    # add an optional --dataset option so you can point to a different videos folder
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                    help="folder containing the source subfolders")
    # add an optional --out option for where to save the manifest
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "manifest.csv")
    # read the options typed in the terminal
    args = ap.parse_args()
    # stop with a clear message if the dataset folder does not exist
    if not args.dataset.exists():
        # exit and show where the script looked
        raise SystemExit(f"dataset folder not found: {args.dataset}")
    # run the main function with the chosen folders
    main(args.dataset, args.out)