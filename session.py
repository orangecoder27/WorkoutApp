# session.py

# import json to save the report and datetime for the file name
import json, datetime
# import path for file paths
from pathlib import Path

# labels that count as resting
REST_LABELS = {"rest", "unsure"}
# labels that are skipped completely (nobody in view, or still warming up)
IGNORED = {"no person", "warming up"}
# the longest gap between two log entries that still counts as continuous time
MAX_GAP = 1.0
# timeline segments shorter than this many seconds are absorbed into a neighbour
MIN_SEGMENT = 2.0


# a class that records a workout session and turns it into a report
class SessionLog:
    # set up an empty log
    def __init__(self, step=0.33):
        # the usual time between log entries, in seconds
        self.step = step
        # the list of (seconds since start, label, motion) entries
        self.entries = []
        # the time of the first entry
        self.t0 = None

    # record one prediction (motion is kept for compatibility but the report does not use it)
    def add(self, t, label, motion=0.0):
        # the first entry defines the start of the session
        if self.t0 is None:
            # remember the start time
            self.t0 = t
        # store the entry with time measured from the start
        self.entries.append((t - self.t0, label, float(motion)))

    # work out how long each entry lasts
    def _durations(self):
        # the list of durations
        out = []
        # loop over the entries
        for i, (t, _, _) in enumerate(self.entries):
            # the time until the next entry, if there is one
            if i + 1 < len(self.entries):
                # cap it, so pauses are not counted as exercise
                out.append(min(self.entries[i + 1][0] - t, MAX_GAP))
            # the last entry gets the usual step
            else:
                # use the normal time between entries
                out.append(self.step)
        # return all the durations
        return out

    # build the timeline: a list of {label, start, end} blocks
    def timeline(self):
        # the list of raw blocks
        runs = []
        # loop over the entries with their durations
        for (t, label, _), dt in zip(self.entries, self._durations()):
            # skip entries where nobody was in view
            if label in IGNORED:
                # go to the next entry
                continue
            # treat "unsure" as rest
            lab = "rest" if label in REST_LABELS else label
            # extend the last block if it has the same label and no big gap
            if runs and runs[-1]["label"] == lab and t - runs[-1]["end"] <= MAX_GAP:
                # push the end of the block forward
                runs[-1]["end"] = t + dt
            # otherwise start a new block
            else:
                # add the new block
                runs.append({"label": lab, "start": t, "end": t + dt})
        # keep absorbing the shortest blip until none are left
        while len(runs) > 1:
            # find the blocks that are too short
            short = [i for i, r in enumerate(runs) if r["end"] - r["start"] < MIN_SEGMENT]
            # stop when there are none
            if not short:
                # leave the loop
                break
            # pick the shortest one
            i = min(short, key=lambda k: runs[k]["end"] - runs[k]["start"])
            # let the block before it absorb it
            if i > 0:
                # stretch the previous block over the blip
                runs[i - 1]["end"] = runs[i]["end"]
            # if it is the first block, let the next block absorb it
            else:
                # stretch the next block back over the blip
                runs[1]["start"] = runs[0]["start"]
            # remove the blip
            del runs[i]
            # merge neighbouring blocks that now have the same label
            merged = [runs[0]]
            # loop over the remaining blocks
            for r in runs[1:]:
                # same label as the last merged block
                if r["label"] == merged[-1]["label"]:
                    # extend it
                    merged[-1]["end"] = r["end"]
                # different label
                else:
                    # keep it as its own block
                    merged.append(r)
            # continue with the merged list
            runs = merged
        # return the finished timeline
        return runs

    # work out the report numbers; reps is an optional {exercise: count} dictionary
    def summary(self, reps=None):
        # build the cleaned timeline
        tl = self.timeline()
        # the total time covered by the timeline
        total = sum(r["end"] - r["start"] for r in tl)
        # nothing was recorded
        if total <= 0:
            # return an empty report
            return {"duration_s": 0, "time_by_label": {}, "percent_by_label": {},
                    "reps": reps or {}, "timeline": []}
        # seconds spent on each label, rest included
        by = {}
        # loop over the timeline blocks
        for r in tl:
            # add this block's length to its label
            by[r["label"]] = by.get(r["label"], 0.0) + (r["end"] - r["start"])
        # order the labels: exercises with the most time first, rest last
        order = sorted((k for k in by if k != "rest"), key=lambda k: -by[k])
        # add rest at the end if there was any
        if "rest" in by:
            # put rest last
            order.append("rest")
        # return everything the report needs
        return {
            "duration_s": round(total, 1),
            "time_by_label": {k: round(by[k], 1) for k in order},
            "percent_by_label": {k: round(100 * by[k] / total) for k in order},
            "reps": reps or {},
            "timeline": [{"label": r["label"], "start": round(r["start"], 1), "end": round(r["end"], 1)} for r in tl],
        }

    # save the report as a json file and return its path and the report
    def save(self, folder, reps=None):
        # make sure the folder exists
        Path(folder).mkdir(parents=True, exist_ok=True)
        # build the report
        report = self.summary(reps)
        # add the date and time of the session
        report["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        # build a file name from the date and time
        path = Path(folder) / f"session_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
        # write the report to disk
        path.write_text(json.dumps(report, indent=2))
        # return where it was saved
        return path, report