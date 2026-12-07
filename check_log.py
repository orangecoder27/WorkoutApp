# check_log.py

# import csv to read the log and defaultdict to count things easily
import csv
from collections import defaultdict

# read every row of the extraction log
rows = list(csv.DictReader(open("data/extraction_log.csv")))
# keep only the latest entry per clip, because reruns add extra lines
latest = {r["clip_path"]: r for r in rows}
# collect clips that were extracted successfully
ok = [r for r in latest.values() if r["status"] == "ok"]
# collect clips that failed
bad = [r for r in latest.values() if r["status"] != "ok"]

# print the headline numbers
print(f"clips ok: {len(ok)}, failed: {len(bad)}")

# make a counter for each (label, source) pair
stats = defaultdict(lambda: [0, 0, 0])
# loop over the successful clips
for r in ok:
    # the source is the first folder in the clip path
    src = r["clip_path"].split("/")[0]
    # the detection fraction for this clip
    d = float(r["detected_fraction"])
    # pick the bucket: under 50%, 50-80%, or 80% and above
    b = 0 if d < 0.5 else (1 if d < 0.8 else 2)
    # add one to that bucket
    stats[(r["label"], src)][b] += 1

# print a table of buckets per label and source
print("\nlabel / source           <50%   50-80%   >=80%")
# loop over the table in order
for (lab, src), (a, b, c) in sorted(stats.items()):
    # print one line per label and source
    print(f"{lab:13s} {src:12s} {a:5d} {b:7d} {c:7d}")

# print the 15 worst clips so you can inspect them
print("\nworst clips:")
# sort the successful clips by detection fraction, lowest first
for r in sorted(ok, key=lambda r: float(r["detected_fraction"]))[:15]:
    # print the fraction and the path
    print(f"  {float(r['detected_fraction']):.0%}  {r['clip_path']}")