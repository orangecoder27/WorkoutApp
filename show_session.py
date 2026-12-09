# show_session.py

# import json to read the report, sys for the command line, and path for files
import json, sys
from pathlib import Path

# use the file given on the command line, or the newest report in the sessions folder
path = Path(sys.argv[1]) if len(sys.argv) > 1 else max(Path("sessions").glob("session_*.json"))
# load the report
r = json.loads(path.read_text())
# print which file this is and the total duration
print(f"{path.name}   total {r['duration_s']}s")
# print a heading for the timeline
print("\ntimeline:")
# print each block with a bar so its length is easy to see
for b in r["timeline"]:
    # the block length in seconds
    dur = b["end"] - b["start"]
    # print the times, the label and a bar
    print(f"  {b['start']:6.1f}s - {b['end']:6.1f}s  {b['label']:13s} {'#' * max(1, int(dur / 3))}")
# print a heading for the totals
print("\ntime per exercise:")
# print the time and share for each label
for k, secs in r.get("time_by_label", {}).items():
    # the label, its time in seconds and its share of the session
    print(f"  {k:13s} {secs:6.1f}s  {r['percent_by_label'][k]:3d}%")