import time, json, os
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

def now_ts():
    return time.time()

def dump_event(event, fname="logs/events.json"):
    # append event to file as newline-delimited JSON
    with open(fname, "a") as f:
        f.write(json.dumps(event) + "\n")
