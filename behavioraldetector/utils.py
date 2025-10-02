import json
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


def dump_event(event, fname="logs/events.json"):
    with open(fname, "a") as f:
        f.write(json.dumps(event) + "\n")
