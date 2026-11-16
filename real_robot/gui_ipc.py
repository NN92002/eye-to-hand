"""Small atomic local-file transport for GUI preview/status (no ROS dependency)."""
import json
import os
from pathlib import Path
import time


def write_bytes(path, data):
    path = Path(path)
    pending = path.with_name('.'+path.name+'.tmp')
    pending.write_bytes(data)
    os.replace(pending, path)


def write_status(path, status):
    write_bytes(path, json.dumps(dict(status, updated_monotonic=time.monotonic()),
                                 allow_nan=False).encode())


def read_status(path, max_age=1.5):
    try:
        status = json.loads(Path(path).read_text())
        if not 0 <= time.monotonic()-status['updated_monotonic'] <= max_age:
            return None
        return status
    except (OSError, ValueError, KeyError, TypeError):
        return None
