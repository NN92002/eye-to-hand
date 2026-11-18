"""Fingerprint resolved robot inputs for the existing USD import cache."""
import hashlib
import json
from pathlib import Path
import re

IMPORT_PROFILE='isaac6.1/v19/nomimic/fixed/force-position/kp400/kd40/no-self-collision/no-transformer'


def robot_inputs(resolved_urdf):
    meshes=sorted(set(re.findall(r'filename="([^"]+)"',resolved_urdf)))
    records=[];latest=0
    for name in meshes:
        path=Path(name).resolve();stat=path.stat()
        records.append([str(path),stat.st_size,stat.st_mtime_ns])
        latest=max(latest,stat.st_mtime_ns)
    payload=json.dumps([IMPORT_PROFILE,resolved_urdf,records],sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest(),latest
