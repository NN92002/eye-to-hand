#!/usr/bin/env bash
set -e
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
source real_robot/env_local.sh
exec /usr/bin/python3 real_robot/calibration_gui.py "$@"
