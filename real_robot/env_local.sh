# Source this file from the terminal used for real-hardware calibration.
source /opt/ros/humble/setup.bash
if [ -f /home/n/eye-to-hand/.local/ur_install/setup.bash ]; then
    source /home/n/eye-to-hand/.local/ur_install/setup.bash
fi
export LD_LIBRARY_PATH="/home/n/eye-to-hand/.local/ur_runtime/root/opt/ros/humble/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export LRBO_ROOT=/home/n/eye-to-hand/LRBO
export LRBO_PYTHON=/home/n/miniconda3/envs/lrbo-predator-gpu/bin/python
export LRBO_CHECKPOINT="$LRBO_ROOT/weights/registration/model_best_recall.pth"
