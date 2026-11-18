"""Task-space settling with separate arm and contact-gripper tolerances."""
import numpy as np


def upright_mirror_settled(arm_error_rad,gripper_error_rad,tcp_error_m,orientation_error_rad,main_gripper_rad):
    values=np.array([arm_error_rad,gripper_error_rad,tcp_error_m,orientation_error_rad,main_gripper_rad],dtype=float)
    if not np.isfinite(values).all():return False
    return (0 <= arm_error_rad <= .015 and 0 <= gripper_error_rad <= np.radians(3.)
            and 0 <= tcp_error_m <= .001 and 0 <= orientation_error_rad <= np.radians(.5)
            and .65 <= main_gripper_rad <= .75)
