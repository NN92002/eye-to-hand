"""Jog the SO-101 gripper tip from a Linux terminal."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import termios
import time
import tty
import xml.etree.ElementTree as ET

import numpy as np

from so101_handeye import ForwardKinematics, JOINTS

MODEL = Path(__file__).with_name("so101_kinematics.urdf")
KEYS = dict(zip("wsadrf", ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))))
MAX_JOINT_STEP = 2.0  # degrees per key
DEGREES_PER_COUNT = 360 / 4095  # LeRobot Feetech DEGREES convention
MAX_STEP_COUNTS = int(MAX_JOINT_STEP / DEGREES_PER_COUNT)
TIP_TOLERANCE_M = 0.00065
READBACK_WINDOW_S = 0.22
MAX_Z_TRIM_COUNTS = 8


def xyz(fk, angles):
    return fk.pose(dict(zip(JOINTS, angles)))[:3, 3]


def jog_frame(mode, axis):
    return "base" if mode == "base" or (mode == "tool-xy" and axis == 2) else "tool"


def jog(fk, current, target, lower, upper):
    """Find a small, bounded position-only step while holding wrist roll."""
    low = np.maximum(lower[:4], current[:4] - MAX_JOINT_STEP)
    high = np.minimum(upper[:4], current[:4] + MAX_JOINT_STEP)
    trial = current.copy()
    for _ in range(16):
        position = xyz(fk, trial)
        error = target - position
        if np.linalg.norm(error) <= 0.0006:
            return trial
        jacobian = np.column_stack([
            (xyz(fk, trial + direction) - position) / 0.05
            for direction in np.eye(5)[:4] * 0.05
        ])
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + np.eye(3) * 0.0004**2, error
        )
        trial[:4] = np.clip(trial[:4] + delta, low, high)
    return None


def report(label, position):
    x, y, z = position * 1000
    print(f"{label}: X={x:7.1f}  Y={y:7.1f}  Z={z:7.1f} mm", flush=True)


def read_positions(bus):
    raw = bus.sync_read("Present_Position", list(JOINTS), normalize=False)
    return np.array([raw[name] for name in JOINTS])


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def zero_metadata(arm, model):
    return {"robot_id": arm.id, "joint_calibration_sha256": file_hash(arm.calibration_fpath),
            "urdf_sha256": file_hash(model)}


def load_zero(path, metadata, midpoint):
    data = json.loads(path.read_text())
    if any(data.get(key) != value for key, value in metadata.items()):
        raise ValueError("Joint zero does not match the robot ID, calibration file, or URDF.")
    degrees = data.get("zero_degrees", {})
    if not isinstance(degrees, dict) or not all(name in degrees for name in JOINTS):
        raise ValueError("Joint zero must contain all five joint angles.")
    offsets = np.array([degrees[name] for name in JOINTS], dtype=float)
    if not np.isfinite(offsets).all():
        raise ValueError("Joint zero contains non-finite angles.")
    return midpoint + offsets / DEGREES_PER_COUNT


def record_zero(bus, path, metadata, midpoint):
    if path.exists():
        raise ValueError(f"Joint zero file already exists: {path}")
    input("Align all five joints to the URDF zero pose, support the arm, then press Enter: ")
    samples = []
    for _ in range(4):
        samples.append(read_positions(bus))
        time.sleep(0.07)
    if np.any(np.ptp(samples, axis=0) * DEGREES_PER_COUNT > 0.3):
        raise ValueError("Arm moved during zero measurement.")
    degrees = (np.mean(samples, axis=0) - midpoint) * DEGREES_PER_COUNT
    with path.open("x", encoding="utf-8") as file:
        json.dump({**metadata, "zero_degrees": dict(zip(JOINTS, degrees.tolist()))},
                  file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Joint zero saved: {path}")


def record(log, **entry):
    log.write(json.dumps({"time": datetime.now().astimezone().isoformat(), **entry}) + "\n")
    log.flush()


def read_after_move(bus, fk, zero_counts, goal, target):
    deadline = time.monotonic() + READBACK_WINDOW_S
    while True:
        time.sleep(min(0.04, max(0.0, deadline - time.monotonic())))
        raw = read_positions(bus)
        actual = xyz(fk, (raw - zero_counts) * DEGREES_PER_COUNT)
        tip_error = np.linalg.norm(actual - target)
        joint_error = np.max(np.abs(raw - goal)) * DEGREES_PER_COUNT
        reached = tip_error <= TIP_TOLERANCE_M and joint_error <= 0.35
        if reached or time.monotonic() >= deadline:
            return raw, actual, reached


def write_goal(bus, goal):
    bus.sync_write("Goal_Position", dict(zip(JOINTS, map(int, goal))), normalize=False)


def follow_z_goal(bus, fk, zero_counts, goal, target, start, low, high):
    """Trim small tracking errors while keeping the original tool target."""
    low = np.maximum(low, np.maximum(start - MAX_STEP_COUNTS, goal - MAX_Z_TRIM_COUNTS))
    high = np.minimum(high, np.minimum(start + MAX_STEP_COUNTS, goal + MAX_Z_TRIM_COUNTS))
    command = goal.copy()
    for attempt in range(3):
        write_goal(bus, command)
        raw, actual, reached = read_after_move(bus, fk, zero_counts, goal, target)
        if reached or attempt == 2:
            break
        corrected = np.clip(command + np.clip(goal - raw, -4, 4), low, high)
        corrected[-1] = goal[-1]
        if np.array_equal(corrected, command):
            break
        command = corrected
    return raw, actual, reached, command


def vertical_path(fk, raw, zero_counts, lower, upper, low_counts, high_counts, height_mm, step_mm):
    """Preflight a fixed XY path, including encoder rounding and the return leg."""
    origin = xyz(fk, (raw - zero_counts) * DEGREES_PER_COUNT)
    count = int(np.ceil(height_mm / step_mm))
    heights = np.linspace(0, height_mm / 1000, count + 1)
    goals = []
    previous = raw.copy()
    for index, height in enumerate(heights[1:], start=1):
        target = origin + np.array([0, 0, height])
        angles = (previous - zero_counts) * DEGREES_PER_COUNT
        result = jog(fk, angles, target, lower, upper)
        if result is None:
            raise ValueError(f"Vertical path is out of reach at step {index}. Use a shorter height or a different pose.")
        goal = np.rint(zero_counts + result / DEGREES_PER_COUNT).astype(int)
        goal = np.clip(goal, np.maximum(low_counts, previous - MAX_STEP_COUNTS),
                       np.minimum(high_counts, previous + MAX_STEP_COUNTS))
        if np.linalg.norm(xyz(fk, (goal - zero_counts) * DEGREES_PER_COUNT) - target) > 0.00085:
            raise ValueError(f"Vertical path exceeds the waypoint tolerance at step {index}.")
        goals.append((goal, target))
        previous = goal
    return goals + list(reversed(goals[:-1])) + [(raw.copy(), origin)]


def execute_vertical(bus, fk, zero_counts, low_counts, high_counts, raw, path, log):
    for index, (goal, target) in enumerate(path, start=1):
        if np.max(np.abs(goal - raw)) > MAX_STEP_COUNTS:
            record(log, event="vertical_step", step=index, status="blocked_joint_step")
            raise ValueError(f"Vertical path stopped at step {index}: joint step would exceed its limit.")
        after, actual, reached, motor_goal = follow_z_goal(
            bus, fk, zero_counts, goal, target, raw, low_counts, high_counts
        )
        report(f"Step {index}/{len(path)} readback", actual)
        record(log, event="vertical_step", step=index,
               status="reached" if reached else "tracking_error",
               requested_xyz_mm=(target * 1000).tolist(), readback_xyz_mm=(actual * 1000).tolist(),
               tip_error_mm=float(np.linalg.norm(actual - target) * 1000),
               before_counts=dict(zip(JOINTS, map(int, raw))),
               goal_counts=dict(zip(JOINTS, map(int, goal))),
               final_motor_goal_counts=dict(zip(JOINTS, map(int, motor_goal))),
               readback_counts=dict(zip(JOINTS, map(int, after))))
        if not reached:
            for name in ("shoulder_lift", "elbow_flex", "wrist_flex"):
                try:
                    registers = {
                        register: int(bus.read(register, name, normalize=False))
                        for register in ("Goal_Position", "Torque_Enable", "Present_Load")
                    }
                    record(log, event="servo_tracking", step=index, joint=name, **registers)
                except (OSError, RuntimeError, ValueError) as error:
                    record(log, event="servo_tracking", step=index, joint=name, error=str(error))
            raise ValueError(f"Vertical path stopped at step {index}: tip did not reach the waypoint.")
        raw = after


def execute_joint_test(bus, name, start, target, log):
    """Check one joint in position mode, then return if it tracks."""
    index = JOINTS.index(name)
    for phase, goal in (("out", target), ("return", start)):
        bus.write("Goal_Position", name, int(goal[index]), normalize=False, num_retry=2)
        deadline = time.monotonic() + 1.0
        while True:
            time.sleep(0.05)
            actual = read_positions(bus)
            reached = abs(actual[index] - goal[index]) <= 4
            if reached or time.monotonic() >= deadline:
                break
        registers = {
            register: int(bus.read(register, name, normalize=False))
            for register in ("Goal_Position", "Torque_Enable", "Present_Load")
        }
        record(log, event="joint_test", phase=phase, joint=name,
               status="reached" if reached else "tracking_error",
               start_counts=int(start[index]), goal_counts=int(goal[index]),
               readback_counts=int(actual[index]), **registers)
        print(f"{name} {phase}: goal={goal[index]}, readback={actual[index]}, "
              f"load={registers['Present_Load']}")
        if not reached:
            raise ValueError(f"{name} did not reach the {phase} target.")


def run(args, log):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    fk = ForwardKinematics(args.urdf)
    urdf = ET.parse(args.urdf).getroot()
    limits = [urdf.find(f"joint[@name='{name}']/limit") for name in JOINTS]
    arm = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, use_degrees=True))
    if not set(JOINTS).issubset(arm.calibration):
        raise ValueError(f"Missing joint calibration in {arm.calibration_fpath}")
    minimum = np.array([arm.calibration[name].range_min for name in JOINTS])
    maximum = np.array([arm.calibration[name].range_max for name in JOINTS])
    midpoint = (minimum + maximum) / 2
    metadata = zero_metadata(arm, args.urdf)
    zero_counts = load_zero(args.joint_zero, metadata, midpoint) if args.joint_zero else midpoint
    lower = np.maximum((minimum - zero_counts) * DEGREES_PER_COUNT,
                       np.rad2deg([float(limit.get("lower")) for limit in limits]))
    upper = np.minimum((maximum - zero_counts) * DEGREES_PER_COUNT,
                       np.rad2deg([float(limit.get("upper")) for limit in limits]))
    for name in args.use_calibrated_range:
        index = JOINTS.index(name)
        lower[index] = (minimum[index] - zero_counts[index]) * DEGREES_PER_COUNT
        upper[index] = (maximum[index] - zero_counts[index]) * DEGREES_PER_COUNT
    low_counts = np.ceil(zero_counts + lower / DEGREES_PER_COUNT - 1e-9).astype(int)
    high_counts = np.floor(zero_counts + upper / DEGREES_PER_COUNT + 1e-9).astype(int)

    bus = arm.bus
    torque_requested = False
    terminal = None
    fd = sys.stdin.fileno()
    try:
        bus.connect()
        if not arm.is_calibrated:
            raise ValueError("Motor calibration differs from the saved file.")
        if args.record_zero:
            if any(bus.read("Torque_Enable", name) for name in JOINTS):
                raise ValueError("Torque must be off before manually aligning the arm.")
            record_zero(bus, args.record_zero, metadata, midpoint)
            return
        print(f"URDF zero source: {args.joint_zero or 'LeRobot range midpoint (unverified)'}")
        raw = read_positions(bus)
        angles = (raw - zero_counts) * DEGREES_PER_COUNT
        report("Current tip in base (model)", xyz(fk, angles))
        outside = (angles < lower) | (angles > upper)
        if args.read_only or np.any(outside):
            for name, angle, low, high, over in zip(JOINTS, angles, lower, upper, outside):
                status = "  OUTSIDE" if over else ""
                print(f"{name:14s} {angle:+7.2f} deg  [{low:+7.2f}, {high:+7.2f}]{status}")
        if args.servo_status:
            registers = ("CW_Dead_Zone", "CCW_Dead_Zone", "P_Coefficient", "Torque_Enable")
            for name in ("shoulder_lift", "elbow_flex", "wrist_flex"):
                values = [f"{register}={bus.read(register, name, normalize=False)}"
                          for register in registers]
                print(f"{name}: " + "  ".join(values))
        if args.read_only and args.vertical_mm is None and args.test_joint is None:
            return
        if np.any(outside):
            raise ValueError("Torque was not enabled. Support the arm and move the marked joints "
                             "toward the middle of their travel before retrying.")
        path = None
        joint_target = None
        if args.test_joint is not None:
            index = JOINTS.index(args.test_joint)
            joint_target = raw.copy()
            joint_target[index] += round(args.joint_delta_deg / DEGREES_PER_COUNT)
            if not low_counts[index] <= joint_target[index] <= high_counts[index]:
                raise ValueError("Joint test would exceed the calibrated/model limits.")
            print(f"Joint test: {args.test_joint} {args.joint_delta_deg:+g} deg, then return.")
            if args.read_only:
                return
        if args.vertical_mm is not None:
            path = vertical_path(fk, raw, zero_counts, lower, upper, low_counts, high_counts,
                                 args.vertical_mm, args.step_mm)
            print(f"Vertical path: up {args.vertical_mm:g} mm, then back to start, "
                  f"{len(path)} waypoints at {2 * args.vertical_mm / len(path):g} mm per step.")
            if args.read_only:
                return
        for name in JOINTS:
            if bus.read("Operating_Mode", name) != 0:
                raise ValueError(f"{name} must already be in position mode.")
            if bus.read("Torque_Enable", name):
                raise ValueError(f"{name} already has torque enabled. Close the other controller first.")
        if path is None and joint_target is None:
            terminal = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        # Seed the goal with exact encoder readings before enabling torque.
        last_goal = read_positions(bus)
        if np.any(last_goal != raw):
            raise ValueError("Arm moved during startup. Support it and try again.")
        for name, count in zip(JOINTS, last_goal):
            bus.write("Goal_Position", name, int(count), normalize=False, num_retry=2)
        torque_requested = True
        bus.enable_torque(list(JOINTS), num_retry=2)
        record(log, event="start", port=args.port, frame=args.frame,
               calibrated_ranges=args.use_calibrated_range, vertical_mm=args.vertical_mm,
               step_mm=args.step_mm, urdf=str(args.urdf), **metadata,
               joint_zero=str(args.joint_zero) if args.joint_zero else None)
        if path is not None:
            execute_vertical(bus, fk, zero_counts, low_counts, high_counts, raw, path, log)
            return
        if joint_target is not None:
            execute_joint_test(bus, args.test_joint, raw, joint_target, log)
            return
        print(f"W/S: +/-X ({jog_frame(args.frame, 0)}) | "
              f"A/D: +/-Y ({jog_frame(args.frame, 1)}) | "
              f"R/F: +/-Z ({jog_frame(args.frame, 2)}) | "
              "P: position | Q: release torque and quit")
        pending_z = None
        while True:
            keys = os.read(fd, 1024).lower()
            if not keys or b"q" in keys:
                return
            key = chr(keys[-1])
            if key != "p" and key not in KEYS:
                continue
            raw = read_positions(bus)
            angles = (raw - zero_counts) * DEGREES_PER_COUNT
            pose = fk.pose(dict(zip(JOINTS, angles)))
            position = pose[:3, 3]
            if key == "p":
                report("Current tip in base (model)", position)
                record(log, event="position", key=key, xyz_mm=(position * 1000).tolist())
                continue
            axis, sign = KEYS[key]
            frame = jog_frame(args.frame, axis)
            axes = pose[:3, :3] if frame == "tool" else np.eye(3)
            target = position + axes[:, axis] * (sign * args.step_mm / 1000)
            command = dict(event="move", key=key, frame=frame, axis="XYZ"[axis],
                           step_mm=sign * args.step_mm, before_xyz_mm=(position * 1000).tolist(),
                           requested_xyz_mm=(target * 1000).tolist(),
                           before_counts=dict(zip(JOINTS, map(int, raw))))
            vertical = frame == "base" and axis == 2
            if pending_z is not None:
                previous_key, previous_tip = pending_z
                if key == previous_key and np.linalg.norm(position - previous_tip) > TIP_TOLERANCE_M:
                    print("Previous Z target still pending. Move in another direction before retrying.")
                    record(log, **command, status="blocked_pending_z",
                           pending_xyz_mm=(previous_tip * 1000).tolist())
                    continue
                pending_z = None
            if np.max(np.abs(raw - last_goal)) * DEGREES_PER_COUNT > 0.8:
                print("Arm is lagging its previous target. Release the key and check clearance.")
                record(log, **command, status="blocked_tracking")
                time.sleep(0.15)
                continue
            result = None
            if np.all((lower <= angles) & (angles <= upper)):
                result = jog(fk, angles, target, lower, upper)
            if result is None:
                print("Step unavailable within joint limits. Try the opposite direction.")
                record(log, **command, status="blocked_ik_or_limits")
                time.sleep(0.15)
            else:
                goal = np.rint(zero_counts + result / DEGREES_PER_COUNT).astype(int)
                goal = np.clip(goal, np.maximum(low_counts, raw - MAX_STEP_COUNTS),
                               np.minimum(high_counts, raw + MAX_STEP_COUNTS))
                goal[-1] = last_goal[-1]
                sent = xyz(fk, (goal - zero_counts) * DEGREES_PER_COUNT)
                goal_counts = dict(zip(JOINTS, map(int, goal)))
                try:
                    if vertical:
                        after, actual, reached, motor_goal = follow_z_goal(
                            bus, fk, zero_counts, goal, sent, raw, low_counts, high_counts
                        )
                    else:
                        write_goal(bus, goal)
                        after, actual, reached = read_after_move(bus, fk, zero_counts, goal, sent)
                        motor_goal = goal
                except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
                    record(log, **command, status="write_or_read_interrupted",
                           planned_xyz_mm=(sent * 1000).tolist(), goal_counts=goal_counts,
                           error=str(error))
                    raise
                last_goal = motor_goal
                if vertical and not reached:
                    pending_z = key, sent
                report("Target tip in base (model)", sent)
                report("Readback tip in base (model)", actual)
                error_mm = float(np.linalg.norm(actual - sent) * 1000)
                if not reached:
                    print(f"Tip tracking error at readback: {error_mm:.2f} mm.")
                record(log, **command, status="reached" if reached else "tracking_error",
                       sent_xyz_mm=(sent * 1000).tolist(), readback_xyz_mm=(actual * 1000).tolist(),
                       goal_counts=goal_counts, tip_error_mm=error_mm,
                       final_motor_goal_counts=dict(zip(JOINTS, map(int, motor_goal))),
                       readback_window_s=READBACK_WINDOW_S,
                       readback_counts=dict(zip(JOINTS, map(int, after))))
    finally:
        try:
            if bus.is_connected:
                bus.disconnect(disable_torque=torque_requested)
        finally:
            if terminal is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, terminal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="calib_arm")
    parser.add_argument("--urdf", type=Path, default=MODEL)
    parser.add_argument("--joint-zero", type=Path, help="Measured URDF zero reference JSON")
    parser.add_argument("--step-mm", type=float, default=2.0,
                        help="Keyboard step or maximum vertical waypoint spacing in mm (default: 2)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--record-zero", type=Path,
                       help="Measure URDF zero without enabling torque and save it to a new JSON file")
    modes.add_argument("--vertical-mm", type=float,
                       help="Run a fixed base-Z path up this many mm and back (2 to 20)")
    modes.add_argument("--test-joint", choices=("shoulder_lift", "elbow_flex", "wrist_flex"),
                       help="Test one joint directly in position mode, then return")
    parser.add_argument("--joint-delta-deg", type=float, default=1.9,
                        help="Signed joint test step in degrees, up to 1.9 (default: +1.9)")
    parser.add_argument("--frame", choices=("tool-xy", "tool", "base"), default="tool-xy",
                        help="Axes used for keyboard movement (default: tool XY, base Z)")
    parser.add_argument("--use-calibrated-range", choices=JOINTS[:-1], action="append", default=[],
                        help="Use measured travel instead of the URDF limit for a joint (repeatable)")
    parser.add_argument("--read-only", action="store_true", help="Print current XYZ without enabling torque")
    parser.add_argument("--servo-status", action="store_true",
                        help="Read shoulder, elbow, and wrist servo settings without writing them")
    args = parser.parse_args()
    if args.record_zero and (args.joint_zero or not sys.stdin.isatty()):
        parser.error("--record-zero requires an interactive terminal and no --joint-zero")
    if args.servo_status and not args.read_only:
        parser.error("--servo-status requires --read-only")
    if not 1 <= args.step_mm <= 5:
        parser.error("--step-mm must be between 1 and 5")
    if args.vertical_mm is not None and not 2 <= args.vertical_mm <= 20:
        parser.error("--vertical-mm must be between 2 and 20")
    if args.test_joint is not None and not 0.5 <= abs(args.joint_delta_deg) <= 1.9:
        parser.error("--joint-delta-deg magnitude must be between 0.5 and 1.9")
    if not any((args.vertical_mm, args.test_joint, args.record_zero, args.read_only)) and not sys.stdin.isatty():
        parser.error("keyboard control requires an interactive terminal")
    try:
        if args.read_only or args.record_zero:
            run(args, None)
        else:
            directory = Path(__file__).resolve().parents[1] / "logs"
            directory.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = directory / f"so101_keyboard_{stamp}.jsonl"
            with path.open("x", encoding="utf-8") as log:
                print(f"Motion log: {path}", flush=True)
                run(args, log)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
