"""U-Arm UDP -> real UR ROS 2: step control or continuous following (no Isaac)."""
import argparse
import json
import math
import select
import socket
import sys
import time
from pathlib import Path

JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
SIGNS = (-1, 1, 1, 1, -1, 1)


def decode_delta(packet, limit=30.0):
    message = json.loads(packet)
    delta = message['delta_deg']
    if not isinstance(delta, list) or len(delta) != 6:
        raise ValueError('delta_deg must contain six angles')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
           not math.isfinite(x) or abs(x) > limit for x in delta):
        raise ValueError('Non-finite or excessive delta; unbounded mode is unsupported')
    return tuple(float(x) for x in delta)


def map_target(robot_origin, delta_origin, delta):
    return tuple(q + s * math.radians(d - d0)
                 for q, s, d0, d in zip(robot_origin, SIGNS, delta_origin, delta))


def load_start_pose(path):
    data = json.loads(Path(path).read_text())
    if data['joint_names'] != list(JOINTS):
        raise ValueError('Start pose joint names/order do not match UR5e')
    q = data['position_rad']
    if len(q) != 6 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                          or not math.isfinite(x) for x in q):
        raise ValueError('Start pose needs six finite joint angles')
    return tuple(q)


def home_duration(current, target, speed=3.0):
    # Zero endpoint velocities give a cubic trajectory peak of 1.5*delta/T.
    # Factor two keeps the cubic peak below the requested nominal speed.
    if not math.isfinite(speed) or not 1 <= speed <= 15:
        raise ValueError("Home speed must be between 1 and 15 deg/s")
    return max(10.0, 2*max(abs(a-b) for a, b in zip(current, target))/math.radians(speed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Enable real trajectory goals')
    parser.add_argument('--port', type=int, default=5005)
    parser.add_argument('--prefix', default='', help='UR driver joint-name prefix')
    parser.add_argument('--joint-states', default='/joint_states')
    parser.add_argument('--action', default='/scaled_joint_trajectory_controller/follow_joint_trajectory')
    parser.add_argument('--duration', type=float, default=4.0)
    parser.add_argument('--follow', action='store_true', help='Continuous following after z; no Enter per move')
    parser.add_argument('--follow-linear', action='store_true',
                        help='Use position-only linear interpolation for following; hold still uses zero velocity')
    parser.add_argument('--follow-speed', type=float, default=20.0, help='Nominal follow speed in deg/s (1–1000)')
    parser.add_argument('--follow-horizon', type=float, default=0.12,
                        help='Rolling trajectory duration in seconds (0.01–0.5); does not change the 50 Hz send rate')
    parser.add_argument('--start-pose', type=Path,
                        help='Return slowly to this saved pose before accepting U-Arm input')
    parser.add_argument('--home-speed', type=float, default=3.0,
                        help='Nominal return speed budget in deg/s (1–15), independent of follow speed')
    parser.add_argument('--home-only', action='store_true',
                        help='Return to --start-pose and exit without enabling U-Arm input')
    args = parser.parse_args()
    if args.home_only and (not args.execute or args.start_pose is None or args.follow):
        parser.error('--home-only requires --execute --start-pose and cannot use --follow')
    if not math.isfinite(args.follow_speed) or not 1 <= args.follow_speed <= 1000:
        parser.error('--follow-speed must be between 1 and 1000 deg/s')
    if not math.isfinite(args.follow_horizon) or not 0.01 <= args.follow_horizon <= 0.5:
        parser.error('--follow-horizon must be between 0.01 and 0.5 seconds')
    if not math.isfinite(args.home_speed) or not 1 <= args.home_speed <= 15:
        parser.error('--home-speed must be between 1 and 15 deg/s')
    start_pose = load_start_pose(args.start_pose) if args.start_pose else None
    if not math.isfinite(args.duration) or args.duration < 4:
        parser.error('--duration must be at least 4 seconds')
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from control_msgs.action import FollowJointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    from action_msgs.msg import GoalStatus

    rclpy.init()
    node = rclpy.create_node('uarm_calibration_step_control')
    names = [args.prefix + name for name in JOINTS]
    state = None

    def receive_state(msg):
        nonlocal state
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions for name in names):
            q = tuple(positions[name] for name in names)
            if all(math.isfinite(x) for x in q):
                state = (time.monotonic(), q)

    subscription = node.create_subscription(JointState, args.joint_states, receive_state,
                                            qos_profile_sensor_data)
    client = ActionClient(node, FollowJointTrajectory, args.action) if args.execute else None
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if not args.home_only:
        udp.bind(('127.0.0.1', args.port))
    udp.setblocking(False)
    latest = None
    origin = None
    goal_future = result_future = goal_handle = None
    print('EXECUTE enabled' if args.execute else 'PREVIEW only; no commands are published')
    print('Start sender first. z + Enter: anchor current robot/U-Arm poses; '
          'Enter: one move; q + Enter: cancel and exit. Gripper is not commanded.')
    try:
        if start_pose is not None:
            deadline = time.monotonic() + 10
            while rclpy.ok() and (state is None or time.monotonic()-state[0] > 0.5):
                if time.monotonic() > deadline:
                    raise RuntimeError('No fresh joint state; startup aborted')
                rclpy.spin_once(node, timeout_sec=0.05)
            current = state[1]
            duration = home_duration(current, start_pose, args.home_speed)
            print('Start pose degrees:', [round(math.degrees(x), 2) for x in start_pose])
            print(f'Home nominal speed: {args.home_speed:g} deg/s; independent of follow-speed.', flush=True)
            print(f'Startup return duration: {duration:.1f}s (speed scaling may extend it).')
            if args.execute:
                if not client.wait_for_server(timeout_sec=5):
                    raise RuntimeError('Trajectory controller unavailable; startup aborted')
                # Refresh after action-server discovery before constructing the trajectory.
                rclpy.spin_once(node, timeout_sec=0.05)
                if time.monotonic()-state[0] > 0.5:
                    raise RuntimeError('Stale joint state; startup aborted')
                duration = home_duration(state[1], start_pose, args.home_speed)
                goal = FollowJointTrajectory.Goal()
                goal.trajectory.joint_names = names
                first = JointTrajectoryPoint()
                first.positions = list(state[1])
                first.velocities = [0.0]*6
                point = JointTrajectoryPoint()
                point.positions = list(start_pose)
                point.velocities = [0.0]*6
                point.time_from_start = Duration(sec=int(duration), nanosec=int(duration%1*1e9))
                goal.trajectory.points = [first, point]
                goal_future = client.send_goal_async(goal)
                rclpy.spin_until_future_complete(node, goal_future, timeout_sec=10)
                if not goal_future.done():
                    raise RuntimeError('Startup goal acceptance timed out')
                goal_handle = goal_future.result()
                goal_future = None
                if not goal_handle.accepted:
                    raise RuntimeError('Startup goal rejected')
                result_future = goal_handle.get_result_async()
                print('HOME_ACCEPTED: trajectory accepted; waiting for measured arrival.', flush=True)
                started = time.monotonic()
                before_return = tuple(state[1])
                next_progress = started
                while rclpy.ok() and not result_future.done() and time.monotonic()-started < duration*4+30:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    now = time.monotonic()
                    if now >= next_progress:
                        if state is None or now-state[0] > .5:
                            raise RuntimeError('Joint feedback stale during return; canceling')
                        moved = max(abs(a-b) for a,b in zip(state[1], before_return))
                        remaining = max(abs(a-b) for a,b in zip(state[1], start_pose))
                        print(f'HOME_PROGRESS: elapsed={now-started:.1f}s, measured movement={math.degrees(moved):.3f} deg, max remaining={math.degrees(remaining):.2f} deg', flush=True)
                        next_progress = now+2.
                if not result_future.done():
                    raise RuntimeError('Startup return timed out; U-Arm control blocked')
                response = result_future.result()
                if (response.status != GoalStatus.STATUS_SUCCEEDED or
                        response.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
                    raise RuntimeError('Startup return failed: '+response.result.error_string)
                result_future = goal_handle = None
                rclpy.spin_once(node, timeout_sec=0.05)
                if (time.monotonic()-state[0] > 0.5 or
                        any(abs(a-b) > math.radians(1) for a,b in zip(state[1], start_pose))):
                    raise RuntimeError('Measured pose does not confirm arrival; startup aborted')
                if args.home_only:
                    print('HOME_COMPLETE: measured start pose reached.', flush=True)
                    return
                print('Start pose reached. Hold U-Arm still and anchor with z.')
            else:
                print('PREVIEW: startup return not sent. Anchor uses current measured pose.')
            # Discard packets accumulated during return; require a fresh U-Arm anchor.
            while True:
                try:
                    udp.recvfrom(8192)
                except BlockingIOError:
                    break
        if args.follow:
            from uarm_follow import run_follow
            run_follow(node, udp, lambda: state, args, names)
            return
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            # Drain the socket so an operator command uses the newest queued packet.
            for _ in range(1000):
                try:
                    packet, _ = udp.recvfrom(8192)
                except BlockingIOError:
                    break
                try:
                    latest = (time.monotonic(), decode_delta(packet))
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    latest = None
                    origin = None
            now = time.monotonic()
            if goal_future is not None and goal_future.done():
                goal_handle = goal_future.result()
                goal_future = None
                if goal_handle.accepted:
                    result_future = goal_handle.get_result_async()
                else:
                    print('Goal rejected; re-anchor with z before retrying.')
                    origin = None
                    goal_handle = None
            if result_future is not None and result_future.done():
                response = result_future.result()
                ok = (response.status == GoalStatus.STATUS_SUCCEEDED and
                      response.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL)
                print('Move complete; stop and capture with capture.py.' if ok else
                      'Move failed: ' + response.result.error_string)
                if not ok:
                    origin = None
                result_future = goal_handle = None
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
            line = sys.stdin.readline()
            if not line or line.strip() == 'q':
                break
            if goal_future is not None or result_future is not None:
                print('A move is active; wait for completion or q to cancel.')
                continue
            if state is None or now - state[0] > 0.5 or latest is None or now - latest[0] > 0.5:
                origin = None
                print('Need fresh robot state and valid UDP within 0.5 s; then re-anchor with z.')
                continue
            if line.strip() == 'z':
                origin = (state[1], latest[1])
                print('Anchored to current measured robot pose; no motion.')
                continue
            if line.strip():
                print('Use z, Enter, or q.')
                continue
            if origin is None:
                print('Anchor with z first. Re-anchor after restarting the sender.')
                continue
            target = map_target(*origin, latest[1])
            # Reject a large step instead of clipping into a different requested pose.
            if any(abs(q - p) > math.radians(10) for q, p in zip(target, state[1])):
                print('Rejected: more than 10 degrees from measured state. Move U-Arm in smaller steps.')
                continue
            print('Target radians:', [round(x, 5) for x in target])
            if not args.execute:
                continue
            if not client.wait_for_server(timeout_sec=1.0):
                print('Trajectory action unavailable.')
                continue
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = names
            point = JointTrajectoryPoint()
            point.positions = list(target)
            point.velocities = [0.0] * 6
            seconds = int(args.duration)
            point.time_from_start = Duration(sec=seconds, nanosec=int((args.duration-seconds)*1e9))
            goal.trajectory.points = [point]
            goal_future = client.send_goal_async(goal)
    except KeyboardInterrupt:
        pass
    finally:
        # Resolve a goal request already sent before attempting cancellation.
        if goal_future is not None:
            rclpy.spin_until_future_complete(node, goal_future, timeout_sec=2.0)
            if goal_future.done():
                goal_handle = goal_future.result()
            else:
                print('Goal acceptance unknown; use the pendant to stop/check robot.')
        if goal_handle is not None and goal_handle.accepted:
            cancel = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=2.0)
            print('Cancel requested; verify the robot has stopped on the pendant.')
        udp.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
