"""Collect and validate fixed-camera SO-101 / RealSense hand-eye calibration."""
import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from board_capture import BoardDetector, check_still, save_sample
from core import solve, validate_transform
from solve_board_session import load_session

BASE, TOOL = 'base_link', 'gripper_frame_link'
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')


class ForwardKinematics:
    def __init__(self, urdf):
        model = ET.parse(urdf).getroot()
        by_child = {joint.find('child').get('link'): joint for joint in model.findall('joint')}
        chain = []
        link = TOOL
        while link != BASE:
            joint = by_child[link]
            chain.append(joint)
            link = joint.find('parent').get('link')
        self.chain = []
        moving = []
        for joint in reversed(chain):
            xyz, rpy = (np.fromstring(joint.find('origin').get(key), sep=' ')
                        for key in ('xyz', 'rpy'))
            rotation = np.eye(3)
            for vector in np.diag(rpy):
                rotation = cv2.Rodrigues(vector)[0] @ rotation
            origin = np.eye(4)
            origin[:3, :3], origin[:3, 3] = rotation, xyz
            name, kind = joint.get('name'), joint.get('type')
            axis = None
            if kind == 'revolute':
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                axis /= np.linalg.norm(axis)
                moving.append(name)
            elif kind != 'fixed':
                raise ValueError(f'Unexpected URDF joint type {kind}')
            self.chain.append((name, validate_transform(origin), axis))
        if tuple(moving) != JOINTS:
            raise ValueError('Expected the official five-joint SO-101 follower chain')

    def pose(self, degrees):
        pose = np.eye(4)
        for name, origin, axis in self.chain:
            pose = pose @ origin
            if axis is not None:
                pose[:3, :3] = pose[:3, :3] @ cv2.Rodrigues(axis * np.deg2rad(degrees[name]))[0]
        return validate_transform(pose)


def color_model(rs, intrinsics):
    k = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                  [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1.]])
    distortion = np.asarray(intrinsics.coeffs, dtype=float)
    if intrinsics.model == rs.distortion.none or not np.any(distortion):
        return k, np.zeros(5), None
    if intrinsics.model == rs.distortion.brown_conrady:
        return k, distortion, None
    # Map a pinhole output image back to the native RGB image using the SDK model.
    maps = np.array([
        rs.rs2_project_point_to_pixel(intrinsics, [(u - intrinsics.ppx) / intrinsics.fx,
                                                   (v - intrinsics.ppy) / intrinsics.fy, 1.])
        for v in range(intrinsics.height) for u in range(intrinsics.width)
    ], dtype=np.float32).reshape(intrinsics.height, intrinsics.width, 2)
    return k, np.zeros(5), maps


def capture(args):
    import pyrealsense2 as rs
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    fk = ForwardKinematics(args.urdf)
    board = BoardDetector('charuco', args.columns, args.rows, args.square, args.marker)
    arm = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, use_degrees=True))
    pipeline = rs.pipeline()
    stream_config = rs.config()
    if args.serial:
        stream_config.enable_device(args.serial)
    stream_config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    stream_config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    profile = pipeline.start(stream_config)
    try:
        arm.bus.connect()
        if not arm.is_calibrated:
            raise ValueError('Run lerobot-calibrate with the same follower ID before capture')
        device = profile.get_device()
        color = profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        rgb_intrinsics = color.get_intrinsics()
        k, d, maps = color_model(rs, rgb_intrinsics)
        depth_intrinsics = depth.get_intrinsics()
        extrinsics = depth.get_extrinsics_to(color)
        depth_to_color = np.eye(4)
        depth_to_color[:3, :3] = np.asarray(extrinsics.rotation).reshape(3, 3, order='F')
        depth_to_color[:3, 3] = extrinsics.translation
        calibration_hash = hashlib.sha256(arm.calibration_fpath.read_bytes()).hexdigest()
        session = dict(
            board=board.config, target_id=args.target_id, base_frame=BASE, tool_frame=TOOL,
            camera_frame='color_optical_frame', robot_id=args.id,
            camera_serial=device.get_info(rs.camera_info.serial_number),
            urdf_sha256=hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
            joint_calibration_sha256=calibration_hash,
            color_rectified=maps is not None, camera_matrix=k.tolist(), dist_coeffs=d.tolist(),
            depth_scale_m=device.first_depth_sensor().get_depth_scale(),
            depth_intrinsics={key: getattr(depth_intrinsics, key) for key in
                              ('width', 'height', 'fx', 'fy', 'ppx', 'ppy', 'coeffs')},
            depth_distortion=str(depth_intrinsics.model),
            T_color_depth=validate_transform(depth_to_color).tolist(),
        )
        args.session.mkdir(parents=True)
        (args.session / 'session.json').write_text(json.dumps(session, indent=2, allow_nan=False))
        print('Position the arm, then press Enter to sample. Enter q to finish.')
        index = 0
        while input(f'{index} saved > ').strip().lower() != 'q':
            try:
                poses = []
                for _ in range(3):
                    joints = arm.bus.sync_read('Present_Position', list(JOINTS))
                    poses.append(fk.pose(joints))
                    time.sleep(.08)
                pipeline.wait_for_frames()  # Drain the oldest pending frameset.
                frames = pipeline.wait_for_frames()
                rgb, raw_depth = frames.get_color_frame(), frames.get_depth_frame()
                if not rgb or not raw_depth:
                    raise ValueError('Missing RGB or depth frame')
                joints = arm.bus.sync_read('Present_Position', list(JOINTS))
                poses.append(fk.pose(joints))
                stillness = check_still(poses)
                raw = np.asanyarray(rgb.get_data())
                image = cv2.remap(raw, maps, None, cv2.INTER_LINEAR) if maps is not None else raw
                detection = board.detect(image, k, d, max_error=1.0)
                metadata = dict(session, image_stamp_ns=round(rgb.get_timestamp() * 1e6),
                                timestamp_domain=str(rgb.get_frame_timestamp_domain()),
                                joints_deg={name: float(joints[name]) for name in JOINTS},
                                reprojection_rms_px=detection['reprojection_rms_px'], **stillness)
                save_sample(args.session, index, image, detection, poses[-1], metadata,
                            np.asanyarray(raw_depth.get_data()))
                index += 1
                print(f"Reprojection RMS {metadata['reprojection_rms_px']:.2f} px")
            except (ValueError, cv2.error) as exc:
                print(f'Sample rejected: {exc}')
    finally:
        try:
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=False)
        finally:
            pipeline.stop()


def calibrate(args):
    config, camera_frame, robot, targets, _, errors = load_session(args.session)
    result, diagnostics = solve(robot, targets)
    closure = np.linalg.inv(robot) @ result @ targets
    u, _, vt = np.linalg.svd(closure[:, :3, :3].mean(axis=0))
    tool_target = np.eye(4)
    tool_target[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    tool_target[:3, 3] = closure[:, :3, 3].mean(axis=0)
    output = dict(**config, samples=len(robot), method='ANDREFF',
                  calibration_reprojection_rms_px=float(np.sqrt(np.mean(np.square(errors)))),
                  T_base_camera=result.tolist(), T_tool_target=tool_target.tolist(),
                  T_base_depth=(result @ config['T_color_depth']).tolist(), **diagnostics)
    output['camera_frame'] = camera_frame
    path = args.session / 'result.json'
    encoded = json.dumps(output, indent=2, allow_nan=False)
    with path.open('x') as file:
        file.write(encoded + '\n')
    print(json.dumps(diagnostics, indent=2))
    print(path)


def validate(args):
    calibration = json.loads(args.result.read_text())
    if args.result.parent.resolve() == args.session.resolve():
        raise ValueError('Capture a separate validation session')
    config, camera, robot, targets, _, _ = load_session(args.session)
    keys = ('robot_id', 'camera_serial', 'target_id', 'board', 'base_frame', 'tool_frame',
            'urdf_sha256', 'joint_calibration_sha256')
    for key in keys:
        if config[key] != calibration[key]:
            raise ValueError(f'Validation session mismatch: {key}')
    if camera != calibration['camera_frame']:
        raise ValueError('Validation camera frame differs')
    predicted = validate_transform(calibration['T_base_camera']) @ targets
    expected = robot @ validate_transform(calibration['T_tool_target'])
    translation = np.linalg.norm(predicted[:, :3, 3] - expected[:, :3, 3], axis=1) * 1000
    rotation = np.rad2deg([
        np.linalg.norm(cv2.Rodrigues(p[:3, :3] @ e[:3, :3].T)[0])
        for p, e in zip(predicted, expected)
    ])
    print(json.dumps(dict(samples=len(robot),
                          translation_rms_mm=float(np.sqrt(np.mean(translation**2))),
                          translation_max_mm=float(max(translation)),
                          rotation_rms_deg=float(np.sqrt(np.mean(rotation**2))),
                          rotation_max_deg=float(max(rotation))), indent=2))


def print_board(args):
    board = BoardDetector('charuco', args.columns, args.rows, args.square, args.marker).board
    pixels_per_square = round(args.square * 300 / .0254)
    size = (args.columns * pixels_per_square + 200, args.rows * pixels_per_square + 200)
    render = board.generateImage if hasattr(board, 'generateImage') else board.draw
    image = render(size, marginSize=100)
    ok, png = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode ChArUco board')
    with args.output.open('xb') as file:
        file.write(png.tobytes())
    print(f'Print at {size[0] * .0254 / 300 * 1000:.2f} mm total width including white margins.')
    print('Measure the printed squares before capture.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {name: sub.add_parser(name) for name in ('capture', 'solve', 'validate')}
    for command in commands.values():
        command.add_argument('session', type=Path)
    collector = commands['capture']
    printer = sub.add_parser('board')
    printer.add_argument('output', type=Path)
    for name in ('port', 'id', 'target-id'):
        collector.add_argument(f'--{name}', required=True)
    collector.add_argument('--urdf', type=Path, required=True)
    collector.add_argument('--serial')
    for name, kind in (('columns', int), ('rows', int), ('square', float), ('marker', float)):
        for command in (collector, printer):
            command.add_argument(f'--{name}', type=kind, required=True)
    commands['validate'].add_argument('--result', type=Path, required=True)
    args = parser.parse_args()
    try:
        {'board': print_board, 'capture': capture, 'solve': calibrate, 'validate': validate}[args.command](args)
    except (ValueError, OSError, RuntimeError, ImportError, ET.ParseError, cv2.error) as exc:
        parser.exit(1, f'{exc}\n')
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, '\nCapture stopped.\n')


if __name__ == '__main__':
    main()
