"""Live, read-only hand-eye capture: detect board, check image-time TF, press c.

This process never commands the robot. Keep the tool still while saving samples.
"""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import select
import sys
import time

import cv2
import numpy as np
from board_capture import BoardDetector, AutoCharucoDetector, check_still, save_sample, tf_matrix
from core import solve


def stamp_ns(stamp):
    return stamp.sec*1_000_000_000+stamp.nanosec


def select_frame(frames, available, now, max_age=.45):
    """Newest fresh image whose exact-time TF has arrived; never change timestamps."""
    for color, received in reversed(frames):
        if 0 <= now-received <= max_age and available(stamp_ns(color.header.stamp)):
            return color, received
    return frames[-1] if frames else (None, 0.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--board', choices=['charuco', 'chessboard'], default='charuco')
    p.add_argument('--columns', type=int, default=5, help='Squares for ChArUco; inner corners for chessboard')
    p.add_argument('--rows', type=int, default=5, help='Squares for ChArUco; inner corners for chessboard')
    p.add_argument('--square', type=float, required=True, help='Measured square side, metres')
    p.add_argument('--marker', type=float, help='Measured ChArUco marker side, metres')
    p.add_argument('--dictionary', default='auto', help='auto selects a compatible standard family; or DICT_5X5_250 etc.')
    p.add_argument('--marker-start-id', default='auto', help='First marker ID on this face, or auto (requires full face once)')
    p.add_argument('--target-id', required=True, help='Fixed physical face name; use the SAME face for this session')
    p.add_argument('--image', default='/camera/camera/color/image_raw')
    p.add_argument('--info', default='/camera/camera/color/camera_info')
    p.add_argument('--depth', default='/camera/camera/aligned_depth_to_color/image_raw',
                   help='Optional aligned depth; RGB capture does not wait for it')
    p.add_argument('--base', default='base')
    p.add_argument('--tool', default='tool0')
    p.add_argument('--output', type=Path, default=Path('real_robot/data'))
    p.add_argument('--ipc-dir', type=Path, help='GUI mode: preview/status files and stdin commands; no OpenCV window')
    a = p.parse_args()
    if a.ipc_dir:
        from gui_ipc import write_bytes, write_status
        a.ipc_dir.mkdir(parents=True, exist_ok=True)
    try:
        start_id = None if a.marker_start_id == 'auto' else int(a.marker_start_id)
        if start_id is not None and start_id < 0:
            raise ValueError('Marker start ID must be nonnegative')
        detector = (AutoCharucoDetector(a.columns, a.rows, a.square, a.marker, start_id, a.dictionary)
                    if a.board == 'charuco' and (a.dictionary == 'auto' or start_id is None) else
                    BoardDetector(a.board, a.columns, a.rows, a.square, a.marker, a.dictionary,
                                  marker_start_id=start_id or 0))
    except ValueError as exc:
        p.error(str(exc))
    import rclpy
    from rclpy.time import Time
    from rclpy.duration import Duration
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo, JointState
    from tf2_ros import Buffer, TransformListener
    from cv_bridge import CvBridge

    rclpy.init()
    node = rclpy.create_node('live_hand_eye_calibration')
    buffer = Buffer(cache_time=Duration(seconds=15))
    tf_node = rclpy.create_node('live_hand_eye_tf')
    listener = TransformListener(buffer, tf_node, spin_thread=True)
    bridge = CvBridge()
    state = {}
    frames = deque(maxlen=30)
    depths, joints = deque(maxlen=20), deque(maxlen=200)
    node.create_subscription(Image, a.image,
        lambda m: frames.append((m, time.monotonic())), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, a.info,
        lambda m: state.update(info=m), qos_profile_sensor_data)
    if a.depth:
        node.create_subscription(Image, a.depth, depths.append, qos_profile_sensor_data)
    node.create_subscription(JointState, '/joint_states', joints.append, qos_profile_sensor_data)
    session = a.output / ('live_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    session.mkdir(parents=True)
    config = dict(version=1, board=detector.config, target_id=a.target_id,
                  base_frame=a.base, tool_frame=a.tool,
                  image_topic=a.image, info_topic=a.info, depth_topic=a.depth,
                  max_reprojection_rms_px=1.5, still_window_sec=.5,
                  max_sampled_translation_mm=1, max_sampled_rotation_deg=.2,
                  tf_policy='exact image timestamp, fresh buffered RGB, dedicated TF listener',
                  single_face_only=True, transform_convention='T_a_b maps b into a; metres',
                  control_process_separate=True)
    (session/'session.json').write_text(json.dumps(config, indent=2))
    print('Session:', session.resolve(), flush=True)
    print('Click image window: c/Space = save; s = solve; q/Esc = quit; '
          'r = reverse ordinary chessboard ordering.', flush=True)
    print('ONE FIXED FACE ONLY. Following may stay enabled; hold U-Arm still until READY.', flush=True)
    if a.board == 'chessboard':
        print('Check the marked origin stays on the SAME physical corner; r flips order. '
              'Symmetric square boards can have further orientation ambiguity.')
    reverse = False
    robot, targets, stamps, errors = [], [], [], []
    last_saved = last_seen = None
    image = np.zeros((480, 900, 3), np.uint8)
    detection, intrinsic, problem, image_msg = None, None, 'Waiting for RGB + CameraInfo', None
    received = 0
    notice = 'Move -> hold U-Arm still -> READY -> c/Space'
    heartbeat = time.monotonic()
    next_preview = 0.0
    if not a.ipc_dir:
        cv2.namedWindow('Live hand-eye calibration', cv2.WINDOW_NORMAL)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.005)
            color, frame_received = select_frame(frames,
                lambda ns: buffer.can_transform(a.base, a.tool, Time(nanoseconds=ns)),
                time.monotonic())
            info = state.get('info')
            if color is not None and info is not None:
                ns = stamp_ns(color.header.stamp)
                if (ns, reverse) != last_seen:
                    last_seen = (ns, reverse)
                    image_msg, received = color, frame_received
                    image = bridge.imgmsg_to_cv2(color, 'bgr8').copy()
                    detection, intrinsic = None, None
                    try:
                        if not ns:
                            raise ValueError('Image timestamp is zero')
                        if info.header.frame_id != color.header.frame_id or (info.width, info.height) != (image.shape[1], image.shape[0]):
                            raise ValueError('CameraInfo frame/resolution mismatch')
                        if info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
                            raise ValueError('Unsupported distortion model: '+info.distortion_model)
                        k, d = np.asarray(info.k).reshape(3, 3), np.asarray(info.d)
                        if not np.isfinite(k).all() or not np.isfinite(d).all() or min(k[0,0], k[1,1]) <= 0:
                            raise ValueError('Invalid camera intrinsics')
                        intrinsic = (k.copy(), d.copy(), info)
                        detection = detector.detect(image, k, d, reverse=reverse)
                        if config['board'] != detector.config:
                            config['board'] = detector.config.copy()
                            (session/'session.json').write_text(json.dumps(config, indent=2))
                        problem = ''
                    except (ValueError, cv2.error) as exc:
                        problem = str(exc)
            ready, pose, motion = False, None, None
            if detection is not None and image_msg is not None:
                try:
                    if time.monotonic()-received > .5:
                        raise ValueError('Stale image; waiting for fresh RGB')
                    ns = stamp_ns(image_msg.header.stamp)
                    # Five exact image-time TF samples across 0.5 s. Never use latest TF.
                    poses = [tf_matrix(buffer.lookup_transform(a.base, a.tool,
                        Time(nanoseconds=ns-int(offset*1e9))))
                        for offset in (.5, .375, .25, .125, 0)]
                    pose = poses[-1]
                    motion = check_still(poses)
                    if a.ipc_dir:
                        from gui_ipc import read_status
                        gate = read_status(a.ipc_dir/'capture_gate.json', max_age=.75)
                        if gate is None or not gate.get('allowed'):
                            raise ValueError('GUI/control starting, stopping, or unavailable; capture blocked')
                    if ns == last_saved:
                        raise ValueError('This image was already saved')
                    problem, ready = '', True
                except Exception as exc:
                    problem = str(exc)
            overlay = detection['overlay'].copy() if detection is not None else image.copy()
            tint = (0, 220, 0) if ready else (0, 180, 255)
            lines = [('READY - c/Space to save (following state is unchanged)' if ready else 'WAIT - '+problem),
                     f'Samples: {len(robot)} | Face: {a.target_id} | c/Space: save | s: solve | q: quit', notice]
            if detection is not None:
                lines.append(f'Corners: {len(detection["corner_ids"])} | '
                             f'PnP RMS: {detection["reprojection_rms_px"]:.3f}px')
            for i, line in enumerate(lines):
                cv2.putText(overlay, line[:115], (12, 25+24*i), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,0), 3)
                cv2.putText(overlay, line[:115], (12, 25+24*i), cv2.FONT_HERSHEY_SIMPLEX, .5, tint, 1)
            if a.ipc_dir:
                if time.monotonic() >= next_preview:
                    ok, jpeg = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        write_bytes(a.ipc_dir/'preview.jpg', jpeg.tobytes())
                    write_status(a.ipc_dir/'status.json', dict(
                        ready=ready, detected=detection is not None,
                        image_fresh=time.monotonic()-received <= .5,
                        problem=problem, notice=notice, samples=len(robot),
                        corners=len(detection['corner_ids']) if detection else 0,
                        reprojection_rms_px=detection['reprojection_rms_px'] if detection else None,
                        session=str(session.resolve()), board=detector.config,
                        target_id=a.target_id))
                    next_preview = time.monotonic()+.1
                key = -1
                if select.select([sys.stdin], [], [], 0)[0]:
                    command = sys.stdin.readline()
                    key = ord(command.strip()[:1]) if command.strip() else ord('q')
            else:
                cv2.imshow('Live hand-eye calibration', overlay)
                key = cv2.waitKey(1) & 255
            if key in (27, ord('q')) or (not a.ipc_dir and cv2.getWindowProperty('Live hand-eye calibration', cv2.WND_PROP_VISIBLE) < 1):
                break
            if key == ord('r') and a.board == 'chessboard':
                reverse = not reverse
                notice = 'Ordering reversed; verify origin is the same physical corner'
            if key in (ord('c'), 32):
                if not ready:
                    notice = 'Rejected: '+problem
                    print(notice, flush=True)
                    continue
                try:
                    # Detection may be expensive; assess age again at the actual save key.
                    if time.monotonic()-received > .5:
                        raise ValueError('Image aged during detection; retry')
                    gui_context = None
                    if a.ipc_dir:
                        gate = read_status(a.ipc_dir/'capture_gate.json', max_age=.75)
                        if gate is None or not gate.get('allowed'):
                            raise ValueError('GUI capture permission missing/stale; capture rejected')
                        gui_context = gate.get('control_context')
                    k, d, info = intrinsic
                    ns = stamp_ns(image_msg.header.stamp)
                    metadata = dict(index=len(robot)+1, **config,
                        camera_frame=image_msg.header.frame_id,
                        image_age_at_capture_sec=time.monotonic()-received,
                        image_stamp_ns=ns, image_size=[image.shape[1], image.shape[0]],
                        camera_info_stamp_ns=stamp_ns(info.header.stamp),
                        camera_matrix=k.tolist(), dist_coeffs=d.tolist(),
                        distortion_model=info.distortion_model,
                        camera_info=dict(k=list(info.k), d=list(info.d), r=list(info.r), p=list(info.p),
                            width=info.width, height=info.height, frame_id=info.header.frame_id,
                            binning_x=info.binning_x, binning_y=info.binning_y,
                            roi=dict(x_offset=info.roi.x_offset, y_offset=info.roi.y_offset,
                                     width=info.roi.width, height=info.roi.height,
                                     do_rectify=info.roi.do_rectify)),
                        reprojection_rms_px=detection['reprojection_rms_px'],
                        T_base_tool=pose.tolist(), T_camera_target=detection['T_camera_target'].tolist(),
                        stillness=motion, chessboard_order_reversed=reverse)
                    if gui_context is not None:
                        metadata['gui_control_context'] = gui_context
                    depth_raw = None
                    if depths:
                        dep = min(depths, key=lambda m: abs(stamp_ns(m.header.stamp)-ns))
                        dt = stamp_ns(dep.header.stamp)-ns
                        if (abs(dt) <= 30_000_000 and dep.header.frame_id == image_msg.header.frame_id
                                and (dep.width,dep.height) == (image.shape[1],image.shape[0])
                                and dep.encoding in ('16UC1','32FC1')):
                            depth_raw = bridge.imgmsg_to_cv2(dep, 'passthrough').copy()
                            metadata.update(depth_stamp_ns=stamp_ns(dep.header.stamp), depth_encoding=dep.encoding,
                                            depth_unit_m=.001 if dep.encoding=='16UC1' else 1.0)
                    metadata['depth_saved'] = depth_raw is not None
                    if joints:
                        joint = min(joints, key=lambda m: abs(stamp_ns(m.header.stamp)-ns))
                        if abs(stamp_ns(joint.header.stamp)-ns) <= 50_000_000:
                            metadata['joint_state'] = dict(stamp_ns=stamp_ns(joint.header.stamp),
                                names=list(joint.name), position_rad=list(joint.position),
                                velocity_rad_s=list(joint.velocity), effort=list(joint.effort),
                                role='nearest within 50ms; calibration uses image-time TF')
                    destination = save_sample(session, len(robot)+1, image, detection, pose, metadata, depth_raw)
                    robot.append(pose.copy()); targets.append(detection['T_camera_target'].copy())
                    stamps.append(ns); errors.append(detection['reprojection_rms_px'])
                    last_saved = ns
                    for name in ('result.json', 'T_base_camera.npy'):
                        (session/name).unlink(missing_ok=True)
                    # Per-sample files are authoritative; aggregate can be rebuilt offline.
                    np.savez_compressed(session/'.samples_pending.npz', T_base_tool=robot,
                        T_camera_target=targets, image_stamps_ns=stamps, reprojection_error_px=errors)
                    (session/'.samples_pending.npz').replace(session/'samples.npz')
                    notice = f'Saved sample {len(robot)}'
                    print(notice+': '+str(destination), flush=True)
                except Exception as exc:
                    notice = 'Save failed: '+str(exc)
                    print(notice, flush=True)
            if key == ord('s'):
                try:
                    result, diagnostics = solve(robot, targets)
                    np.save(session/'T_base_camera.npy', result)
                    (session/'result.json').write_text(json.dumps(dict(
                        **config, camera_frame=image_msg.header.frame_id, samples=len(robot),
                        T_base_camera=result.tolist(), **diagnostics), indent=2, allow_nan=False))
                    notice = 'Solved; validate on additional independent poses'
                    print(result, diagnostics, flush=True)
                except (ValueError, cv2.error) as exc:
                    notice = 'Solve rejected: '+str(exc)
                    print(notice, flush=True)
            if time.monotonic()-heartbeat > 5:
                print(('READY' if ready else 'WAIT: '+problem)+f' | {len(robot)} samples', flush=True)
                heartbeat = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        listener.executor.shutdown()
        listener.dedicated_listener_thread.join()
        listener.unregister()
        tf_node.destroy_node()
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
