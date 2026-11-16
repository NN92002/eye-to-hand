"""ROS-independent target detection and durable hand-eye sample storage."""
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from core import validate_transform


class BoardDetector:
    def __init__(self, kind, columns, rows, square, marker=None, dictionary='DICT_5X5_250', marker_start_id=0):
        if kind not in ('charuco', 'chessboard') or columns < 3 or rows < 3:
            raise ValueError('Board must be charuco/chessboard with dimensions >=3')
        if not math.isfinite(square) or square <= 0:
            raise ValueError('Square length must be finite and positive, in metres')
        self.kind, self.size, self.square = kind, (columns, rows), square
        self.config = dict(kind=kind, columns=columns, rows=rows, square_m=square,
                           dimension_convention='squares' if kind == 'charuco' else 'inner_corners')
        if kind == 'charuco':
            if type(marker_start_id) is not int or marker_start_id < 0:
                raise ValueError('Marker start ID must be a nonnegative integer')
            if marker is None or not math.isfinite(marker) or not 0 < marker < square:
                raise ValueError('ChArUco requires 0 < marker < square, in metres')
            if not dictionary.startswith('DICT_') or not hasattr(cv2.aruco, dictionary):
                raise ValueError('Unknown ArUco dictionary: ' + dictionary)
            self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
            if hasattr(cv2.aruco, 'CharucoBoard_create'):
                self.board = cv2.aruco.CharucoBoard_create(columns, rows, square, marker, self.dictionary)
                self.object_points = self.board.chessboardCorners
            else:
                self.board = cv2.aruco.CharucoBoard((columns, rows), square, marker, self.dictionary)
                self.object_points = self.board.getChessboardCorners()
            board_ids = self.board.ids if hasattr(self.board, 'ids') else self.board.getIds()
            marker_ids = np.arange(marker_start_id, marker_start_id+len(board_ids), dtype=np.int32)
            if marker_ids[-1] >= len(self.dictionary.bytesList):
                raise ValueError('Marker IDs exceed dictionary size')
            if marker_start_id:
                if hasattr(self.board, 'setIds'):
                    self.board.setIds(marker_ids)
                else:
                    self.board = cv2.aruco.CharucoBoard((columns, rows), square, marker,
                                                       self.dictionary, marker_ids)
                    self.object_points = self.board.getChessboardCorners()
            self.config.update(marker_m=marker, dictionary=dictionary,
                               marker_start_id=marker_start_id, marker_ids=marker_ids.tolist())
        else:
            self.object_points = np.zeros((columns*rows, 3), np.float32)
            self.object_points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2)*square

    def detect(self, image, k, d, max_error=1.5, reverse=False):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        overlay = image.copy()
        if self.kind == 'charuco':
            if hasattr(cv2.aruco, 'ArucoDetector'):
                corners, ids, _ = cv2.aruco.ArucoDetector(self.dictionary).detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary)
            if ids is None:
                raise ValueError('No ChArUco markers detected')
            board_ids = self.board.ids if hasattr(self.board, 'ids') else self.board.getIds()
            if len(np.unique(ids)) != len(ids) or not set(ids.ravel()).issubset(set(board_ids.ravel())):
                raise ValueError('Multiple faces or markers outside this board; show only the configured face')
            cv2.aruco.drawDetectedMarkers(overlay, corners, ids)
            _, cc, ci = cv2.aruco.interpolateCornersCharuco(
                corners, ids, gray, self.board, cameraMatrix=k, distCoeffs=d)
            if ci is None or len(ci) < 6:
                raise ValueError('Need at least 6 ChArUco corners')
            indices = ci.ravel()
            cv2.aruco.drawDetectedCornersCharuco(overlay, cc, ci)
        else:
            found, cc = cv2.findChessboardCorners(
                gray, self.size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE |
                cv2.CALIB_CB_FAST_CHECK)
            if not found:
                raise ValueError('Full chessboard not detected')
            cc = cv2.cornerSubPix(gray, cc, (5, 5), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, .001))
            if reverse:
                cc = cc[::-1].copy()
            indices = np.arange(len(cc), dtype=np.int32)
            cv2.drawChessboardCorners(overlay, self.size, cc, True)
        points = np.asarray(self.object_points[indices], np.float64)
        if np.linalg.matrix_rank(points[:, :2]-points[:, :2].mean(axis=0)) < 2:
            raise ValueError('Detected corners are collinear')
        ok, rv, tv = cv2.solvePnP(points, cc, k, d)
        if not ok or not np.isfinite(rv).all() or not np.isfinite(tv).all():
            raise ValueError('PnP failed')
        rotation = cv2.Rodrigues(rv)[0]
        if np.any((points @ rotation.T + tv.ravel())[:, 2] <= 0):
            raise ValueError('Target is behind camera')
        projected = cv2.projectPoints(points, rv, tv, k, d)[0].reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected-cc.reshape(-1, 2))**2, axis=1))))
        if not math.isfinite(rms) or rms > max_error:
            raise ValueError(f'Reprojection RMS {rms:.2f}px exceeds {max_error:g}px')
        target = np.eye(4)
        target[:3, :3], target[:3, 3] = rotation, tv.ravel()
        validate_transform(target)
        cv2.drawFrameAxes(overlay, k, d, rv, tv, self.square*2)
        first = tuple(np.rint(cc.reshape(-1, 2)[0]).astype(int))
        cv2.circle(overlay, first, 9, (255, 0, 255), 2)
        cv2.putText(overlay, 'origin', first, cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 1)
        return dict(T_camera_target=target, object_points=points, image_points=cc.reshape(-1, 2),
                    corner_ids=indices, reprojection_rms_px=rms, overlay=overlay)


class AutoCharucoDetector:
    """Select a compatible standard family once; do not silently switch mid-session.

    Unknown start IDs are inferred only from a fully visible, consecutive-ID face.
    This finds a compatible dictionary, not necessarily its original subset size.
    """
    def __init__(self, columns, rows, square, marker, start_id=None, dictionary='auto'):
        self.start_id = start_id
        self.arguments = (columns, rows, square, marker)
        names = (('DICT_4X4_1000', 'DICT_5X5_1000', 'DICT_6X6_1000',
                  'DICT_7X7_1000', 'DICT_ARUCO_ORIGINAL') if dictionary == 'auto' else (dictionary,))
        self.candidates = [BoardDetector('charuco', columns, rows, square, marker, name)
                           for name in names]
        self.selected = None
        self.config = dict(self.candidates[0].config, dictionary=dictionary,
                           marker_start_id='auto' if start_id is None else start_id, marker_ids=[])

    def detect(self, image, k, d, max_error=1.5, reverse=False):
        if self.selected is not None:
            return self.selected.detect(image, k, d, max_error, reverse)
        matches = []
        reports = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for detector in self.candidates:
            identity, ids = detector.config['dictionary'], None
            try:
                if hasattr(cv2.aruco, 'ArucoDetector'):
                    _, ids, _ = cv2.aruco.ArucoDetector(detector.dictionary).detectMarkers(gray)
                else:
                    _, ids, _ = cv2.aruco.detectMarkers(gray, detector.dictionary)
                if ids is None:
                    continue
                observed = np.sort(ids.ravel())
                identity = f'{detector.config["dictionary"]} IDs {observed.tolist()}'
                if self.start_id is None:
                    count = len(detector.config['marker_ids'])
                    if len(observed) != count or not np.array_equal(observed, np.arange(observed[0], observed[0]+count)):
                        reports.append(identity+f': show all {count} consecutive-ID markers to identify face')
                        continue
                    start_id = int(observed[0])
                else:
                    start_id = self.start_id
                if start_id:
                    detector = BoardDetector('charuco', *self.arguments,
                                             detector.config['dictionary'], marker_start_id=start_id)
                matches.append((detector, detector.detect(image, k, d, max_error)))
            except (ValueError, cv2.error) as exc:
                reports.append((identity if ids is not None else detector.config['dictionary'])+': '+str(exc))
        if len(matches) != 1:
            if len(matches) > 1:
                raise ValueError('Multiple compatible dictionaries; specify the printed board dictionary')
            raise ValueError('No valid ChArUco pose: '+'; '.join(reports) if reports else
                             'No ArUco markers detected in the configured dictionaries')
        self.selected, detection = matches[0]
        self.config = dict(self.selected.config, dictionary_selection='auto-compatible-family')
        print('ChArUco identity locked:', self.config['dictionary'],
              'IDs', self.config['marker_ids'], flush=True)
        return detection


def tf_matrix(msg):
    q, tr = msg.transform.rotation, msg.transform.translation
    v = np.array([q.x, q.y, q.z], float)
    if not np.isclose(np.linalg.norm([*v, q.w]), 1, atol=1e-5):
        raise ValueError('Invalid TF quaternion')
    x, y, z = v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.eye(4)
    t[:3, :3] = np.eye(3)+2*q.w*skew+2*skew@skew
    t[:3, 3] = [tr.x, tr.y, tr.z]
    return validate_transform(t)


def check_still(poses, max_translation=.001, max_rotation_deg=.2):
    """Check sampled motion across a time window, relative to the newest pose."""
    poses = np.stack([validate_transform(t) for t in poses])
    displacement = np.linalg.norm(poses[:, :3, 3]-poses[-1, :3, 3], axis=1).max()
    angles = [np.linalg.norm(cv2.Rodrigues(t[:3, :3] @ poses[-1, :3, :3].T)[0]) for t in poses]
    rotation = float(np.rad2deg(max(angles)))
    if displacement > max_translation or rotation > max_rotation_deg:
        raise ValueError(f'Robot moving: {displacement*1000:.2f}mm / {rotation:.2f}deg; pause and wait')
    return dict(sampled_translation_mm=float(displacement*1000), sampled_rotation_deg=rotation)


def save_sample(session, index, image, detection, robot_pose, metadata, depth=None):
    """Publish a complete sample directory by rename; no half-written accepted samples."""
    session = Path(session)
    destination = session / f'sample_{index:03d}'
    if destination.exists():
        raise ValueError('Sample already exists')
    temporary = Path(tempfile.mkdtemp(prefix='.pending_', dir=session))
    try:
        if not cv2.imwrite(str(temporary/'color.png'), image):
            raise OSError('Cannot save color image')
        if not cv2.imwrite(str(temporary/'overlay.png'), detection['overlay']):
            raise OSError('Cannot save detection overlay')
        arrays = dict(T_base_tool=validate_transform(robot_pose),
                      T_camera_target=validate_transform(detection['T_camera_target']),
                      object_points=detection['object_points'], image_points=detection['image_points'],
                      corner_ids=detection['corner_ids'], camera_matrix=np.array(metadata['camera_matrix']),
                      dist_coeffs=np.array(metadata['dist_coeffs']))
        if depth is not None:
            arrays['depth_raw'] = depth
        np.savez_compressed(temporary/'sample.npz', **arrays)
        (temporary/'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination
