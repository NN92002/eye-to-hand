"""Rebuild pairs from committed live capture samples and solve eye-to-hand offline."""
import argparse
import json
from pathlib import Path

import numpy as np
from core import solve, validate_transform


def load_session(session):
    session = Path(session)
    config = json.loads((session/'session.json').read_text())
    robot, targets, stamps, errors = [], [], [], []
    camera_frame = None
    for folder in sorted(session.glob('sample_*')):
        meta = json.loads((folder/'metadata.json').read_text())
        for name in ('board', 'target_id', 'base_frame', 'tool_frame'):
            if meta[name] != config[name]:
                raise ValueError(f'Inconsistent {name}: {folder}')
        if camera_frame is not None and meta['camera_frame'] != camera_frame:
            raise ValueError('Camera frame changed within session')
        camera_frame = meta['camera_frame']
        stamp = meta['image_stamp_ns']
        if stamp in stamps:
            raise ValueError('Duplicate image timestamp')
        if not (folder/'color.png').is_file():
            raise ValueError('Missing original RGB image: '+str(folder))
        with np.load(folder/'sample.npz', allow_pickle=False) as sample:
            robot.append(validate_transform(sample['T_base_tool']))
            targets.append(validate_transform(sample['T_camera_target']))
        stamps.append(stamp)
        errors.append(meta['reprojection_rms_px'])
    if not robot:
        raise ValueError('No complete samples in session')
    return config, camera_frame, robot, targets, stamps, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    # Remove stale formal outputs before validation; rejected solves leave no valid-looking result.
    for name in ('result.json', 'T_base_camera.npy'):
        (args.session/name).unlink(missing_ok=True)
    config, camera, robot, targets, stamps, errors = load_session(args.session)
    result, diagnostics = solve(robot, targets)
    np.savez_compressed(args.session/'samples.npz', T_base_tool=robot, T_camera_target=targets,
                        image_stamps_ns=stamps, reprojection_error_px=errors)
    np.save(args.session/'T_base_camera.npy', result)
    (args.session/'result.json').write_text(json.dumps(dict(
        **config, camera_frame=camera, samples=len(robot), method='ANDREFF',
        T_base_camera=result.tolist(), **diagnostics), indent=2, allow_nan=False))
    print(result)
    print(json.dumps(diagnostics, indent=2))
    print('Internal consistency only; validate additional independent poses before using on hardware.')


if __name__ == '__main__':
    main()
