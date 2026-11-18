"""Choose a model-predicted corner and a supported local outer-edge tangent."""
import numpy as np


def select_target(geometry):
    corners = np.asarray(geometry['corner'], dtype=float).reshape(-1,2)
    lines = [np.asarray(line, dtype=float).reshape(-1,2) for line in geometry['outer edge'] if len(line)>=8]
    if not len(corners) or not lines:
        raise ValueError('Model did not find a corner with supported outer edge')
    if not np.isfinite(corners).all() or any(not np.isfinite(line).all() for line in lines):
        raise ValueError('Nonfinite model geometry')
    candidates = []
    for corner in corners:
        for line in lines:
            distances = np.linalg.norm(line-corner, axis=1)
            index = int(distances.argmin())
            if distances[index] > 12: continue
            # Take a single branch away from the corner; do not fit both sides together.
            branch = line[index:index+25] if len(line)-index >= index+1 else line[max(0,index-24):index+1][::-1]
            if len(branch) < 8: continue
            centered = branch-branch.mean(axis=0)
            _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
            if singular[0] < 5 or singular[1]/singular[0] > .25: continue
            tangent = vectors[0]
            candidates.append((distances[index], corner, tangent))
    if not candidates: raise ValueError('No reliable local outer-edge tangent at a predicted corner')
    _, corner, tangent = min(candidates, key=lambda item:item[0])
    all_points = np.concatenate(lines)
    center = all_points.mean(axis=0)
    inward = np.array([-tangent[1], tangent[0]])
    if inward@(center-corner) < 0: inward *= -1
    # Short probe must lie inside a closed contour formed by predicted outer edges.
    # This excludes open/fragmented predictions where "outside" cannot be established.
    import cv2
    mask = np.zeros((480,640), np.uint8)
    for line in lines:
        cv2.polylines(mask, [np.rint(line).astype(np.int32)], False, 255, 3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c)>150 and
             cv2.pointPolygonTest(c, tuple(map(float, corner+inward*8+tangent*8)), False)>=0 or
             cv2.contourArea(c)>150 and cv2.pointPolygonTest(c, tuple(map(float, corner+inward*8-tangent*8)),False)>=0]
    if not valid: raise ValueError('Predicted outer boundary does not establish an interior at corner')
    return np.array([corner, corner+tangent*15, corner+inward*15])
