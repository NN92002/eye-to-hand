"""Camera polygon geometry and single-finger support compensation (no Isaac imports)."""
import numpy as np
import cv2
from edge_tip_path import transform_points, unit, tool_orientation, linear_path, PAD_FRAMES


def detect_paper(rgb):
    hsv = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([40, 80, 35]), np.array([85, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('No green paper visible')
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 150:
        raise ValueError('Paper too small in image')
    polygon = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True).reshape(-1, 2)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        raise ValueError('Need four visible paper corners; remove occlusion')
    return mask, polygon


def pixels_on_table(pixels, intrinsics, world_camera, height):
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(intrinsics).T
    directions = rays @ world_camera[:3, :3].T
    origin = world_camera[:3, 3]
    if np.any(np.abs(directions[:, 2]) < 1e-8):
        raise ValueError('Camera ray parallel to table')
    distances = (height - origin[2]) / directions[:, 2]
    if np.any(distances <= 0):
        raise ValueError('Table behind camera')
    return origin + distances[:, None] * directions


def slide_geometry(corners, axis, roll):
    """Longest visible polygon edge; approach its first corner from outside."""
    i = int(np.argmax(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)))
    edge = unit(corners[(i+1) % 4] - corners[i])
    inward = unit(np.cross([0., 0., 1.], edge))
    if np.dot(inward, corners.mean(axis=0) - corners[i]) < 0:
        inward *= -1
    rotation, _, _ = tool_orientation(edge, [0., 0., 1.], axis, roll, 45., toward=inward)
    return corners[i], inward, rotation


def support(model, multipliers, angle, rotation, pad=None):
    values = {name: angle * ratio for name, ratio in multipliers.items()}
    tcp_inverse = np.linalg.inv(model.pose('tool0', values))
    candidates = []
    if not hasattr(model, '_paper_geometry'):
        model._paper_geometry = model.collision_vertices()
    for name, vertices in model._paper_geometry:
        if name in PAD_FRAMES and (pad is None or name == pad):
            local = transform_points(tcp_inverse @ model.pose(name, values), vertices)
            oriented = local @ rotation.T
            low = np.min(oriented[:, 2])
            # Support face/edge centroid, rather than arbitrary STL vertex ordering.
            point = local[oriented[:, 2] <= low + 1e-7].mean(axis=0)
            candidates.append((low, name, point))
    if not candidates:
        raise ValueError('Contact finger collision geometry missing')
    _, name, point = min(candidates, key=lambda item: item[0])
    return name, point


def contact_path(model, multipliers, corners, table_z):
    _, axis, roll, _ = model.closed_tip(multipliers)
    corner, inward, rotation = slide_geometry(corners, axis, roll)
    return contact_at_target(model, multipliers, corner, rotation, inward, table_z)


def contact_at_target(model, multipliers, corner, rotation, inward, table_z):
    # Roll is chosen so the finger opening has a vertical component.
    pad, offset = support(model, multipliers, 0., rotation)
    target = corner.copy(); target[2] = table_z
    start = target - .04 * inward
    contacts = linear_path(start, target, .002)
    tcp = contacts - rotation @ offset
    closure = []
    for angle in np.linspace(0., .7, 71):
        _, moving_offset = support(model, multipliers, angle, rotation, pad)
        closure.append((target - rotation @ moving_offset, angle))
    return dict(rotation=rotation, contact=contacts, tcp=tcp, closure=closure,
                pad=pad, corner=target, inward=inward)
