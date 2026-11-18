"""Restore region predictions to corner points and simplified edge polylines."""
import cv2
import numpy as np


def vector_geometry(geometry, tolerance_px=1.5):
    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError('Invalid polyline simplification tolerance')
    result = {'corner': np.asarray(geometry['corner'], dtype=float).reshape(-1,2).tolist()}
    for name in ('outer edge','inner edge'):
        result[name] = []
        for line in geometry[name]:
            points = np.asarray(line, dtype=np.float32).reshape(-1,2)
            if not np.isfinite(points).all(): raise ValueError('Nonfinite edge coordinates')
            if len(points) < 2: continue
            # Preserve each skeleton branch; never bridge gaps or force a rectangle.
            simplified = cv2.approxPolyDP(points[:,None], tolerance_px, False).reshape(-1,2)
            if len(simplified) >= 2: result[name].append(simplified.tolist())
    return result


def draw_vectors(rgb, geometry):
    vectors = vector_geometry(geometry)
    overlay = np.asarray(rgb).copy()
    for name, color in [('outer edge',(255,210,0)), ('inner edge',(0,220,80))]:
        for line in vectors[name]:
            cv2.polylines(overlay, [np.rint(line).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    for index, corner in enumerate(vectors['corner']):
        point = tuple(np.rint(corner).astype(int))
        cv2.circle(overlay, point, 5, (255,40,40), -1, cv2.LINE_AA)
        cv2.putText(overlay, f'C{index+1}', (point[0]+7,point[1]-7), cv2.FONT_HERSHEY_SIMPLEX,.45,(255,40,40),1,cv2.LINE_AA)
    cv2.rectangle(overlay,(0,0),(overlay.shape[1]-1,47),(25,25,25),-1)
    cv2.putText(overlay,'Red: corners | Yellow: outer edges | Green: inner edges',
                (8,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    segments = sum(max(0,len(line)-1) for name in ('outer edge','inner edge') for line in vectors[name])
    cv2.putText(overlay,f'{len(vectors["corner"])} corners | {segments} line segments',
                (8,38),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    return overlay, vectors


def project_world(points, world_camera, intrinsics):
    points = np.asarray(points, dtype=float).reshape(-1,3)
    camera = (points-world_camera[:3,3]) @ world_camera[:3,:3]
    if not np.isfinite(camera).all() or np.any(camera[:,2] <= 1e-6):
        raise ValueError('Preview path is behind camera or nonfinite')
    pixels = camera @ np.asarray(intrinsics).T
    return pixels[:,:2]/pixels[:,2,None]


def draw_path(rgb, geometry, plan, world_camera, intrinsics):
    overlay, _ = draw_vectors(rgb, geometry)
    contact = project_world(plan['contact'], world_camera, intrinsics)
    tcp = project_world(plan['tcp'], world_camera, intrinsics)
    closure = project_world([p for p,_ in plan['closure']], world_camera, intrinsics)
    for points,color in ((tcp,(255,140,0)),(closure,(80,150,255)),(contact,(0,255,255))):
        cv2.polylines(overlay,[np.rint(points).astype(np.int32)],False,color,3,cv2.LINE_AA)
    for key,color in (('upright_tcp',(40,255,100)),('fold_tip',(255,80,180)),('fold_tcp',(100,180,255))):
        if key in plan:
            pixels=project_world(plan[key],world_camera,intrinsics)
            cv2.polylines(overlay,[np.rint(pixels).astype(np.int32)],False,color,3,cv2.LINE_AA)
    if plan.get('axis_aimed_fold'):
        cv2.putText(overlay,'Arc: aim tool Z at axis, then rigid rotation',(8,57),cv2.FONT_HERSHEY_SIMPLEX,.43,(40,220,80),1,cv2.LINE_AA)
        for index in [plan['axis_alignment_index'],-1]:
            p=plan['fold_tcp'][index];z=plan['fold_rotations'][index,:,2]
            a,b=np.rint(project_world([p,p+.08*z],world_camera,intrinsics)).astype(int)
            cv2.arrowedLine(overlay,tuple(a),tuple(b),(40,255,100),2,cv2.LINE_AA,tipLength=.2)
        target=tuple(np.rint(project_world([plan['fold_stop_point']],world_camera,intrinsics)[0]).astype(int))
        cv2.circle(overlay,target,7,(255,60,30),2,cv2.LINE_AA)
        cv2.putText(overlay,'STOP BEFORE TABLE',(target[0]+8,target[1]+18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,60,30),1,cv2.LINE_AA)
    if plan.get('tool_axis_vertical'):
        cv2.putText(overlay,'After closure: tool Z vertical down',(8,57),cv2.FONT_HERSHEY_SIMPLEX,.43,(40,220,80),1,cv2.LINE_AA)
    if 'inset_edge_world' in plan:
        inset=project_world(plan['inset_edge_world'],world_camera,intrinsics)
        cv2.polylines(overlay,[np.rint(inset).astype(np.int32)],False,(180,50,255),3,cv2.LINE_AA)
        label=tuple(np.rint(inset.mean(axis=0)).astype(int))
        cv2.putText(overlay,'INWARD 30 mm',label,cv2.FONT_HERSHEY_SIMPLEX,.45,(180,50,255),1,cv2.LINE_AA)
    if 'mirror_target' in plan:
        target=tuple(np.rint(project_world([plan['mirror_target']],world_camera,intrinsics)[0]).astype(int))
        cv2.circle(overlay,target,7,(255,80,180),2,cv2.LINE_AA)
        cv2.putText(overlay,'MIRROR +60 mm',(target[0]+8,target[1]+18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,80,180),1,cv2.LINE_AA)
    start,end = [tuple(np.rint(p).astype(int)) for p in (contact[0],contact[-1])]
    cv2.arrowedLine(overlay,start,end,(0,255,255),3,cv2.LINE_AA,tipLength=.25)
    cv2.circle(overlay,start,6,(0,255,255),2,cv2.LINE_AA)
    cv2.circle(overlay,end,7,(255,0,200),2,cv2.LINE_AA)
    cv2.putText(overlay,'START',(start[0]+9,start[1]+16),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1,cv2.LINE_AA)
    cv2.putText(overlay,'GRASP',(end[0]+9,end[1]-9),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,0,200),1,cv2.LINE_AA)
    cv2.rectangle(overlay,(0,overlay.shape[0]-27),(overlay.shape[1]-1,overlay.shape[0]-1),(25,25,25),-1)
    cv2.putText(overlay,'PREVIEW: cyan=slide | orange=TCP | blue=closure',
                (8,overlay.shape[0]-9),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    return overlay
