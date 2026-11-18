"""Choose actual short edges in world metres, supported by predicted outer edges."""
import cv2
import numpy as np
from paper_slide import pixels_on_table


def short_edge_targets(geometry, intrinsics, world_camera, height, robot_xy):
    corners=np.asarray(geometry['corner'],dtype=float).reshape(-1,2)
    if len(corners)!=4 or not np.isfinite(corners).all():
        raise ValueError('Short-side grasp needs four reliable predicted corners')
    hull=cv2.convexHull(corners.astype(np.float32),returnPoints=False).ravel()
    if len(hull)!=4: raise ValueError('Predicted corners do not form a convex cloth boundary')
    pixels=corners[hull]
    world=pixels_on_table(pixels,intrinsics,world_camera,height)
    lengths=np.linalg.norm(np.roll(world,-1,axis=0)-world,axis=1)
    order=np.argsort(lengths)
    if (order[0]-order[1])%4!=2 or max(lengths[order[:2]]) > .8*min(lengths[order[2:]]):
        raise ValueError('Cannot distinguish two opposite short edges from corner geometry')
    lines=[np.asarray(line,dtype=float).reshape(-1,2) for line in geometry['outer edge'] if len(line)>=2]
    if not lines: raise ValueError('No predicted outer edge support')
    edge_pixels=np.concatenate(lines)
    candidates=[]
    for i in order[:2]:
        j=(i+1)%4
        samples=pixels[i]+np.linspace(.05,.95,30)[:,None]*(pixels[j]-pixels[i])
        distance=np.linalg.norm(samples[:,None]-edge_pixels[None],axis=2).min(axis=1)
        if np.mean(distance<6.) < .8: continue
        for start,end in ((i,j),(j,i)):
            tangent=pixels[end]-pixels[start];tangent/=np.linalg.norm(tangent)
            normal=np.array([-tangent[1],tangent[0]])
            if normal@(pixels.mean(axis=0)-pixels[start])<0:normal*=-1
            target=np.array([pixels[start],pixels[start]+15*tangent,pixels[start]+15*normal])
            score=np.linalg.norm(world[start,:2]-robot_xy)
            candidates.append(dict(pixels=target,length_m=float(lengths[i]),score=score,
                                   world_edge=world[[start,end]].copy()))
    if not candidates: raise ValueError('Short edges lack predicted outer-boundary support')
    return sorted(candidates,key=lambda item:item['score'])


def inward_offset_segment(edge, inward, distance=.03):
    edge=np.asarray(edge,dtype=float)
    inward=np.asarray(inward,dtype=float).copy()
    if edge.shape!=(2,3) or not np.isfinite(edge).all() or not np.isfinite(inward).all():
        raise ValueError('Expected finite 3D edge endpoints and inward direction')
    tangent=edge[1]-edge[0];tangent[2]=0.
    if np.linalg.norm(tangent)<1e-8:raise ValueError('Degenerate edge')
    tangent/=np.linalg.norm(tangent)
    normal=np.cross([0.,0.,1.],tangent)
    if normal@inward<0:normal*=-1
    if distance<=0:raise ValueError('Offset must be positive')
    return edge+float(distance)*normal
