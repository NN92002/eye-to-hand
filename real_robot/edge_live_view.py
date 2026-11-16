"""Draw frozen plans on a fresh camera image; no hardware access or commands."""
import cv2
import numpy as np


def projected(points,k,d,base_camera):
    points=np.asarray(points,float).reshape(-1,3)
    camera=(points-base_camera[:3,3])@base_camera[:3,:3]
    pixels=np.full((len(points),2),np.nan)
    valid=np.isfinite(camera).all(axis=1)&(camera[:,2]>.05)
    if valid.any():pixels[valid]=cv2.projectPoints(camera[valid],np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
    return pixels


def draw_live_view(image,k,d,base_camera,plan=None,planning=None,diagnostic=None,measured_tip=None,trail=(),show_overlays=True):
    output=image.copy();height,width=image.shape[:2]
    def line(points,color,thickness=2):
        uv=projected(points,k,d,base_camera)
        for a,b in zip(uv[:-1],uv[1:]):
            if not np.isfinite([a,b]).all() or np.max(np.abs([a,b]))>1e6:continue
            start,end=tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int))
            ok,start,end=cv2.clipLine((0,0,width,height),start,end)
            if ok:cv2.line(output,start,end,color,thickness)
    if show_overlays:
        if plan:
            line(plan['edge_base_m'],(0,0,255),3)
            line(plan['tip_base_m'],(255,255,0),3)
            line(plan['tool0_base_m'],(0,150,255),1)
        if planning and planning.get('tip_path_base_m'):
            line(planning['tip_path_base_m'],(255,160,0),1)
        if diagnostic and diagnostic.get('tip_path_base_m'):
            line(diagnostic['tip_path_base_m'],(255,0,255),2)
            cv2.putText(output,'DIAGNOSTIC PATH - NOT EXECUTABLE',(12,75),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,0,255),2)
        if len(trail)>1:line(trail,(0,210,0),2)
        if measured_tip is not None:
            uv=projected([measured_tip],k,d,base_camera)[0]
            if np.isfinite(uv).all() and -20<=uv[0]<width+20 and -20<=uv[1]<height+20:
                pt=tuple(np.rint(uv).astype(int))
                cv2.circle(output,pt,8,(0,255,0),2);cv2.drawMarker(output,pt,(255,255,255),cv2.MARKER_CROSS,20,2)
                cv2.putText(output,'TF TCP', (max(0,pt[0]+10),max(15,pt[1]-10)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),2)
        text='LIVE | cyan: work path | blue: full plan | green: TF-projected TCP'
        if measured_tip is None:text+=' (TF unavailable)'
    else:text='LIVE CAMERA | overlays hidden'
    cv2.putText(output,text,(12,50),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    return output
