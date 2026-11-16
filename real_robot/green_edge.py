"""Green silhouette edge -> measured depth plane -> base-frame closed-tip path.

No Isaac or ROS runtime is imported. The tool model is read from the same URDF
and pure geometry implementation used by the earlier simulation.
"""
import copy
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from core import validate_transform

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT/'isaac_sim/lrbo_eye_to_hand'
_spec = importlib.util.spec_from_file_location('_edge_sim_geometry', SIM/'edge_tip_path.py')
_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_geometry)
MULTIPLIERS = dict(robotiq_finger_joint=1., robotiq_left_inner_knuckle_joint=-1.,
    robotiq_left_inner_finger_joint=1., robotiq_right_outer_knuckle_joint=-1.,
    robotiq_right_inner_knuckle_joint=-1., robotiq_right_inner_finger_joint=1.)
MODEL_PATH = ROOT/'isaac_sim/ur5e_robotiq_2f140.urdf'
TCP_OFFSET_TOOL0_M = (0.0, 0.0, 0.230)
TCP_SOURCE = 'Manual TCP adjustment: reference 250 mm minus 20 mm = local +Z 230 mm; not physically measured'


def tool_model():
    model = _geometry.URDFModel(MODEL_PATH)
    _, axis, roll, _ = model.closed_tip(MULTIPLIERS)
    return model, np.array(TCP_OFFSET_TOOL0_M), axis, roll


def load_calibration(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    if 'preliminary_candidate_T_base_camera' in doc:
        matrix = doc['preliminary_candidate_T_base_camera']
        frames = doc['frames']
        quality = doc['preliminary_internal_consistency']
        preliminary = True
    else:
        matrix = doc['T_base_camera']
        frames = dict(base=doc['base_frame'], camera=doc['camera_frame'])
        quality = {k:doc.get(k) for k in ('closure_translation_rms_mm','closure_rotation_rms_deg')}
        preliminary = True  # A result file is not proof of independent validation.
    return validate_transform(matrix), dict(path=str(path.resolve()), frames=frames,
        quality=quality, independently_validated=False, preliminary=preliminary)


def rays(pixels, k, d):
    xy = cv2.undistortPoints(np.asarray(pixels,np.float64).reshape(-1,1,2),k,d).reshape(-1,2)
    return np.column_stack((xy,np.ones(len(xy))))


def segment_green(image, hue_low=40, hue_high=85):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([hue_low,80,35],np.uint8),np.array([hue_high,255,255],np.uint8))
    kernel=np.ones((3,3),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=2)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contours=sorted([c for c in contours if cv2.contourArea(c)>=400],key=cv2.contourArea,reverse=True)
    if not contours: raise ValueError('No sufficiently large green target')
    if len(contours)>1 and cv2.contourArea(contours[1])>.5*cv2.contourArea(contours[0]):
        raise ValueError('Multiple similar green targets; leave one target in view')
    contour=contours[0]
    vertices=cv2.approxPolyDP(contour,.015*cv2.arcLength(contour,True),True).reshape(-1,2)
    if not 4<=len(vertices)<=8: raise ValueError('Green contour is not a clear square/cube silhouette')
    edges=[]
    for i in range(len(vertices)):
        p1,p2=vertices[i],vertices[(i+1)%len(vertices)]
        length=np.linalg.norm(p2-p1)
        if length>=20:
            if tuple(p1)>tuple(p2): p1,p2=p2,p1
            edges.append(dict(p1=p1,p2=p2,length_px=float(length)))
    edges.sort(key=lambda e:(-e['length_px'],tuple(e['p1']),tuple(e['p2'])))
    selected=np.zeros_like(mask);cv2.drawContours(selected,[contour],-1,255,cv2.FILLED)
    return cv2.bitwise_and(mask,selected),contour,edges


def selected_edge_index(edges, requested=-1):
    if requested == -1:
        return min(range(len(edges)),key=lambda i:(float((edges[i]['p1'][1]+edges[i]['p2'][1])/2),-edges[i]['length_px']))
    if not 0 <= requested < len(edges):
        raise ValueError(f'Only {len(edges)} visible silhouette edges')
    return requested


def draw_edge_selection(image, edges, selected):
    overlay=image.copy()
    for i,edge in enumerate(edges):
        p1,p2=tuple(edge['p1']),tuple(edge['p2'])
        chosen=i == selected
        color=(0,0,255) if chosen else (0,255,255)
        cv2.line(overlay,p1,p2,color,5 if chosen else 1)
        if chosen:
            for point in (p1,p2):cv2.circle(overlay,point,6,(255,255,255),2)
        center=np.rint((edge['p1'].astype(float)+edge['p2'])/2).astype(int)
        anchor=(int(center[0])+8,int(center[1])-10)
        label=f'SELECTED #{i}' if chosen else str(i)
        cv2.putText(overlay,label,anchor,cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),4)
        cv2.putText(overlay,label,anchor,cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
    return overlay


def fit_edge_plane(depth, mask, first, second, k, d, expected_normal=None):
    first,second=np.asarray(first,float),np.asarray(second,float)
    delta=second-first;length=np.linalg.norm(delta);tangent=delta/length
    interior=cv2.erode(mask,np.ones((5,5),np.uint8))>0
    ys,xs=np.nonzero(interior & np.isfinite(depth) & (depth>.1) & (depth<3.))
    uv=np.column_stack((xs,ys)).astype(float)
    along=(uv-first)@tangent
    across=np.abs((uv-first)@np.array([-tangent[1],tangent[0]]))
    # Use a wider interior patch: a thin depth strip poorly constrains the
    # plane normal and can rotate toward a near-parallel ray intersection.
    band=min(40.,max(14.,length*.30))
    use=(along>=-4)&(along<=length+4)&(across<=band)
    uv=uv[use];z=depth[ys[use],xs[use]]
    if len(z)<40: raise ValueError('Insufficient valid interior depth near selected edge')
    if len(z)>1200:
        indices=np.linspace(0,len(z)-1,1200).astype(int);uv,z=uv[indices],z[indices]
    xyz=rays(uv,k,d)*z[:,None]
    rng=np.random.default_rng(0);best=None
    for _ in range(300):
        p=xyz[rng.choice(len(xyz),3,replace=False)]
        n=np.cross(p[1]-p[0],p[2]-p[0]);norm=np.linalg.norm(n)
        if norm<1e-10: continue
        n/=norm
        if expected_normal is not None and abs(n@expected_normal)<np.cos(np.radians(25)):
            continue
        offset=-n@p[0]
        residual=np.abs(xyz@n+offset);inside=residual<=.003
        score=int(inside.sum())
        if best is None or score>best[0]: best=(score,inside)
    if best is None or best[0]<60 or best[0]<.60*len(xyz):
        ratio=0. if best is None else best[0]/len(xyz)
        raise ValueError(f'Insufficient top-surface depth support: {ratio:.0%}; need 60% within 3mm')
    inside=best[1];points=xyz[inside];center=points.mean(axis=0)
    _,spread,vt=np.linalg.svd(points-center,full_matrices=False);n=vt[-1];offset=-n@center
    error=np.abs(points@n+offset)
    if spread[1]/np.sqrt(len(points))<.002:
        raise ValueError('Depth support is too narrow to estimate a stable plane')
    if np.sqrt(np.mean(error**2))>.003:
        raise ValueError('Refined top plane RMS exceeds 3mm')
    # Require measured support near both ends; do not extrapolate from a middle patch.
    if any(np.min(np.linalg.norm(uv[inside]-p,axis=1))>20 for p in (first,second)):
        raise ValueError('Depth support missing at one endpoint')
    rr=rays([first,second],k,d);den=rr@n
    if np.any(np.abs(den)<.1): raise ValueError('Edge rays are nearly parallel to surface')
    endpoint_z=-offset/den
    if np.any((endpoint_z<=.1)|(endpoint_z>=3)): raise ValueError('Invalid plane-intersection depth')
    return rr*endpoint_z[:,None],dict(inlier_ratio=float(inside.mean()),points=len(points),
        minimum_inlier_ratio=.60,plane_policy='top-normal-guided RANSAC',
        plane_rms_m=float(np.sqrt(np.mean(error**2))),normal_camera=n.tolist(),offset_m=float(offset))


def compensate_tip_path(tip,rotation,translation_mm=(0,0,0),rotation_deg=(0,0,0)):
    translation=np.asarray(translation_mm,float);angles=np.asarray(rotation_deg,float)
    if translation.shape!=(3,) or angles.shape!=(3,) or not np.isfinite(np.r_[translation,angles]).all():
        raise ValueError('Compensation requires finite XYZ and RxRyRz values')
    if np.any(np.abs(translation)>100) or np.any(np.abs(angles)>30):
        raise ValueError('Compensation limited to +/-100mm and +/-30deg per Base axis')
    tip=np.asarray(tip,float);pivot=(tip[0]+tip[-1])/2
    correction=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
    corrected=(tip-pivot)@correction.T+pivot+translation/1000
    settings=dict(frame='base',translation_mm=translation.tolist(),rotation_xyz_deg=angles.tolist(),
                  pivot_base_m=pivot.tolist(),convention='fixed Base axes: Rz @ Ry @ Rx; rotate about tip-path midpoint, then translate')
    return corrected,correction@rotation,settings


def build_preview(image,depth,k,d,base_camera,edge_index=-1,clearance=.05,tilt_deg=45.,hue_low=40,hue_high=85,reverse_tilt=False,translation_mm=(0,0,0),rotation_deg=(0,0,0)):
    if depth.shape!=image.shape[:2]: raise ValueError('Depth must be aligned to RGB')
    if not .01<=clearance<=.2: raise ValueError('Initial non-contact clearance must be 10–200 mm')
    mask,contour,edges=segment_green(image,hue_low,hue_high)
    automatic_top = edge_index == -1
    edge_index=selected_edge_index(edges,edge_index)
    selected=edges[edge_index]
    x=validate_transform(base_camera)
    camera,quality=fit_edge_plane(depth,mask,selected['p1'],selected['p2'],k,d,expected_normal=x[:3,:3].T@np.array([0.,0.,1.]))
    edge=camera@x[:3,:3].T+x[:3,3]
    length=float(np.linalg.norm(edge[1]-edge[0]))
    if not .02<=length<=.30: raise ValueError(f'Implausible edge length {length*1000:.1f}mm')
    normal=x[:3,:3]@np.array(quality['normal_camera'])
    if normal[2]<0: normal=-normal
    if normal[2]<np.cos(np.radians(25)):
        raise ValueError(f'Selected plane tilt {np.degrees(np.arccos(np.clip(normal[2],-1,1))):.1f} deg exceeds 25 deg; check depth and camera-to-base calibration')
    model,offset,axis,roll=tool_model()
    rotation,_,_=_geometry.tool_orientation(edge[1]-edge[0],np.array([0.,0.,1.]),axis,roll,
                                          tilt_deg,toward=edge.mean(axis=0) if reverse_tilt else -edge.mean(axis=0))
    unit=(edge[1]-edge[0])/length
    endpoints=np.stack([edge[0]+.005*unit,edge[1]-.005*unit])
    tip=_geometry.linear_path(endpoints[0]+[0,0,clearance],endpoints[1]+[0,0,clearance],.002)
    nominal_tip=tip.copy();nominal_rotation=rotation.copy()
    tip,rotation,compensation=compensate_tip_path(tip,rotation,translation_mm,rotation_deg)
    tcp=tip-rotation@offset
    if np.any(np.linalg.norm(tip[:,:2],axis=1)>.95) or np.any((tip[:,2]<.02)|(tip[:,2]>1.1)):
        raise ValueError('Tip path outside initial workspace (radius 0.95m, Z 0.02–1.1m)')
    if np.any(np.linalg.norm(tcp[:,:2],axis=1)>.95) or np.any((tcp[:,2]<.02)|(tcp[:,2]>1.3)):
        raise ValueError('Tool0 path outside initial workspace')
    overlay=draw_edge_selection(image,edges,edge_index)
    for points,color in ((tip,(255,255,0)),(tcp,(0,150,255))):
        cam=(points-x[:3,3])@x[:3,:3]
        if np.all(cam[:,2]>0):
            uv=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
            cv2.polylines(overlay,[np.rint(uv).astype(np.int32)],False,color,2)
    text='Base comp mm '+str(compensation['translation_mm'])+' deg '+str(compensation['rotation_xyz_deg'])
    cv2.putText(overlay,text,(12,80),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
    # Direction of the actual tip path, projected into the camera image.
    tip_cam=(tip-x[:3,3])@x[:3,:3]
    if np.all(tip_cam[:,2]>0):
        uv=cv2.projectPoints(tip_cam,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
        cv2.arrowedLine(overlay,tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(uv[-1]).astype(int)),(255,255,0),3,tipLength=.15)
        cv2.putText(overlay,'TIP START -> END',tuple(np.rint(uv[0]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),2)
    plan=dict(selection_mode='image_top' if automatic_top else 'manual',edge_index=edge_index,edge_count=len(edges),edge_uv=np.array([selected['p1'],selected['p2']]).tolist(),
        edge_camera_m=camera.tolist(),edge_base_m=edge.tolist(),tip_base_m=tip.tolist(),
        tool0_base_m=tcp.tolist(),rotation_base_tool0=rotation.tolist(),tip_offset_tool0_m=offset.tolist(),
        clearance_m=clearance,tilt_deg=tilt_deg,reverse_tilt=bool(reverse_tilt),edge_length_m=length,depth_quality=quality,
        tool_model=str(MODEL_PATH),tcp_source=TCP_SOURCE,tool_assumption='Robotiq 2F-140 closed collision model; TCP local +Z 230 mm',
        compensation=compensation,nominal_tip_base_m=nominal_tip.tolist(),
        nominal_rotation_base_tool0=nominal_rotation.tolist(),motion_executed=False)
    return plan,overlay,mask


def augment_robot_description(live_description):
    """Add exact closed-tool collision geometry to the live calibrated arm URDF."""
    model,offset,_,_=tool_model();root=ET.fromstring(live_description)
    if root.find("link[@name='tool0']") is None: raise ValueError('Live robot has no tool0')
    tool=ET.SubElement(root,'link',name='edge_closed_gripper')
    values={name:.7*ratio for name,ratio in MULTIPLIERS.items()}
    tcp=model.pose('tool0',values)
    for name,link in model.links.items():
        if not name.startswith('robotiq'): continue
        for source in link.findall('collision'):
            collision=copy.deepcopy(source)
            pose=np.linalg.inv(tcp)@model.pose(name,values)@model.origin(source)
            origin=collision.find('origin')
            if origin is None: origin=ET.SubElement(collision,'origin')
            origin.set('xyz',' '.join(map(str,pose[:3,3])))
            origin.set('rpy',' '.join(map(str,Rotation.from_matrix(pose[:3,:3]).as_euler('xyz'))))
            for mesh in collision.findall('geometry/mesh'):
                filename=mesh.get('filename')
                if filename.startswith('package://robotiq_description/'):
                    file=ROOT/'src/robotiq_ros/grippers/robotiq_description'/filename.split('package://robotiq_description/')[1]
                    if not file.is_file(): raise ValueError('Missing tool collision mesh: '+str(file))
                    mesh.set('filename','file://'+str(file))
            tool.append(collision)
    joint=ET.SubElement(root,'joint',name='edge_closed_gripper_mount',type='fixed')
    ET.SubElement(joint,'parent',link='tool0');ET.SubElement(joint,'child',link='edge_closed_gripper')
    semantic=ET.Element('robot',name=root.get('name'))
    group=ET.SubElement(semantic,'group',name='ur_manipulator')
    ET.SubElement(group,'chain',base_link='base_link',tip_link='tool0')
    srdf=ET.parse(ROOT/'.local/ur_driver_src/ur_moveit_config/srdf/ur_macro.srdf.xacro').getroot()
    for element in srdf.iter('disable_collisions'):
        item=copy.deepcopy(element)
        for key,value in item.attrib.items(): item.set(key,value.replace('${prefix}',''))
        semantic.append(item)
    for name in ('tool0','flange','wrist_3_link'):
        ET.SubElement(semantic,'disable_collisions',link1=name,link2='edge_closed_gripper',reason='Adjacent tool mount')
    return ET.tostring(root,encoding='unicode'),ET.tostring(semantic,encoding='unicode')


def scene_boxes(depth,mask,k,d,base_camera):
    """Measured horizontal table and conservative object proxies for first hover test."""
    ys,xs=np.mgrid[0:depth.shape[0]:10,0:depth.shape[1]:10]
    uv=np.column_stack((xs.ravel(),ys.ravel()));z=depth[ys,xs].ravel()
    good=np.isfinite(z)&(z>.1)&(z<3.)
    uv,z=uv[good],z[good]
    camera=rays(uv,k,d)*z[:,None]
    base=camera@base_camera[:3,:3].T+base_camera[:3,3]
    nongreen=mask[uv[:,1].astype(int),uv[:,0].astype(int)]==0
    use=nongreen&(np.linalg.norm(base[:,:2],axis=1)<1.1)&(np.abs(base[:,2])<.20)
    table_points=base[use]
    if len(table_points)<50: raise ValueError('Insufficient measured table background near robot base height')
    hist,edges=np.histogram(table_points[:,2],bins=np.arange(-.20,.21,.01))
    index=int(hist.argmax());z0=(edges[index]+edges[index+1])/2
    table_points=table_points[np.abs(table_points[:,2]-z0)<.012]
    if len(table_points)<40: raise ValueError('No reliable horizontal table depth')
    z0=float(np.median(table_points[:,2]))
    if np.sqrt(np.mean((table_points[:,2]-z0)**2))>.007:
        raise ValueError('Table is not reliably horizontal in base frame')
    lo=np.percentile(table_points,2,axis=0)-[.02,.02,0]
    hi=np.percentile(table_points,98,axis=0)+[.02,.02,0]
    lo[2]=z0-.20;hi[2]=z0+.003
    green=base[~nongreen]
    if len(green)<20: raise ValueError('Insufficient green object depth for collision proxy')
    objlo=np.percentile(green,1,axis=0)-[.005,.005,.003]
    objhi=np.percentile(green,99,axis=0)+[.005,.005,.003]
    objlo[2]=min(objlo[2],z0)
    return (lo,hi),(objlo,objhi)
