"""Rigid gripper motion around the 30 mm inset cloth-edge axis."""
import numpy as np
from edge_tip_path import unit, rotation_axis_angle
from paper_slide import support


def append_inward_fold(plan,model,multipliers,angle_deg=90.):
    edge=np.asarray(plan['inset_edge_world'],dtype=float)
    axis=unit(edge[1]-edge[0])
    pivot=edge[0]
    tip=np.asarray(plan['corner'],dtype=float)
    derivative=np.cross(axis,tip-pivot)
    sign=1. if derivative[2]>=0 else -1.
    _,offset=support(model,multipliers,.7,plan['rotation'],plan['pad'])
    tcp=[];tips=[];rotations=[]
    if not np.isfinite(angle_deg) or not 0 < angle_deg <= 180:
        raise ValueError('Fold angle must be within (0,180] degrees')
    for angle in np.linspace(0.,sign*np.radians(angle_deg),int(np.ceil(angle_deg))+1):
        turn=rotation_axis_angle(axis,angle)
        rotation=turn@plan['rotation']
        point=pivot+turn@(tip-pivot)
        tips.append(point);rotations.append(rotation);tcp.append(point-rotation@offset)
    plan.update(fold_tip=np.array(tips),fold_tcp=np.array(tcp),fold_rotations=np.array(rotations),
                fold_axis=edge.copy(),fold_angle_deg=float(angle_deg),fold_offset=offset)
    return plan


def mirror_point_across_edge(point,edge):
    """Mirror in the tabletop XY plane, retaining the point's contact height."""
    point=np.asarray(point,dtype=float)
    edge=np.asarray(edge,dtype=float)
    axis=edge[1]-edge[0];axis[2]=0.
    axis=unit(axis)
    origin=edge[0].copy();origin[2]=point[2]
    foot=origin+axis*np.dot(point-origin,axis)
    return 2*foot-point


def append_mirror_fold(plan,model,multipliers,tool_turn_deg=0.,upright_before_transfer=False):
    """Tip traverses a 180-degree arc; independent downward tool pose stays safe."""
    edge=np.asarray(plan['inset_edge_world'],dtype=float).copy()
    tip=np.asarray(plan['corner'],dtype=float)
    edge[:,2]=tip[2]
    axis=unit(edge[1]-edge[0]);pivot=edge[0]
    sign=1. if np.cross(axis,tip-pivot)[2]>=0 else -1.
    transfer_rotation=plan['rotation']
    if upright_before_transfer:
        current_z=unit(transfer_rotation[:,2])
        desired_z=np.array([0.,0.,-1.])
        turn_axis=np.cross(current_z,desired_z)
        angle=np.arccos(np.clip(current_z@desired_z,-1.,1.))
        if np.linalg.norm(turn_axis)<1e-8:
            turn_axis=transfer_rotation[:,0]
        turn_axis=unit(turn_axis)
        upright_rotations=[];upright_tcp=[]
        for fraction in np.linspace(0.,1.,max(2,int(np.ceil(np.degrees(angle)))+1)):
            r=rotation_axis_angle(turn_axis,angle*fraction)@plan['rotation']
            _,offset=support(model,multipliers,.7,r,plan['pad'])
            upright_rotations.append(r);upright_tcp.append(tip-r@offset)
        transfer_rotation=upright_rotations[-1]
        plan.update(upright_rotations=np.array(upright_rotations),upright_tcp=np.array(upright_tcp),
                    upright_tip=np.repeat(tip[None],len(upright_tcp),axis=0),tool_axis_vertical=True)
    tcp=[];tips=[];rotations=[]
    for fraction in np.linspace(0.,1.,181):
        point=pivot+rotation_axis_angle(axis,sign*np.pi*fraction)@(tip-pivot)
        rotation=rotation_axis_angle(axis,sign*np.radians(tool_turn_deg)*fraction)@transfer_rotation
        _,offset=support(model,multipliers,.7,rotation,plan['pad'])
        tips.append(point);rotations.append(rotation);tcp.append(point-rotation@offset)
    plan.update(fold_tip=np.array(tips),fold_tcp=np.array(tcp),fold_rotations=np.array(rotations),
                fold_axis=edge,fold_angle_deg=180.,tool_turn_deg=float(tool_turn_deg),
                mirror_target=mirror_point_across_edge(tip,edge))
    return plan


def append_axis_aimed_fold(plan,model,multipliers,clearance_m=.003):
    """Keep the closure pose along the arc, then rigidly orbit the inset axis.

    Stop at the first closed-gripper geometry clearance boundary. The 60 mm
    mirror point remains a reference, never a promise that the path reaches it.
    """
    from scipy.optimize import brentq
    from edge_tip_path import transform_points
    if not np.isfinite(clearance_m) or clearance_m<=0:
        raise ValueError('Fold clearance must be positive')
    tip=np.asarray(plan['corner'],dtype=float)
    edge=np.asarray(plan['inset_edge_world'],dtype=float).copy();edge[:,2]=tip[2]
    axis=unit(edge[1]-edge[0]);pivot=edge[0]
    if np.cross(axis,tip-pivot)[2]<0:axis=-axis
    r0=np.asarray(plan['rotation'])
    _,offset=support(model,multipliers,.7,r0,plan['pad'])
    def arc(angle):return pivot+rotation_axis_angle(axis,angle)@(tip-pivot)
    def aiming(angle):
        toward=pivot-(arc(angle)-r0@offset)
        toward-=axis*(toward@axis)
        return float(np.cross(r0[:,2],toward)@axis)
    align=None
    grid=np.linspace(0.,np.pi,721)
    for lo,hi in zip(grid[:-1],grid[1:]):
        if aiming(lo)*aiming(hi)>0:continue
        candidate=brentq(aiming,lo,hi,xtol=1e-12)
        toward=pivot-(arc(candidate)-r0@offset);toward-=axis*(toward@axis)
        if r0[:,2]@unit(toward)>1-1e-8:
            align=candidate;break
    if align is None:raise ValueError('Tool +Z cannot aim at inset line along original arc')
    values={name:.7*ratio for name,ratio in multipliers.items()}
    inverse=np.linalg.inv(model.pose('tool0',values))
    vertices=np.concatenate([transform_points(inverse@model.pose(name,values),v)
                             for name,v in model.collision_vertices() if name.startswith('robotiq_')])
    start_tcp=arc(align)-r0@offset
    def rigid(angle):
        turn=rotation_axis_angle(axis,angle-align)
        return pivot+turn@(start_tcp-pivot),turn@r0
    def clearance(angle):
        tcp,r=rigid(angle)
        return float((vertices@r.T+tcp)[:,2].min()-tip[2])
    if clearance(align)<clearance_m:
        raise ValueError('Insufficient gripper clearance when tool Z aims at reference line')
    stop=np.pi
    for lo,hi in zip(np.linspace(align,np.pi,721)[:-1],np.linspace(align,np.pi,721)[1:]):
        if clearance(hi)<clearance_m:
            stop=brentq(lambda a:clearance(a)-clearance_m,lo,hi,xtol=1e-12);break
    first=np.linspace(0,align,max(2,int(np.ceil(np.degrees(align)))+1))
    second=np.linspace(align,stop,max(2,int(np.ceil(np.degrees(stop-align)))+1))[1:]
    tcp=[arc(a)-r0@offset for a in first];rotations=[r0.copy() for _ in first]
    for a in second:
        p,r=rigid(a);tcp.append(p);rotations.append(r)
    angles=np.r_[first,second]
    plan.update(fold_tcp=np.array(tcp),fold_rotations=np.array(rotations),
                fold_tip=np.array([arc(a) for a in angles]),fold_axis=edge,fold_offset=offset,
                fold_phases=['arc to aim reference']*len(first)+['rigid reference rotation']*len(second),
                fold_angles_rad=angles,fold_angle_deg=float(np.degrees(stop)),
                axis_alignment_deg=float(np.degrees(align)),axis_alignment_index=len(first)-1,
                fold_clearance_m=float(clearance_m),axis_aimed_fold=True,
                stopped_before_mirror=bool(stop<np.pi-1e-8),
                mirror_reference=mirror_point_across_edge(tip,edge),fold_stop_point=arc(stop))
    return plan
