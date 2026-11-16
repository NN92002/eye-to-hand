"""Explicit whole-path collision planning and slow execution for green-edge preview."""
import math
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from green_edge import _geometry,TCP_OFFSET_TOOL0_M
from uarm_control import JOINTS


def retime(positions, velocity=.08, acceleration=.15, *, tip_positions=None, tip_speed=.005):
    q=np.asarray(positions,float)
    if q.ndim!=2 or q.shape[1]!=6 or len(q)<2 or not np.isfinite(q).all(): raise ValueError('Invalid planned joints')
    if not np.isfinite([velocity,acceleration,tip_speed]).all() or min(velocity,acceleration,tip_speed)<=0:
        raise ValueError('Timing limits must be positive and finite')
    jump=np.max(np.abs(np.diff(q,axis=0)),axis=1)
    if np.any(jump>math.radians(8)): raise ValueError('IK branch jump exceeds 8 degrees')
    dt=np.maximum.reduce([np.full(len(jump),.1),2*jump/velocity,3*np.sqrt(jump/acceleration)])
    if tip_positions is not None:
        tip=np.asarray(tip_positions,float)
        if tip.shape!=(len(q),3) or not np.isfinite(tip).all():
            raise ValueError('Invalid tip samples')
        dt=np.maximum(dt,2*np.linalg.norm(np.diff(tip,axis=0),axis=1)/tip_speed)
    return np.concatenate(([0.],np.cumsum(dt)))


def retime_task(positions,tip_positions,first,last,limits):
    edge=float(limits.get('edge_speed_m_s',.005))
    travel=float(limits.get('travel_speed_m_s',.005))
    joint=float(limits.get('joint_speed_rad_s',.08))
    if not np.isfinite([edge,travel,joint]).all() or not (0<edge<=1. and 0<travel<=1. and math.radians(1)<=joint<=math.radians(15)):
        raise ValueError('Executable path requires positive edge/travel speed up to 1000 mm/s and joint speed 1–15 deg/s; 0 disables motion')
    times=retime(positions,velocity=joint)
    dt=np.diff(times);distance=np.linalg.norm(np.diff(np.asarray(tip_positions),axis=0),axis=1)
    if not 0<=first<=last<len(positions):raise ValueError('Invalid edge segment indices')
    speeds=np.full(len(dt),travel);speeds[first:last]=edge
    dt=np.maximum(dt,2*distance/speeds)
    return np.r_[0.,np.cumsum(dt)]


def continuous_task_timing(positions,tip_positions,first,last,limits):
    """C1 cubic Hermite path; analytic joint velocity/acceleration bounds."""
    q=np.asarray(positions,float);tips=np.asarray(tip_positions,float)
    # Reuse the bounds/input validation of the conservative stop-at-each-point path.
    stop_dt=np.diff(retime_task(q,tips,first,last,limits))
    velocity=float(limits.get('joint_speed_rad_s',.08))
    edge=float(limits.get('edge_speed_m_s',.005));travel=float(limits.get('travel_speed_m_s',.005))
    dq=np.diff(q,axis=0);speeds=np.full(len(dq),travel);speeds[first:last]=edge
    dt=np.maximum.reduce([.5*stop_dt,np.full(len(dq),.03),1.5*np.max(np.abs(dq),axis=1)/velocity,
                          1.5*np.linalg.norm(np.diff(tips,axis=0),axis=1)/speeds])
    def build(hs):
        slopes=dq/hs[:,None];v=np.zeros_like(q)
        for i in range(1,len(q)-1):
            if i in (first,last):continue
            same=slopes[i-1]*slopes[i]>0
            w1=2*hs[i]+hs[i-1];w2=hs[i]+2*hs[i-1]
            v[i,same]=(w1+w2)/(w1/slopes[i-1,same]+w2/slopes[i,same])
        coeff=[];factors=[]
        for i,h in enumerate(hs):
            aa=2*q[i]-2*q[i+1]+(v[i]+v[i+1])*h
            bb=-3*q[i]+3*q[i+1]-(2*v[i]+v[i+1])*h
            cc=v[i]*h
            values=[np.abs(cc/h),np.abs((3*aa+2*bb+cc)/h)]
            u=np.divide(-bb,3*aa,out=np.zeros_like(bb),where=np.abs(aa)>1e-14)
            inside=(u>0)&(u<1)
            values.append(np.where(inside,np.abs((3*aa*u*u+2*bb*u+cc)/h),0))
            peak_v=float(np.max(values))
            peak_a=float(np.max(np.abs(np.r_[2*bb,6*aa+2*bb])))/h**2
            factors.append(max(1.,peak_v/velocity,np.sqrt(peak_a/.15)))
            coeff.append((aa,bb,cc,q[i]))
        return v,np.asarray(coeff),np.asarray(factors)
    # Stretch only constrained segments, then recompute their shared tangents.
    # A single short corner must not slow every other segment of the trajectory.
    for _ in range(5):
        v,coeff,factors=build(dt)
        if factors.max()<=1.00001:break
        dt*=np.where(factors>1.,factors*1.02,1.)
    v,coeff,factors=build(dt)
    scale=max(1.,float(factors.max()))*1.01
    dt*=scale;v/=scale
    return np.r_[0.,np.cumsum(dt)],v,coeff,speeds


def evaluate_cubic(coeff,u):
    aa,bb,cc,dd=coeff
    return ((aa*u+bb)*u+cc)*u+dd


def sample_joint_path(trajectory, start, max_step=math.radians(1)):
    """Preserve planner angle winding; subdivide without inventing wrapped shortcuts."""
    names=list(trajectory.joint_names)
    if len(set(names))!=len(names) or any(n not in names for n in JOINTS):
        raise ValueError('Incomplete/duplicate planner joint names')
    if not trajectory.points: raise ValueError('Planner returned an empty path')
    indices=[names.index(n) for n in JOINTS]
    previous=np.asarray(start,float)
    result=[]
    for index,point in enumerate(trajectory.points):
        if len(point.positions)!=len(names): raise ValueError('Malformed planner waypoint')
        q=np.asarray(point.positions,float)[indices]
        if not np.isfinite(q).all(): raise ValueError('Non-finite planner waypoint')
        if index==0:
            if np.max(np.abs(q-previous))>.001:
                raise ValueError('Planner changed requested start state')
            continue
        count=max(1,int(np.ceil(np.max(np.abs(q-previous))/max_step)))
        for alpha in np.linspace(0,1,count+1)[1:]:
            result.append((previous+alpha*(q-previous)).tolist())
        previous=q
    if not result: raise ValueError('Planner returned no motion')
    return result


class EdgeMotion:
    def __init__(self,node,base,tool,model_path,spin,stop_requested):
        from moveit_msgs.srv import GetPositionIK,GetStateValidity,ApplyPlanningScene,GetPlanningScene,GetMotionPlan
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        self.node,self.base,self.tool=node,base,tool
        self.model_path=Path(model_path)
        self.spin,self.stop_requested=spin,stop_requested
        self.route=node.create_client(GetMotionPlan,'/plan_kinematic_path')
        self.ik=node.create_client(GetPositionIK,'/compute_ik')
        self.validity=node.create_client(GetStateValidity,'/check_state_validity')
        self.scene=node.create_client(ApplyPlanningScene,'/apply_planning_scene')
        self.get_scene=node.create_client(GetPlanningScene,'/get_planning_scene')
        self.action=ActionClient(node,FollowJointTrajectory,
            '/scaled_joint_trajectory_controller/follow_joint_trajectory')
        self.trajectory=self.start_joints=self.plan=None
        self.goal=self.acceptance=None
        self.cancel_future=None
        self.completed=None
        self.planned_at=0
        self.progress=None

    def wait(self,future,seconds):
        deadline=time.monotonic()+seconds
        while not future.done():
            if self.stop_requested(): raise ValueError('Planning canceled')
            if time.monotonic()>deadline: raise ValueError('MoveIt service timed out')
            self.spin(.02)
        return future.result()

    def add_scene(self,table,obstacle):
        from moveit_msgs.srv import ApplyPlanningScene
        from moveit_msgs.msg import CollisionObject,AllowedCollisionEntry,PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene
        from shape_msgs.msg import SolidPrimitive
        from geometry_msgs.msg import Pose
        request=ApplyPlanningScene.Request();request.scene.is_diff=True
        for name,lower,upper in [('edge_table',*table),('edge_green_object',*obstacle)]:
            obj=CollisionObject();obj.header.frame_id=self.base;obj.id=name;obj.operation=CollisionObject.ADD
            primitive=SolidPrimitive();primitive.type=SolidPrimitive.BOX
            primitive.dimensions=list(map(float,np.asarray(upper)-np.asarray(lower)))
            if min(primitive.dimensions)<=0: raise ValueError('Invalid obstacle geometry')
            pose=Pose();center=(np.array(lower)+np.array(upper))/2
            pose.position.x,pose.position.y,pose.position.z=map(float,center);pose.orientation.w=1.
            obj.primitives=[primitive];obj.primitive_poses=[pose]
            request.scene.world.collision_objects.append(obj)
        # Robot base is mounted on the table; only its static mounting links may touch it.
        query=GetPlanningScene.Request();query.components.components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        acm=self.wait(self.get_scene.call_async(query),5).scene.allowed_collision_matrix
        for name in ('edge_table','base_link','base_link_inertia'):
            if name not in acm.entry_names:
                for row in acm.entry_values: row.enabled.append(False)
                acm.entry_names.append(name)
                acm.entry_values.append(AllowedCollisionEntry(enabled=[False]*len(acm.entry_names)))
        i=acm.entry_names.index('edge_table')
        for name in ('base_link','base_link_inertia'):
            j=acm.entry_names.index(name);acm.entry_values[i].enabled[j]=True;acm.entry_values[j].enabled[i]=True
        request.scene.allowed_collision_matrix=acm
        response=self.wait(self.scene.call_async(request),5)
        if not response.success: raise ValueError('Failed to apply table/object collision scene')

    def solve_pose(self,xyz,rotation,seed,check_collision=True):
        from damped_ik import DampedIK
        from moveit_msgs.srv import GetStateValidity
        if getattr(self,'damped_solver',None) is None:
            self.damped_solver=DampedIK(self.model_path,tcp=(0.,0.,0.))
        target=np.eye(4);target[:3,3]=xyz;target[:3,:3]=rotation
        contacts=[]
        def acceptable(q):
            req=GetStateValidity.Request();req.group_name='ur_manipulator'
            req.robot_state.joint_state.name=list(JOINTS);req.robot_state.joint_state.position=q.tolist()
            response=self.wait(self.validity.call_async(req),3)
            contacts.extend(c.contact_body_1+'/'+c.contact_body_2 for c in response.contacts)
            return response.valid
        result=self.damped_solver.solve(target,np.asarray(seed),timeout=2.,max_iterations=120,
                                        accept=acceptable if check_collision else None)
        if not result.success:
            detail='; collisions='+','.join(sorted(set(contacts))) if contacts else ''
            raise ValueError(f'Damped IK has no accepted solution: position={result.position_error_m*1000:.2f}mm, rotation={math.degrees(result.rotation_error_rad):.2f}deg'+detail)
        return result.q

    def plan_route(self,seed,xyz,rotation):
        """Multi-seed damped IK target, followed by collision-checked joint-space routing."""
        from moveit_msgs.srv import GetMotionPlan
        from moveit_msgs.msg import Constraints,JointConstraint
        from shape_msgs.msg import SolidPrimitive
        from geometry_msgs.msg import Pose
        request=GetMotionPlan.Request();req=request.motion_plan_request
        req.group_name='ur_manipulator';req.pipeline_id='ompl'
        req.planner_id='RRTConnectkConfigDefault'
        req.num_planning_attempts=3;req.allowed_planning_time=8.
        req.max_velocity_scaling_factor=.05;req.max_acceleration_scaling_factor=.05
        req.start_state.is_diff=False
        req.start_state.joint_state.name=list(JOINTS)
        req.start_state.joint_state.position=list(map(float,seed))
        req.workspace_parameters.header.frame_id=self.base
        req.workspace_parameters.min_corner.x=-1.2
        req.workspace_parameters.min_corner.y=-1.2
        req.workspace_parameters.min_corner.z=-.3
        req.workspace_parameters.max_corner.x=1.2
        req.workspace_parameters.max_corner.y=1.2
        req.workspace_parameters.max_corner.z=1.5
        goal_q=self.solve_pose(xyz,rotation,seed)
        if np.max(np.abs(goal_q-np.asarray(seed))) < 1e-7:
            return []  # Already at the validated goal; no detour segment is needed.
        constraints=Constraints()
        for name,value in zip(JOINTS,goal_q):
            item=JointConstraint();item.joint_name=name;item.position=float(value)
            item.tolerance_above=item.tolerance_below=.0001;item.weight=1.
            constraints.joint_constraints.append(item)
        req.goal_constraints=[constraints]
        response=self.wait(self.route.call_async(request),30).motion_plan_response
        if response.error_code.val!=1:
            raise ValueError(f'Collision-free detour planning failed (code={response.error_code.val}); no movement')
        return sample_joint_path(response.trajectory.joint_trajectory,seed)

    def prepare(self,plan,current_pose,joint_state,table,obstacle):
        from moveit_msgs.srv import GetPositionIK,GetStateValidity
        from geometry_msgs.msg import Pose
        from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        self.trajectory=None
        if not all(client.wait_for_service(timeout_sec=.5) for client in
                   (self.ik,self.route,self.validity,self.scene,self.get_scene)):
            raise ValueError('Start the planning-only MoveIt process first')
        if not self.model_path.is_file(): raise ValueError('Planning robot model unavailable')
        model=_geometry.URDFModel(self.model_path)
        limits={}
        for name in JOINTS:
            joint=next(j for j in model.root.findall('joint') if j.get('name')==name)
            limit=joint.find('limit')
            if limit is None: raise ValueError('Missing URDF joint limits: '+name)
            limits[name]=(float(limit.get('lower','-inf')),float(limit.get('upper','inf')))
        values=dict(zip(joint_state.name,joint_state.position))
        if any(name not in values or not math.isfinite(values[name]) for name in JOINTS): raise ValueError('Incomplete joint state')
        fk=np.linalg.inv(model.pose(self.base,values))@model.pose(self.tool,values)
        if np.linalg.norm(fk[:3,3]-current_pose[:3,3])>.002 or np.linalg.norm(
                Rotation.from_matrix(fk[:3,:3]@current_pose[:3,:3].T).as_rotvec())>math.radians(.5):
            raise ValueError('MoveIt model FK does not match live TF; no movement allowed')
        self.add_scene(table,obstacle)
        offset=np.array(plan['tip_offset_tool0_m']);rotation=np.array(plan['rotation_base_tool0'])
        tip=np.array(plan['tip_base_m']);tcp=np.array(plan['tool0_base_m'])
        current_tip=current_pose[:3,3]+current_pose[:3,:3]@offset
        # Retreat above the work surface, rather than copying the starting
        # height at a far-away XY position that can lie outside reach.
        safe_z=float(tip[:,2].max())+.08
        if safe_z>1.1: raise ValueError('Retreat lift outside workspace')
        posttip=tip[-1].copy();posttip[2]=safe_z
        # Free-space approach directly to the edge start, rather than forcing
        # a vertical lift from the current pose. Only the work segment is linear.
        sequence=[(point,rotation) for point in tcp]
        sequence.append((posttip-rotation@offset,rotation))
        initial=np.array([values[n] for n in JOINTS])
        positions=[initial.tolist()]
        edge_start_index=edge_end_index=None
        previous_pose=current_pose.copy();seed=initial.copy()
        deadline=time.monotonic()+90;next_progress=0.
        def valid(q):
            request=GetStateValidity.Request();request.group_name='ur_manipulator'
            request.robot_state.joint_state.name=list(JOINTS)
            request.robot_state.joint_state.position=list(map(float,q))
            if not self.wait(self.validity.call_async(request),3).valid:
                raise ValueError('Full-path collision check failed; no movement')
        valid(seed)
        # Query dense, collision-aware IK ourselves. The Humble Cartesian service's
        # built-in time parameterizer can smooth away corners before returning
        # samples; preserving these exact waypoints avoids that geometry change.
        route_phases=[]
        for phase,(xyz,r) in enumerate(sequence):
            if phase in (0,len(sequence)-1):
                try:routed=self.plan_route(seed,xyz,r)
                except ValueError as exc:
                    stage='approach' if phase==0 else 'retreat'
                    raise ValueError(f'{stage} route failed at tool0 base mm={np.round(xyz*1000,1).tolist()}: {exc}') from exc
                for q in routed:
                    if time.monotonic()>deadline: raise ValueError('Full path planning exceeded 90s')
                    q=np.asarray(q)
                    for alpha in (.25,.5,.75,1.): valid(seed+alpha*(q-seed))
                    positions.append(q.tolist());seed=q
                    if self.progress: self.progress(len(positions))
                mapping=dict(zip(JOINTS,seed))
                solved=np.linalg.inv(model.pose(self.base,mapping))@model.pose(self.tool,mapping)
                if np.linalg.norm(solved[:3,3]-xyz)>.002 or np.linalg.norm(
                        Rotation.from_matrix(solved[:3,:3]@r.T).as_rotvec())>math.radians(.5):
                    raise ValueError('Detour endpoint fails FK pose check')
                route_phases.append(dict(phase='approach' if phase==0 else 'retreat',points=len(routed)))
                previous_pose=solved.copy()
                if phase==0: edge_start_index=len(positions)-1
                continue
            relative=Rotation.from_matrix(previous_pose[:3,:3].T@r).as_rotvec()
            count=max(1,int(np.ceil(np.linalg.norm(xyz-previous_pose[:3,3])/.002)),
                      int(np.ceil(np.linalg.norm(relative)/math.radians(.5))))
            for fraction in np.linspace(0,1,count+1)[1:]:
                if time.monotonic()>deadline:raise ValueError('Full path planning exceeded 90s')
                point=previous_pose[:3,3]+fraction*(xyz-previous_pose[:3,3])
                orientation=previous_pose[:3,:3]@Rotation.from_rotvec(fraction*relative).as_matrix()
                try:q=self.solve_pose(point,orientation,seed)
                except ValueError as exc:
                    raise ValueError(f'{exc}; phase={phase}, progress={fraction:.3f}; no trajectory created') from exc
                if not np.isfinite(q).all(): raise ValueError('Non-finite IK solution')
                # Select an equivalent angle near the previous branch, within the
                # actual URDF limits (not a simulator-specific sign convention).
                for i,name in enumerate(JOINTS):
                    lower,upper=limits[name]
                    choices=[q[i]+2*math.pi*k for k in range(-2,3) if lower<=q[i]+2*math.pi*k<=upper]
                    if not choices:raise ValueError('IK joint limit violation')
                    q[i]=min(choices,key=lambda x:abs(x-seed[i]))
                if np.max(np.abs(q-seed))>math.radians(8):raise ValueError('IK branch jump exceeds 8 degrees')
                mapping=dict(zip(JOINTS,q))
                solved=np.linalg.inv(model.pose(self.base,mapping))@model.pose(self.tool,mapping)
                if np.linalg.norm(solved[:3,3]-point)>.002 or np.linalg.norm(
                        Rotation.from_matrix(solved[:3,:3]@orientation.T).as_rotvec())>math.radians(.5):
                    raise ValueError('IK solution FK differs from requested pose by >2mm/0.5deg')
                # Check the selected equivalent solution too, not only the solver's raw angles.
                for alpha in (.25,.5,.75,1.):valid(seed+alpha*(q-seed))
                positions.append(q.tolist());seed=q
                if self.progress and time.monotonic()>=next_progress:
                    self.progress(len(positions));next_progress=time.monotonic()+.25
            previous_pose[:3,3]=xyz;previous_pose[:3,:3]=r
            if phase==len(sequence)-2:edge_end_index=len(positions)-1
        trajectory=JointTrajectory()
        # Validate model limits and conservative tip workspace along the full returned path.
        tip_samples=[]
        rotation_samples=[]
        for index,q in enumerate(positions):
            # Check the same joint line used by zero-endpoint quintic execution.
            if index:
                for alpha in (.25,.5,.75):
                    intermediate=np.asarray(positions[index-1])+alpha*(np.asarray(q)-positions[index-1])
                    mapping=dict(zip(JOINTS,intermediate))
                    pose=np.linalg.inv(model.pose(self.base,mapping))@model.pose(self.tool,mapping)
                    xyz=pose[:3,3]+pose[:3,:3]@offset
                    if xyz[2]<.02 or xyz[2]>1.1 or np.linalg.norm(xyz[:2])>.95:
                        raise ValueError('Interpolated detour/tool tip leaves workspace')
            mapping=dict(zip(JOINTS,q))
            for name,value in mapping.items():
                lower,upper=limits[name]
                if not lower<=value<=upper:
                    raise ValueError('Planned joint violates URDF limits')
            pose=np.linalg.inv(model.pose(self.base,mapping))@model.pose(self.tool,mapping)
            actual_tip=pose[:3,3]+pose[:3,:3]@offset
            tip_samples.append(actual_tip);rotation_samples.append(pose[:3,:3])
            if actual_tip[2]<.02 or actual_tip[2]>1.1 or np.linalg.norm(actual_tip[:2])>.95:
                raise ValueError('Planned approach/tool tip leaves workspace')
        tip_samples=np.array(tip_samples)
        first,last=edge_start_index,edge_end_index
        if first is None or last is None:raise ValueError('Missing edge traversal phase')
        if last<first or np.linalg.norm(tip_samples[first]-tip[0])>.003 or np.linalg.norm(tip_samples[last]-tip[-1])>.003:
            raise ValueError('Returned trajectory does not reach both edge endpoints within 3mm')
        delta=tip[-1]-tip[0];length2=float(delta@delta)
        if length2<1e-8: raise ValueError('Edge path is too short')
        for index in range(first,last+1):
            if np.linalg.norm(Rotation.from_matrix(rotation_samples[index]@rotation.T).as_rotvec())>math.radians(1):
                raise ValueError('Tool orientation changed along edge')
            # The new timing follows the same joint segment with a common quintic
            # scalar. Check intermediate configurations, not only service samples.
            fractions=(0.,.25,.5,.75) if index<last else (0.,)
            for fraction in fractions:
                q=np.asarray(positions[index])
                if index<last:q=q+fraction*(np.asarray(positions[index+1])-q)
                mapping=dict(zip(JOINTS,q));pose=np.linalg.inv(model.pose(self.base,mapping))@model.pose(self.tool,mapping)
                point=pose[:3,3]+pose[:3,:3]@offset
                fraction_on_edge=np.clip((point-tip[0])@delta/length2,0,1)
                if np.linalg.norm(point-(tip[0]+fraction_on_edge*delta))>.003:
                    raise ValueError('Joint interpolation deviates from tip edge path by >3mm')
        # One vectorized pass; no repeated FK or O(N^2) suffix updates.
        motion_limits=plan.get('motion_limits',{})
        old_times=retime_task(positions,tip_samples,first,last,motion_limits)
        times,velocities,cubics,segment_speeds=continuous_task_timing(positions,tip_samples,first,last,motion_limits)
        # Hermite curves differ from joint lines. Recheck the actual executed
        # interpolation at <=0.25 degree joint travel and at least quarter points.
        tip_speed_factor=1.;checked_curve_samples=0
        for index,coeff in enumerate(cubics):
            h=times[index+1]-times[index]
            aa,bb,cc,dd=coeff
            derivative_bound=np.max(3*np.abs(aa)+2*np.abs(bb)+np.abs(cc))
            count=max(4,int(np.ceil(derivative_bound/math.radians(.25))))
            previous_tip=None;previous_u=None
            for u in np.linspace(0.,1.,count+1):
                q=evaluate_cubic(coeff,u);valid(q);checked_curve_samples+=1
                mapping=dict(zip(JOINTS,q));pose=np.linalg.inv(model.pose(self.base,mapping))@model.pose(self.tool,mapping)
                point=pose[:3,3]+pose[:3,:3]@offset
                if point[2]<.02 or point[2]>1.1 or np.linalg.norm(point[:2])>.95:
                    raise ValueError('Continuous path tip leaves workspace')
                for name,value in mapping.items():
                    if not limits[name][0]<=value<=limits[name][1]:raise ValueError('Continuous path exceeds joint limits')
                if first<=index<last:
                    fraction_on_edge=np.clip((point-tip[0])@delta/length2,0,1)
                    if np.linalg.norm(point-(tip[0]+fraction_on_edge*delta))>.003:
                        raise ValueError('Continuous path deviates from edge by >3mm')
                    if np.linalg.norm(Rotation.from_matrix(pose[:3,:3]@rotation.T).as_rotvec())>math.radians(1):
                        raise ValueError('Continuous path tool orientation differs by >1deg')
                if previous_tip is not None:
                    measured_speed=np.linalg.norm(point-previous_tip)/((u-previous_u)*h)
                    tip_speed_factor=max(tip_speed_factor,1.1*measured_speed/segment_speeds[index])
                previous_tip=point;previous_u=u
                if self.progress and time.monotonic()>=next_progress:
                    self.progress(len(positions)+checked_curve_samples);next_progress=time.monotonic()+.25
        # Uniform scaling leaves each cubic's spatial curve unchanged.
        times*=tip_speed_factor;velocities/=tip_speed_factor
        trajectory.joint_names=list(JOINTS);trajectory.points=[]
        for q,v,t in zip(positions,velocities,times):
            point=JointTrajectoryPoint();point.positions=list(map(float,q))
            point.velocities=list(map(float,v));point.accelerations=[]
            point.time_from_start=Duration(sec=int(t),nanosec=int(t%1*1e9));trajectory.points.append(point)
        trajectory.header.stamp.sec=trajectory.header.stamp.nanosec=0
        self.trajectory=trajectory;self.start_joints=initial;self.plan=plan;self.planned_at=time.monotonic()
        return dict(points=len(positions),duration_sec=float(times[-1]),cartesian_fraction=1.,
                    timing='continuous cubic Hermite; stops at task phase boundaries',
                    previous_stop_go_duration_sec=float(old_times[-1]),
                    continuous_curve_checked_samples=checked_curve_samples,
                    edge_start_waypoint=first,edge_end_waypoint=last,
                    method='calibrated multi-seed damped IK + OMPL joint-goal approach/retreat + dense Cartesian edge',
                    detours=route_phases,joint_positions_rad=positions,
                    tip_path_base_m=tip_samples.tolist(),
                    tip_nominal_speed_m_s=motion_limits.get('edge_speed_m_s',.005),
                    travel_nominal_speed_m_s=motion_limits.get('travel_speed_m_s',.005),
                    joint_nominal_speed_rad_s=motion_limits.get('joint_speed_rad_s',.08),
                    obstacles='depth-derived conservative table/object boxes; not a complete environment map')

    def diagnostic_preview(self,plan,current_pose,joint_state):
        """Collision-disabled IK visualization only; never construct an executable trajectory."""
        from moveit_msgs.srv import GetPositionIK
        from builtin_interfaces.msg import Duration
        self.trajectory=None
        if not self.ik.wait_for_service(timeout_sec=.5):raise ValueError('IK service unavailable')
        model=_geometry.URDFModel(self.model_path)
        values=dict(zip(joint_state.name,joint_state.position))
        seed=np.array([values[n] for n in JOINTS])
        offset=np.array(plan['tip_offset_tool0_m']);rotation=np.array(plan['rotation_base_tool0'])
        targets=np.array(plan['tool0_base_m']);tip=np.array(plan['tip_base_m'])
        seed=np.array(seed);points=[(current_pose[:3,3]+current_pose[:3,:3]@offset).tolist()]
        reason='';deadline=time.monotonic()+90
        try:
            # Match the actual approach's joint-space nature; do not force a
            # Cartesian chord through an unreachable intermediate pose.
            goal=self.solve_pose(targets[0],rotation,seed,check_collision=False)
            count=max(1,int(np.ceil(np.max(np.abs(goal-seed))/math.radians(1))))
            initial=seed.copy()
            for fraction in np.linspace(0,1,count+1)[1:]:
                q=initial+fraction*(goal-initial)
                solved=dict(zip(JOINTS,q));fk=np.linalg.inv(model.pose(self.base,solved))@model.pose(self.tool,solved)
                points.append((fk[:3,3]+fk[:3,:3]@offset).tolist())
                if self.progress:self.progress(len(points))
            seed=goal;previous=targets[0].copy()
            for target in targets[1:]:
                count=max(1,int(np.ceil(np.linalg.norm(target-previous)/.002)))
                for fraction in np.linspace(0,1,count+1)[1:]:
                    if time.monotonic()>deadline:raise ValueError('Diagnostic timeout')
                    xyz=previous+fraction*(target-previous)
                    q=self.solve_pose(xyz,rotation,seed,check_collision=False)
                    if np.max(np.abs(q-seed))>math.radians(8):raise ValueError('Diagnostic edge branch jump exceeds 8 degrees')
                    solved=dict(zip(JOINTS,q));fk=np.linalg.inv(model.pose(self.base,solved))@model.pose(self.tool,solved)
                    points.append((fk[:3,3]+fk[:3,:3]@offset).tolist());seed=q
                    if self.progress:self.progress(len(points))
                previous=target.copy()
        except ValueError as exc:reason=str(exc)
        return dict(diagnostic_only=True,executable=False,collision_checked=False,
                    complete=not bool(reason),failure=reason,points=len(points),
                    tip_path_base_m=points,method='unchecked joint-interpolated approach + Cartesian edge; damped/trust-region IK; no trajectory created')

    def execute(self,joint_state):
        from control_msgs.action import FollowJointTrajectory
        if self.trajectory is None: raise ValueError('No complete preflight trajectory')
        if self.plan is None or not np.allclose(self.plan.get('tip_offset_tool0_m',[]),TCP_OFFSET_TOOL0_M,rtol=0,atol=1e-9):
            raise ValueError('TCP setting changed; detect and plan again')
        if time.monotonic()-self.planned_at>60: raise ValueError('Plan expired; detect and plan again')
        values=dict(zip(joint_state.name,joint_state.position))
        if any(name not in values for name in JOINTS) or np.max(np.abs(
                np.array([values[n] for n in JOINTS])-self.start_joints))>.01:
            raise ValueError('Robot moved since planning; re-plan')
        if not self.action.wait_for_server(timeout_sec=.5): raise ValueError('UR trajectory action unavailable')
        goal=FollowJointTrajectory.Goal();goal.trajectory=self.trajectory
        self.acceptance=self.action.send_goal_async(goal)
        return 'Trajectory request sent; waiting for acceptance'

    def poll(self):
        if self.acceptance is not None and self.acceptance.done():
            self.goal=self.acceptance.result();self.acceptance=None
            if not self.goal.accepted: self.goal=None;raise ValueError('UR rejected edge trajectory')
            self.completed=self.goal.get_result_async()
        if self.completed is not None and self.completed.done():
            response=self.completed.result();self.completed=None;self.goal=None
            self.trajectory=None
            if response.status!=4 or response.result.error_code!=0:
                raise ValueError('Edge trajectory stopped/failed: '+response.result.error_string)
            return 'Completed; lifted away from edge'
        return None

    def busy(self): return self.acceptance is not None or self.goal is not None

    def cancel(self):
        if self.acceptance is not None:
            # Account for a goal whose acceptance response has not arrived yet.
            deadline=time.monotonic()+2
            while not self.acceptance.done() and time.monotonic()<deadline:self.spin(.02)
            if self.acceptance.done():self.goal=self.acceptance.result();self.acceptance=None
        if self.goal is not None and self.goal.accepted:
            future=self.goal.cancel_goal_async()
            deadline=time.monotonic()+2
            while not future.done() and time.monotonic()<deadline:self.spin(.02)
        self.trajectory=None
