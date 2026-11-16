"""Real-camera green-edge preview, explicit MoveIt preflight, then explicit execution."""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import select
import sys
import time
import cv2
import numpy as np
from board_capture import tf_matrix
from green_edge import TCP_OFFSET_TOOL0_M,load_calibration,build_preview,segment_green,scene_boxes,selected_edge_index,draw_edge_selection
from edge_motion import EdgeMotion
from edge_live_view import draw_live_view
from gui_ipc import write_bytes,write_status,read_status


def teleop_exists():
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        try:
            if any(Path(x.decode(errors='replace')).name=='uarm_control.py'
                   for x in (folder/'cmdline').read_bytes().split(b'\0') if x):return True
        except OSError:pass
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--ipc-dir',type=Path,required=True)
    p.add_argument('--planning-model',type=Path,required=True)
    p.add_argument('--image',default='/camera/camera/color/image_raw')
    p.add_argument('--info',default='/camera/camera/color/camera_info')
    p.add_argument('--depth',default='/camera/camera/aligned_depth_to_color/image_raw')
    p.add_argument('--base',default='base');p.add_argument('--tool',default='tool0')
    p.add_argument('--edge-index',type=int,default=-1)
    p.add_argument('--clearance',type=float,default=.03);p.add_argument('--tilt',type=float,default=45.)
    p.add_argument('--compensation',type=float,nargs=6,default=[0.]*6,metavar=('X','Y','Z','RX','RY','RZ'))
    p.add_argument('--reverse-tilt',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--edge-speed',type=float,default=1000.,help='Edge tip speed budget, mm/s (0–1000; 0 disables executable planning)')
    p.add_argument('--travel-speed',type=float,default=1000.,help='Approach/retreat tip speed budget, mm/s (0–1000; 0 disables executable planning)')
    p.add_argument('--joint-speed',type=float,default=15.,help='Joint speed budget, deg/s (1–15)')
    p.add_argument('--hue-low',type=int,default=40);p.add_argument('--hue-high',type=int,default=85)
    p.add_argument('--output',type=Path,default=Path('real_robot/edge_tasks'))
    args=p.parse_args()
    if not .01<=args.clearance<=.2 or not 0<args.tilt<90:p.error('Clearance 0.01–0.2m and tilt 0–90deg required')
    if not 0<=args.hue_low<args.hue_high<=179:p.error('Require 0 <= hue-low < hue-high <=179')
    if not (np.isfinite([args.edge_speed,args.travel_speed,args.joint_speed]).all() and
            0<=args.edge_speed<=1000 and 0<=args.travel_speed<=1000 and 1<=args.joint_speed<=15):
        p.error('Edge/travel speed must be 0–1000 mm/s; joint speed 1–15 deg/s')
    base_camera,calibration=load_calibration(args.calibration)
    if calibration['frames']['base']!=args.base:p.error('Calibration base frame mismatch')
    import rclpy
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
    from sensor_msgs.msg import Image,CameraInfo,JointState
    from std_msgs.msg import Bool,Float64
    from tf2_ros import Buffer,TransformListener
    from cv_bridge import CvBridge
    import message_filters
    rclpy.init();node=rclpy.create_node('real_green_edge_task')
    tf_node=rclpy.create_node('real_green_edge_tf');buffer=Buffer()
    listener=TransformListener(buffer,tf_node,spin_thread=True);bridge=CvBridge()
    state={};commands=deque();frame_history=deque(maxlen=30);quit_requested=False;operation_cancel=False
    def pair(color,depth):
        received=time.monotonic();state.update(pair=(color,depth),received=received)
        frame_history.append((received,color,depth))
    rgb=message_filters.Subscriber(node,Image,args.image,qos_profile=qos_profile_sensor_data)
    dep=message_filters.Subscriber(node,Image,args.depth,qos_profile=qos_profile_sensor_data)
    sync=message_filters.ApproximateTimeSynchronizer([rgb,dep],5,.03);sync.registerCallback(pair)
    subs=[node.create_subscription(CameraInfo,args.info,lambda m:state.update(info=m),qos_profile_sensor_data),
        node.create_subscription(JointState,'/joint_states',lambda m:state.update(joint=m,joint_received=time.monotonic()),qos_profile_sensor_data),
        node.create_subscription(Bool,'/io_and_status_controller/robot_program_running',
            lambda m:state.update(program=m.data),QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)),
        node.create_subscription(Float64,'/speed_scaling_state_broadcaster/speed_scaling',
            lambda m:state.update(scaling=m.data,scaling_received=time.monotonic()),1)]
    args.ipc_dir.mkdir(parents=True,exist_ok=True)
    output=args.output/('edge_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));output.mkdir(parents=True)
    (output/'calibration_source.json').write_text(json.dumps(calibration,indent=2))
    def spin(timeout):
        nonlocal quit_requested,operation_cancel
        rclpy.spin_once(node,timeout_sec=timeout)
        if select.select([sys.stdin],[],[],0)[0]:
            line=sys.stdin.readline()
            if not line or line.strip()=='q':quit_requested=True;operation_cancel=True
            elif line.strip()=='s':operation_cancel=True;commands.append('s')
            else:commands.append(line.strip())
    motion=EdgeMotion(node,args.base,args.tool,args.planning_model,spin,lambda:quit_requested or operation_cancel)
    plan=overlay=frozen_mask=frozen_depth=None
    frozen_stamp=None;preview_number=0;planning=None;message='Place one green target, then detect/preview'
    empty_trial=False
    diagnostic_path=None;show_overlays=True;measured_trail=deque(maxlen=150)
    next_display=next_guard=0.;last_display=None
    def planning_progress(count):
        write_status(args.ipc_dir/'status.json',dict(edge_mode=True,ready=False,detected=True,
            image_fresh=time.monotonic()-state.get('received',0)<.5,
            problem=f'Planning collision-checked waypoint {count}',notice=f'Planning waypoint {count}; no movement',
            samples=0,corners=0,reprojection_rms_px=None,session=str(output.resolve()),
            edge_plan=plan,planning=None,busy=True))
    motion.progress=planning_progress
    def current_frame(snapshot=None):
        if 'pair' not in state or 'info' not in state:raise ValueError('Waiting for synchronized RGB-D and CameraInfo')
        received,color,depth=snapshot if snapshot is not None else (state['received'],*state['pair'])
        if time.monotonic()-received>.5:raise ValueError('RGB-D stale')
        info=state['info']
        if color.header.frame_id!=calibration['frames']['camera']:raise ValueError('Camera frame differs from calibration')
        if info.header.frame_id!=color.header.frame_id or (info.width,info.height)!=(color.width,color.height):
            raise ValueError('CameraInfo frame/resolution mismatch')
        if depth.header.frame_id!=color.header.frame_id or (depth.width,depth.height)!=(color.width,color.height):
            raise ValueError('Depth is not aligned to color')
        if info.distortion_model not in ('plumb_bob','rational_polynomial'):raise ValueError('Unsupported distortion model')
        image=bridge.imgmsg_to_cv2(color,'bgr8').copy()
        z=bridge.imgmsg_to_cv2(depth,'passthrough').astype(float)
        if depth.encoding=='16UC1':z*=.001
        elif depth.encoding!='32FC1':raise ValueError('Unsupported depth encoding')
        k=np.asarray(info.k).reshape(3,3);d=np.asarray(info.d)
        if not np.isfinite(k).all() or not np.isfinite(d).all() or min(k[0,0],k[1,1])<=0:
            raise ValueError('Invalid camera intrinsics')
        return image,z,k,d,color
    def unchanged():
        image,z,k,d,color=current_frame()
        mask,_,_=segment_green(image,args.hue_low,args.hue_high)
        intersection=np.count_nonzero((mask>0)&(frozen_mask>0));union=np.count_nonzero((mask>0)|(frozen_mask>0))
        if intersection/max(1,union)<.88:raise ValueError('Target moved/occluded; detect and plan again')
        valid=(mask>0)&(frozen_mask>0)&np.isfinite(z)&np.isfinite(frozen_depth)&(z>.1)&(frozen_depth>.1)
        if valid.sum()<40 or np.median(np.abs(z[valid]-frozen_depth[valid]))>.005:
            raise ValueError('Target depth changed; detect and plan again')
        return image,z,k,d,color
    def hardware_ready():
        if teleop_exists():raise ValueError('Exit U-Arm teleoperation before any edge movement')
        if 'joint' not in state or time.monotonic()-state.get('joint_received',0)>.5:raise ValueError('Joint state stale')
        if not state.get('program') or time.monotonic()-state.get('scaling_received',0)>1 or not .1<state.get('scaling',0)<=100:
            raise ValueError('Need running External Control and nonzero fresh speed scaling')
    try:
        while rclpy.ok() and not quit_requested:
            spin(.01)
            try:
                completion=motion.poll()
                if completion:message=completion;planning=None;print(message,flush=True)
            except Exception as exc:
                message='Motion ended: '+str(exc);planning=None;print(message,flush=True)
            while commands:
                command=commands.popleft()
                try:
                    if command=='s':
                        motion.cancel();message='STOP requested; verify robot stopped';planning=None
                        operation_cancel=False
                    elif command.startswith('o '):
                        show_overlays=command.split()[1]=='1'
                    elif command=='d':
                        if motion.busy():raise ValueError('Stop movement before re-detecting')
                        operation_cancel=False;motion.trajectory=None;planning=None;plan=None;overlay=None;diagnostic_path=None;measured_trail.clear()
                        image,z,k,d,color=current_frame()
                        # Persist raw input even when geometric reconstruction is rejected.
                        diagnostic=output/'latest_detection_input';diagnostic.mkdir(exist_ok=True)
                        cv2.imwrite(str(diagnostic/'color.png'),image)
                        np.savez_compressed(diagnostic/'depth_camera.npz',depth_m=z,camera_matrix=k,
                                            dist_coeffs=d,T_base_camera=base_camera)
                        plan,overlay,frozen_mask=build_preview(image,z,k,d,base_camera,args.edge_index,
                            args.clearance,args.tilt,args.hue_low,args.hue_high,reverse_tilt=args.reverse_tilt,translation_mm=args.compensation[:3],rotation_deg=args.compensation[3:])
                        plan['motion_limits']=dict(edge_speed_m_s=args.edge_speed/1000,travel_speed_m_s=args.travel_speed/1000,joint_speed_rad_s=np.radians(args.joint_speed))
                        frozen_depth=z.copy();frozen_stamp=dict(sec=color.header.stamp.sec,nanosec=color.header.stamp.nanosec)
                        preview_number+=1
                        folder=output/f'preview_{preview_number:03d}';folder.mkdir()
                        cv2.imwrite(str(folder/'color.png'),image);cv2.imwrite(str(folder/'preview.png'),overlay)
                        cv2.imwrite(str(folder/'green_mask.png'),frozen_mask)
                        np.savez_compressed(folder/'depth_camera.npz',depth_m=z,camera_matrix=k,dist_coeffs=d,T_base_camera=base_camera)
                        plan.update(calibration=calibration,image_stamp=frozen_stamp,camera_frame=color.header.frame_id,
                                    base_frame=args.base,tool_frame=args.tool)
                        (folder/'path.json').write_text(json.dumps(plan,indent=2,allow_nan=False))
                        message=f'Preview edge {plan["edge_index"]}: {plan["edge_length_m"]*1000:.1f}mm; clearance {args.clearance*1000:.0f}mm'
                    elif command in ('p','v'):
                        if command=='p' and min(args.edge_speed,args.travel_speed)==0:
                            raise ValueError('Speed is 0: executable planning disabled; set a positive speed and restart task')
                        if motion.busy():raise ValueError('A trajectory is already active')
                        if plan is None:raise ValueError('Detect/preview first')
                        operation_cancel=False;hardware_ready();image,z,k,d,color=unchanged()
                        table,obstacle=scene_boxes(z,frozen_mask,k,d,base_camera)
                        joint=state['joint'];joint_time=Time.from_msg(joint.header.stamp)
                        deadline=time.monotonic()+1.
                        while not buffer.can_transform(args.base,args.tool,joint_time):
                            if quit_requested or operation_cancel:raise ValueError('Planning canceled')
                            if time.monotonic()>deadline:raise ValueError('Waiting for exact joint-time TF timed out')
                            spin(.01)
                        pose=tf_matrix(buffer.lookup_transform(args.base,args.tool,joint_time))
                        if joint.velocity and max(abs(v) for v in joint.velocity)>.02:
                            raise ValueError('Robot still moving; wait before planning')
                        message='Planning: calibrated damped IK + OMPL joint-goal routing; no movement';print(message,flush=True)
                        write_status(args.ipc_dir/'status.json',dict(edge_mode=True,ready=False,detected=True,
                            image_fresh=True,problem=message,notice=message,samples=0,corners=0,
                            reprojection_rms_px=None,session=str(output.resolve()),edge_plan=plan,planning=None,busy=True))
                        if command=='v':
                            planning=None
                            diagnostic=motion.diagnostic_preview(plan,pose,joint)
                            diagnostic_path=diagnostic
                            (output/f'preview_{preview_number:03d}'/'diagnostic_preview.json').write_text(json.dumps(diagnostic,indent=2))
                            points=np.array(diagnostic['tip_path_base_m'])
                            camera=(points-base_camera[:3,3])@base_camera[:3,:3]
                            display=image.copy()
                            for a,b in zip(camera[:-1],camera[1:]):
                                if min(a[2],b[2])<=.1:continue
                                uv=cv2.projectPoints(np.array([a,b]),np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
                                if not np.isfinite(uv).all() or np.max(np.abs(uv))>100000:continue
                                cv2.line(display,tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(uv[1]).astype(int)),(255,0,255),3)
                            cv2.putText(display,'DIAGNOSTIC ONLY - COLLISIONS NOT CHECKED',(12,55),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,0,255),2)
                            overlay=display
                            cv2.imwrite(str(output/f'preview_{preview_number:03d}'/'diagnostic_overlay.png'),overlay)
                            message=f'Diagnostic only: {diagnostic["points"]} points; '+(diagnostic['failure'] or 'IK complete; execution locked')
                            print(message,flush=True)
                            continue
                        diagnostic_path=None
                        planning=motion.prepare(plan,pose,joint,table,obstacle)
                        (output/f'preview_{preview_number:03d}'/'preflight.json').write_text(json.dumps(planning,indent=2))
                        message=f'Preflight OK: {planning["points"]} points, {planning["duration_sec"]:.1f}s continuous timing; execute is a separate action'
                    elif command=='e':
                        if motion.busy():raise ValueError('A trajectory is already active')
                        gate=read_status(args.ipc_dir/'execution_gate.json',max_age=.75)
                        if not gate or not gate.get('allowed'):raise ValueError('GUI execution confirmation missing or stale')
                        operation_cancel=False;hardware_ready()
                        empty_trial=bool(gate.get('empty_trial',False))
                        if empty_trial:
                            current_frame()  # Keep camera freshness checks; retain frozen collision scene.
                        else:unchanged()
                        if state['joint'].velocity and max(abs(v) for v in state['joint'].velocity)>.02:
                            raise ValueError('Robot is moving; wait before execution')
                        latest_x,_=load_calibration(args.calibration)
                        if not np.array_equal(latest_x,base_camera):raise ValueError('Calibration file changed; restart task')
                        message=motion.execute(state['joint'])
                        if empty_trial:message+=' [EMPTY-SPACE TRIAL: frozen path; target-change guard disabled]'
                        (output/f'preview_{preview_number:03d}'/'execution_mode.json').write_text(json.dumps(dict(empty_trial=empty_trial,collision_scene='frozen during preflight')))
                    elif command.startswith('c '):
                        if motion.busy():raise ValueError('Stop motion before changing compensation')
                        values=np.array([float(x) for x in command.split()[1:]])
                        if values.shape!=(6,) or not np.isfinite(values).all() or np.any(np.abs(values[:3])>100) or np.any(np.abs(values[3:])>30):
                            raise ValueError('Compensation must be six values: +/-100mm XYZ and +/-30deg rotations')
                        args.compensation=values.tolist();plan=None;planning=None;overlay=None;motion.trajectory=None;diagnostic_path=None;measured_trail.clear()
                        message='Compensation updated; rebuilding preview, no motion'
                        commands.appendleft('d')
                    elif command.startswith('i '):
                        if motion.busy():raise ValueError('Stop before changing edge')
                        args.edge_index=int(command.split()[1]);plan=None;planning=None;overlay=None;motion.trajectory=None;diagnostic_path=None;measured_trail.clear()
                        message='Edge changed; detect again'
                    else:raise ValueError('Unknown command')
                    print(message,flush=True)
                except Exception as exc:
                    message='Rejected: '+str(exc);print(message,flush=True)
                    if command in ('p','v'):
                        planning=None;motion.trajectory=None
                        diagnostic=dict(error=str(exc),command=command,plan=plan)
                        if 'joint' in state:
                            diagnostic['joint_names']=list(state['joint'].name)
                            diagnostic['joint_positions_rad']=list(state['joint'].position)
                        (output/'latest_planning_failure.json').write_text(json.dumps(diagnostic,indent=2))
            now=time.monotonic()
            if motion.busy() and now>=next_guard:
                try:
                    hardware_ready()
                    if empty_trial:current_frame()
                    else:unchanged()
                except Exception as exc:motion.cancel();message='Stopped: '+str(exc);print(message,flush=True)
                next_guard=now+.2
            if now>=next_display:
                problem='';detected=False;fresh=False;measured_tip=None;image_stamp_ns=None
                try:
                    snapshot=None;measured_pose=None
                    # Prefer the newest fresh image whose exact-time TF exists.
                    # If none is ready, keep live video but omit the measured marker.
                    for candidate in reversed(frame_history):
                        if now-candidate[0]>.5:break
                        stamp=Time.from_msg(candidate[1].header.stamp)
                        if buffer.can_transform(args.base,args.tool,stamp):
                            try:measured_pose=tf_matrix(buffer.lookup_transform(args.base,args.tool,stamp))
                            except Exception:continue
                            snapshot=candidate;break
                    image,z,k,d,color=current_frame(snapshot);fresh=True
                    image_stamp_ns=color.header.stamp.sec*1000000000+color.header.stamp.nanosec
                    if measured_pose is not None:
                        offset=np.array(plan['tip_offset_tool0_m'] if plan else TCP_OFFSET_TOOL0_M)
                        measured_tip=measured_pose[:3,3]+measured_pose[:3,:3]@offset
                        if image_stamp_ns!=last_display:measured_trail.append(measured_tip.tolist())
                        last_display=image_stamp_ns
                    display=draw_live_view(image,k,d,base_camera,plan,planning,diagnostic_path,
                                           measured_tip,list(measured_trail),show_overlays)
                    if plan is not None:detected=True
                    else:
                        try:
                            mask,contour,edges=segment_green(image,args.hue_low,args.hue_high)
                            if show_overlays:
                                selected=selected_edge_index(edges,args.edge_index)
                                display=draw_edge_selection(display,edges,selected)
                            detected=True
                        except ValueError as exc:problem=str(exc)
                except Exception as exc:
                    problem=str(exc);display=np.zeros((480,640,3),np.uint8)
                cv2.putText(display,message[:110],(12,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
                ok,jpeg=cv2.imencode('.jpg',display)
                if ok:write_bytes(args.ipc_dir/'preview.jpg',jpeg.tobytes())
                write_status(args.ipc_dir/'status.json',dict(edge_mode=True,ready=plan is not None and fresh,
                    detected=detected,image_fresh=fresh,problem=problem,notice=message,samples=0,corners=0,
                    reprojection_rms_px=None,session=str(output.resolve()),edge_plan=plan,
                    planning=planning,busy=motion.busy(),live_view=True,image_stamp_ns=image_stamp_ns,
                    tcp_image_time_valid=measured_tip is not None,
                    measured_tip_base_m=measured_tip.tolist() if measured_tip is not None else None))
                next_display=now+.1
    except KeyboardInterrupt:pass
    finally:
        motion.cancel()
        listener.executor.shutdown();listener.dedicated_listener_thread.join();listener.unregister()
        tf_node.destroy_node();node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
