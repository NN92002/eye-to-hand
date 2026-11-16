"""Start planning-only MoveIt using the actual driver's calibrated robot description."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import yaml
from green_edge import augment_robot_description


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir',type=Path,required=True)
    parser.add_argument('--description-topic',default='/robot_description')
    parser.add_argument('--ik-solver',choices=('kdl','trac_ik','pick_ik'),default='kdl')
    args=parser.parse_args()
    solver=dict(kdl='kdl_kinematics_plugin/KDLKinematicsPlugin',
                trac_ik='trac_ik_kinematics_plugin/TRAC_IKKinematicsPlugin',
                pick_ik='pick_ik/PickIkPlugin')[args.ik_solver]
    solver_options={}
    if args.ik_solver=='trac_ik': solver_options['solve_type']='Distance'
    if args.ik_solver=='pick_ik':
        solver_options.update(mode='local',minimal_displacement_weight=.001,
                              position_threshold=.001,orientation_threshold=.005)
    import rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy
    from std_msgs.msg import String
    rclpy.init();node=rclpy.create_node('edge_planner_model_loader');received=[]
    sub=node.create_subscription(String,args.description_topic,lambda m:received.append(m.data),
        QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    deadline=time.monotonic()+20
    try:
        while not received and time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
        if not received: raise RuntimeError('No live robot_description; start UR driver first')
        urdf,srdf=augment_robot_description(received[-1])
    finally:
        node.destroy_node();rclpy.shutdown()
    args.runtime_dir.mkdir(parents=True,exist_ok=True)
    (args.runtime_dir/'robot.urdf').write_text(urdf)
    parameters=dict(robot_description=urdf,robot_description_semantic=srdf,
        robot_description_kinematics=dict(ur_manipulator=dict(
            kinematics_solver=solver,**solver_options,
            kinematics_solver_timeout=.1,kinematics_solver_search_resolution=.005)),
        robot_description_planning=dict(joint_limits={name:dict(has_acceleration_limits=True,max_acceleration=.3)
            for name in ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint',
                         'wrist_1_joint','wrist_2_joint','wrist_3_joint')}),
        planning_pipelines=['ompl'],default_planning_pipeline='ompl',
        ompl=dict(planning_plugin='ompl_interface/OMPLPlanner',
            request_adapters='default_planner_request_adapters/FixWorkspaceBounds '
                'default_planner_request_adapters/FixStartStateBounds '
                'default_planner_request_adapters/FixStartStateCollision '
                'default_planner_request_adapters/AddTimeOptimalParameterization',
            start_state_max_bounds_error=.05,
            planner_configs=dict(RRTConnectkConfigDefault=dict(type='geometric::RRTConnect',range=.1)),
            ur_manipulator=dict(planner_configs=['RRTConnectkConfigDefault'])),
        allow_trajectory_execution=False,publish_robot_description=False,
        disable_capabilities='move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction',
        publish_robot_description_semantic=True,use_sim_time=False,
        publish_planning_scene=True,publish_geometry_updates=True,
        publish_state_updates=True,publish_transforms_updates=True)
    filename=args.runtime_dir/'move_group.yaml'
    filename.write_text(yaml.safe_dump({'/move_group':{'ros__parameters':parameters}}))
    print('Planning-only MoveIt; live calibrated arm + same closed gripper collision geometry.',flush=True)
    from ament_index_python.packages import get_package_prefix
    executable=Path(get_package_prefix('moveit_ros_move_group'))/'lib/moveit_ros_move_group/move_group'
    # This machine's MoveIt plugin unload path segfaults on normal ROS shutdown.
    # Isolate the planning-only worker and reap it without running plugin destructors.
    # It has no execution capabilities; robot cancellation is owned by edge_motion.
    child=subprocess.Popen([str(executable),'--ros-args','--params-file',str(filename)],start_new_session=True)
    def stop_planner(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop_planner)
    try:
        raise SystemExit(child.wait())
    except KeyboardInterrupt:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGKILL)
            child.wait(timeout=3)
        print('Planning-only worker reaped; skipped affected MoveIt plugin shutdown path.',flush=True)


if __name__=='__main__':main()
