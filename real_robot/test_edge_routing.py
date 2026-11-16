"""Offline detour contract checks using real ROS messages, no robot/services."""
import unittest
from types import SimpleNamespace
import numpy as np
from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
from moveit_msgs.srv import GetMotionPlan
from edge_motion import EdgeMotion,sample_joint_path
from uarm_control import JOINTS


def trajectory(rows,names=JOINTS):
    msg=JointTrajectory();msg.joint_names=list(names)
    for row in rows:
        p=JointTrajectoryPoint();p.positions=list(map(float,row));msg.points.append(p)
    return msg


class RoutingTests(unittest.TestCase):
    def test_subdivision_preserves_detour_and_joint_order(self):
        rows=np.array([[0]*6,[.2,-.1,0,0,0,0],[.1,0,0,0,0,0]])
        msg=trajectory(rows[:,::-1],JOINTS[::-1])
        samples=np.array([[0]*6]+sample_joint_path(msg,np.zeros(6)))
        self.assertLessEqual(np.abs(np.diff(samples,axis=0)).max(),np.deg2rad(1)+1e-12)
        self.assertTrue(any(np.allclose(q,rows[1]) for q in samples))
        np.testing.assert_allclose(samples[-1],rows[-1])

    def test_reject_changed_start_empty_and_nonfinite(self):
        for msg in (trajectory([]),trajectory([[.1]*6,[.2]*6]),
                    trajectory([[0]*6,[float('nan')]*6]),trajectory([[0]*6])):
            with self.assertRaises(ValueError):sample_joint_path(msg,np.zeros(6))

    def planner(self,code):
        motion=EdgeMotion.__new__(EdgeMotion);motion.base='base';motion.tool='tool0'
        response=GetMotionPlan.Response();response.motion_plan_response.error_code.val=code
        response.motion_plan_response.trajectory.joint_trajectory=trajectory([[0]*6,[.1]*6])
        captured=[]
        motion.route=SimpleNamespace(call_async=lambda req:captured.append(req) or response)
        motion.wait=lambda future,seconds:future
        motion.solve_pose=lambda xyz,r,seed,**kw:np.array([.1]*6)
        return motion,captured

    def test_damped_joint_goal_uses_ompl_and_exact_seed_without_execution(self):
        motion,captured=self.planner(1)
        result=motion.plan_route(np.zeros(6),[.3,.2,.4],np.eye(3))
        req=captured[0].motion_plan_request
        self.assertEqual(req.pipeline_id,'ompl')
        self.assertEqual(req.planner_id,'RRTConnectkConfigDefault')
        self.assertFalse(req.start_state.is_diff)
        self.assertEqual(req.num_planning_attempts,3)
        goal=req.goal_constraints[0]
        self.assertEqual([c.joint_name for c in goal.joint_constraints],list(JOINTS))
        np.testing.assert_allclose([c.position for c in goal.joint_constraints],[.1]*6)
        self.assertFalse(goal.position_constraints)
        np.testing.assert_allclose(result[-1],[.1]*6)
        # No action client exists on this test object: routing cannot execute.

    def test_already_at_validated_goal_needs_no_detour(self):
        motion,captured=self.planner(1)
        motion.solve_pose=lambda xyz,r,seed:np.asarray(seed)
        result=motion.plan_route(np.zeros(6),[.3,.2,.4],np.eye(3))
        self.assertEqual(result,[])
        self.assertEqual(captured,[])

    def test_planner_failure_does_not_create_a_route(self):
        motion,_=self.planner(-1)
        with self.assertRaisesRegex(ValueError,'no movement'):
            motion.plan_route(np.zeros(6),[.3,.2,.4],np.eye(3))


class FullPreparationTests(unittest.TestCase):
    def test_complete_hybrid_path_and_collision_rejection(self):
        import tempfile
        import xml.etree.ElementTree as ET
        from pathlib import Path
        from unittest.mock import patch
        from moveit_msgs.srv import GetPositionIK,GetStateValidity
        from sensor_msgs.msg import JointState
        root=ET.Element('robot')
        for name in JOINTS:
            joint=ET.SubElement(root,'joint',name=name)
            ET.SubElement(joint,'limit',lower='-6',upper='6')
        def pose(name,mapping):
            result=np.eye(4)
            if name=='tool0':result[:3,3]=[mapping[n] for n in JOINTS[:3]]
            return result
        model=SimpleNamespace(root=root,pose=pose)
        class Client:
            def __init__(self,callback):self.callback=callback
            def wait_for_service(self,**kwargs):return True
            def call_async(self,req):return self.callback(req)
        def solve(req):
            answer=GetPositionIK.Response();answer.error_code.val=1
            point=req.ik_request.pose_stamped.pose.position
            answer.solution.joint_state.name=list(JOINTS)
            answer.solution.joint_state.position=[point.x,point.y,point.z,0.,0.,0.]
            return answer
        blocked=[False]
        def valid(req):
            answer=GetStateValidity.Response();answer.valid=not blocked[0];return answer
        motion=EdgeMotion.__new__(EdgeMotion)
        motion.base='base';motion.tool='tool0';motion.progress=None
        motion.wait=lambda future,seconds:future
        motion.ik=Client(solve);motion.validity=Client(valid)
        motion.route=motion.scene=motion.get_scene=Client(lambda req:None)
        motion.add_scene=lambda *args:None
        motion.solve_pose=lambda xyz,r,seed,**kw:np.r_[xyz,[0.,0.,0.]]
        routes=[]
        def route(seed,xyz,r):
            routes.append(xyz)
            # A real detour with an intermediate y displacement, not a shortcut.
            middle=np.asarray(seed).copy();middle[1]+=.04
            end=np.r_[xyz,[0.,0.,0.]]
            return sample_joint_path(trajectory([seed,middle,end]),seed)
        motion.plan_route=route
        state=JointState();state.name=list(JOINTS);state.position=[.3,0.,.8,0.,0.,0.]
        current=np.eye(4);current[:3,3]=state.position[:3]
        plan=dict(tip_offset_tool0_m=[0,0,0],rotation_base_tool0=np.eye(3).tolist(),
                  tip_base_m=[[.4,0,.3],[.42,0,.3]],tool0_base_m=[[.4,0,.3],[.42,0,.3]])
        with tempfile.TemporaryDirectory() as folder:
            motion.model_path=Path(folder)/'robot.urdf';motion.model_path.touch()
            with patch('edge_motion._geometry.URDFModel',return_value=model):
                report=motion.prepare(plan,current,state,None,None)
                self.assertEqual(len(routes),2)
                # A high starting pose must not force an unreachable high retreat.
                self.assertAlmostEqual(routes[-1][2],.38)
                self.assertEqual([p['phase'] for p in report['detours']],['approach','retreat'])
                positions=np.asarray(report['joint_positions_rad'])
                first,last=report['edge_start_waypoint'],report['edge_end_waypoint']
                np.testing.assert_allclose(positions[first,:3],plan['tip_base_m'][0])
                np.testing.assert_allclose(positions[last,:3],plan['tip_base_m'][-1])
                self.assertTrue(np.allclose(positions[first:last+1,1],0))
                self.assertIsNotNone(motion.trajectory)
                blocked[0]=True
                with self.assertRaisesRegex(ValueError,'collision'):
                    motion.prepare(plan,current,state,None,None)
                self.assertIsNone(motion.trajectory)


if __name__=='__main__':unittest.main()
