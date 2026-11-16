"""Numerical correctness and rejection checks; no hardware or ROS required."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from damped_ik import DampedIK
from green_edge import MODEL_PATH,TCP_OFFSET_TOOL0_M
from uarm_control import JOINTS

class DampedTests(unittest.TestCase):
    def setUp(self):
        self.solver=DampedIK(MODEL_PATH)
        self.q=np.array([.3,-1.4,1.7,-1.6,1.2,.2])

    def test_cached_chain_matches_original_fk(self):
        for q in (self.q,self.q+.1,self.q-.1):
            v=dict(zip(JOINTS,q));m=self.solver.model
            original=np.linalg.inv(m.pose('base',v))@m.pose('tool0',v)
            original[:3,3]+=original[:3,:3]@np.array(TCP_OFFSET_TOOL0_M)
            np.testing.assert_allclose(self.solver.fk(q),original,atol=1e-10)

    def test_roundtrip_and_small_motion(self):
        target=self.solver.fk(self.q)
        result=self.solver.solve(target,self.q)
        self.assertTrue(result.success)
        target[:3,3]+=[.003,.002,.001]
        target[:3,:3]=Rotation.from_rotvec([.01,0,0]).as_matrix()@target[:3,:3]
        result=self.solver.solve(target,self.q,timeout=.5)
        self.assertTrue(result.success)
        self.assertLessEqual(result.position_error_m,.001)
        self.assertLessEqual(result.rotation_error_rad,np.radians(.5))
        self.assertTrue(np.all(result.q>=self.solver.lower))
        self.assertTrue(np.all(result.q<=self.solver.upper))

    def test_collision_rejected_candidates_cannot_succeed(self):
        target=self.solver.fk(self.q);seen=[]
        result=self.solver.solve(target,self.q,timeout=.1,accept=lambda q:seen.append(q) or False)
        self.assertTrue(seen)
        self.assertFalse(result.success)

    def test_recorded_edge_target_converges_from_folded_start(self):
        solver=DampedIK(MODEL_PATH,tcp=(0,0,0))
        target=np.eye(4)
        target[:3,3]=[-.481124165,.451933542,.323117208]
        target[:3,:3]=[[.4430975006,-.7793132938,.4430975006],
                       [-.5510577147,-.6266344948,-.5510577147],
                       [.7071067812,0.,-.7071067812]]
        seed=np.radians([134.18,-28.18,-117.53,-69.26,93.95,-.60])
        result=solver.solve(target,seed,timeout=2.,max_iterations=120)
        self.assertTrue(result.success,(result.position_error_m,result.rotation_error_rad))
        actual=solver.fk(result.q)
        self.assertLess(np.linalg.norm(actual[:3,3]-target[:3,3]),.001)

    def test_unreachable_pose_and_bad_input(self):
        target=self.solver.fk(self.q);target[:3,3]=[5,5,5]
        result=self.solver.solve(target,self.q,timeout=.1)
        self.assertFalse(result.success)
        with self.assertRaises(ValueError):self.solver.solve(np.full((4,4),np.nan),self.q)
        target=np.eye(4);target[0,0]=2
        with self.assertRaises(ValueError):self.solver.solve(target,self.q)

if __name__=='__main__':unittest.main()
