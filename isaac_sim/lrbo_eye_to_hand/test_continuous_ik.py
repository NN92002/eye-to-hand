import unittest
from pathlib import Path
import numpy as np
from continuous_ik import solve_pose
from edge_tip_path import URDFModel,ARM_JOINTS

class ContinuousTests(unittest.TestCase):
    def test_real_ur5_keeps_wrist_branch_across_pi(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        def fk(q):
            t=model.pose('tool0',dict(zip(ARM_JOINTS,q)))
            return t[:3,3],t[:3,:3]
        seed=np.radians([20,-100,110,-90,-80,181.])
        target=seed.copy();target[-1]+=np.radians(.5)
        position,rotation=fk(target)
        solution=solve_pose(fk,position,rotation,seed,np.full(6,-2*np.pi),np.full(6,2*np.pi),max_delta=np.radians(8))
        self.assertLess(max(abs(solution-seed)),np.radians(8))
        self.assertGreater(solution[-1],np.pi)
        np.testing.assert_allclose(fk(solution)[0],position,atol=.0002)

    def test_unreachable_target_rejected(self):
        def fk(q):return np.array([q[0],0,0]),np.eye(3)
        with self.assertRaises(ValueError):solve_pose(fk,np.array([2.,0,0]),np.eye(3),np.zeros(1),[-1.],[1.],max_delta=.1)

if __name__=='__main__':unittest.main()
