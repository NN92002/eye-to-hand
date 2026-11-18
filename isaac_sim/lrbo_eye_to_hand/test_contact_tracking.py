import unittest
from pathlib import Path
import numpy as np
from contact_tracking import measured_pad_contact
from edge_tip_path import URDFModel,ARM_JOINTS,transform_points
from test_paper_slide import RATIOS

class TrackingTests(unittest.TestCase):
    def test_independent_gripper_link_angle_changes_measured_height(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        names=list(ARM_JOINTS)+list(RATIOS)
        joints=np.r_[np.radians([0,-90,90,-90,-90,0]),np.zeros(6)]
        pad='robotiq_right_inner_finger_pad'
        first=measured_pad_contact(model,names,joints,np.eye(4),pad)
        joints[names.index('robotiq_right_inner_finger_joint')]=.02
        second=measured_pad_contact(model,names,joints,np.eye(4),pad)
        self.assertGreater(np.linalg.norm(second-first),.0001)
        expected=transform_points(model.pose(pad,dict(zip(names,joints))),model._contact_pad_vertices[pad])[:,2].min()
        self.assertAlmostEqual(second[2],expected)

if __name__=='__main__':unittest.main()
