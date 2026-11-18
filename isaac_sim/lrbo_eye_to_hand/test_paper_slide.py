import unittest
from pathlib import Path
import cv2
import numpy as np
from paper_slide import detect_paper, pixels_on_table, contact_path, support
from edge_tip_path import URDFModel

RATIOS = dict(zip(('robotiq_finger_joint', 'robotiq_left_inner_knuckle_joint',
    'robotiq_left_inner_finger_joint', 'robotiq_right_outer_knuckle_joint',
    'robotiq_right_inner_knuckle_joint', 'robotiq_right_inner_finger_joint'), (1,-1,1,-1,-1,1)))

class PaperTests(unittest.TestCase):
    def test_camera_polygon(self):
        rgb = np.zeros((240,320,3), np.uint8)
        polygon = np.array([[80,40],[230,65],[210,180],[60,155]])
        cv2.fillConvexPoly(rgb, polygon, (0,220,0))
        _, detected = detect_paper(rgb)
        self.assertEqual(len(detected), 4)
        for point in detected:
            self.assertLess(np.min(np.linalg.norm(polygon-point, axis=1)), 3)
        with self.assertRaises(ValueError): detect_paper(np.zeros_like(rgb))

    def test_camera_ray_plane(self):
        camera = np.diag([1.,-1.,-1.,1.]); camera[:3,3] = [.4,0,1.]
        k = np.array([[500,0,320],[0,500,240],[0,0,1.]])
        points = pixels_on_table(np.array([[320,240],[370,240]]), k, camera, .03)
        np.testing.assert_allclose(points, [[.4,0,.03],[.497,0,.03]])

    def test_real_robotiq_contact_during_closure(self):
        model = URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        corners = np.array([[.35,-.1,.0305],[.56,-.1,.0305],[.56,.048,.0305],[.35,.048,.0305]])
        plan = contact_path(model, RATIOS, corners, .03)
        direction = plan['contact'][-1]-plan['contact'][0]
        self.assertAlmostEqual(direction @ (corners[1]-corners[0]), 0., places=9)
        self.assertAlmostEqual(np.linalg.norm(direction), .04)
        np.testing.assert_allclose(plan['rotation'].T @ plan['rotation'], np.eye(3), atol=1e-9)
        for tcp, angle in plan['closure']:
            _, offset = support(model, RATIOS, angle, plan['rotation'], plan['pad'])
            np.testing.assert_allclose(tcp+plan['rotation']@offset, plan['corner'], atol=1e-9)
            values = {name:angle*ratio for name,ratio in RATIOS.items()}
            inverse = np.linalg.inv(model.pose('tool0',values))
            for name, vertices in model._paper_geometry:
                if 'finger' in name or 'knuckle' in name or 'robotiq_140_base' in name:
                    from edge_tip_path import transform_points
                    local = transform_points(inverse@model.pose(name,values),vertices)
                    world = local@plan['rotation'].T+tcp
                    self.assertGreaterEqual(world[:,2].min(), .03-1e-8, name)

if __name__ == '__main__': unittest.main()
