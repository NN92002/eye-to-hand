import unittest
import numpy as np
from fabric_target import select_target

class TargetTests(unittest.TestCase):
    def geometry(self):
        points = [[100.,100.],[300.,100.],[300.,250.],[100.,250.]]
        lines = [np.linspace(a,b,101).tolist() for a,b in zip(points,points[1:]+points[:1])]
        return {'corner':points, 'outer edge':lines, 'inner edge':[]}

    def test_corner_and_normal(self):
        pixels = select_target(self.geometry())
        edge = pixels[1]-pixels[0]; normal=pixels[2]-pixels[0]
        self.assertAlmostEqual(edge@normal,0.,places=8)
        self.assertEqual(pixels.shape,(3,2))

    def test_missing_prediction_rejected(self):
        geometry=self.geometry();geometry['corner']=[]
        with self.assertRaises(ValueError):select_target(geometry)
        geometry=self.geometry();geometry['outer edge']=[]
        with self.assertRaises(ValueError):select_target(geometry)

    def test_unassociated_corner_rejected(self):
        geometry=self.geometry();geometry['corner']=[[10,10]]
        with self.assertRaises(ValueError):select_target(geometry)

    def test_fragmented_edge_rejected(self):
        geometry=self.geometry();geometry['outer edge']=geometry['outer edge'][:1]
        with self.assertRaises(ValueError):select_target(geometry)

if __name__=='__main__':unittest.main()
