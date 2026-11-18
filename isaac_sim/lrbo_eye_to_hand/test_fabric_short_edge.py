import unittest
import numpy as np
from fabric_short_edge import short_edge_targets, inward_offset_segment

class ShortSideTests(unittest.TestCase):
    def test_metric_short_side_normal(self):
        pixels=np.array([[195,178],[445,178],[445,303],[195,303]],float)
        geometry={'corner':pixels.tolist(),'outer edge':[np.linspace(a,b,100).tolist() for a,b in zip(pixels,np.roll(pixels,-1,axis=0))]}
        k=np.array([[500.,0,320],[0,500,240],[0,0,1]])
        camera=np.diag([1.,-1.,-1.,1.]);camera[2,3]=1.
        targets=short_edge_targets(geometry,k,camera,0.,[0,0])
        self.assertEqual(len(targets),4)
        for target in targets:
            self.assertAlmostEqual(target['length_m'],.25)
            p=target['pixels'];edge=p[1]-p[0];normal=p[2]-p[0]
            self.assertAlmostEqual(edge@normal,0.)
            self.assertAlmostEqual(edge[0],0.)

    def test_inward_offset_is_metric_parallel(self):
        edge=np.array([[.2,.1,.03],[.35,.3,.03]])
        tangent=edge[1]-edge[0]
        inward=np.cross([0,0,1],tangent);inward/=np.linalg.norm(inward)
        inset=inward_offset_segment(edge,inward,.03)
        np.testing.assert_allclose(inset-edge,np.tile(.03*inward,(2,1)),atol=1e-12)
        np.testing.assert_allclose(inset[1]-inset[0],tangent,atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(inset[0]-edge[0]),.03)

    def test_incomplete_corners_rejected(self):
        with self.assertRaises(ValueError):short_edge_targets({'corner':[[1,1]],'outer edge':[]},np.eye(3),np.eye(4),0,[0,0])

if __name__=='__main__':unittest.main()
