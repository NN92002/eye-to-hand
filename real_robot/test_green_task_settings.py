"""Tool tilt changes orientation while keeping the requested tip edge fixed."""
import unittest
import numpy as np
from green_edge import build_preview,tool_model,fit_edge_plane,compensate_tip_path,scene_boxes

class TiltTests(unittest.TestCase):
    def test_compensation_translation_and_midpoint_rotation(self):
        from scipy.spatial.transform import Rotation
        path=np.array([[.3,.2,.1],[.4,.2,.1],[.5,.2,.1]])
        corrected,r,settings=compensate_tip_path(path,np.eye(3),[10,-20,30],[0,0,30])
        pivot=np.array([.4,.2,.1])
        expected=Rotation.from_euler('z',30,degrees=True).as_matrix()
        np.testing.assert_allclose(corrected,(path-pivot)@expected.T+pivot+[.01,-.02,.03])
        np.testing.assert_allclose(r,expected)
        np.testing.assert_allclose(corrected.mean(axis=0),pivot+[.01,-.02,.03])
        np.testing.assert_allclose(np.linalg.norm(corrected[-1]-corrected[0]),.2)
        self.assertEqual(settings['frame'],'base')
        again,_,_=compensate_tip_path(path,np.eye(3),[10,-20,30],[0,0,30])
        np.testing.assert_allclose(again,corrected)
        for xyz,angles in (([101,0,0],[0,0,0]),([0,0,0],[31,0,0]),([float('nan'),0,0],[0,0,0])):
            with self.assertRaises(ValueError):compensate_tip_path(path,np.eye(3),xyz,angles)

    def test_collision_proxy_keeps_positive_padding_without_old_oversize(self):
        depth=np.full((480,640),.8);depth[150:300,240:390]=.6
        mask=np.zeros(depth.shape,np.uint8);mask[150:300,240:390]=255
        k=np.array([[600.,0,320],[0,600.,240],[0,0,1.]])
        x=np.eye(4);x[:3,:3]=np.diag([1.,-1.,-1.]);x[2,3]=.8
        table,obj=scene_boxes(depth,mask,k,np.zeros(5),x)
        self.assertAlmostEqual(table[1][2],.003)
        self.assertAlmostEqual(obj[1][2],.203)
        self.assertLessEqual(obj[0][2],0.)
        self.assertTrue(np.all(obj[1]>obj[0]))

    def test_top_plane_with_30_percent_depth_outliers_is_recovered(self):
        mask=np.zeros((240,320),np.uint8);mask[60:180,80:240]=255
        depth=np.full(mask.shape,.6)
        rng=np.random.default_rng(42);outliers=rng.random(mask.shape)<.3
        depth[outliers]=rng.uniform(.45,.85,outliers.sum())
        k=np.array([[500.,0,160],[0,500.,120],[0,0,1.]])
        edge,quality=fit_edge_plane(depth,mask,[80,60],[239,60],k,np.zeros(5),np.array([0,0,1.]))
        np.testing.assert_allclose(edge[:,2],.6,atol=.001)
        self.assertGreater(quality['inlier_ratio'],.6)
        noisy=rng.uniform(.4,.9,mask.shape)
        with self.assertRaises(ValueError):
            fit_edge_plane(noisy,mask,[80,60],[239,60],k,np.zeros(5),np.array([0,0,1.]))

    def test_clearance_10mm_is_accepted_and_below_is_rejected(self):
        image=np.zeros((480,640,3),np.uint8);image[150:300,240:390]=(0,200,0)
        depth=np.full((480,640),.8);depth[150:300,240:390]=.6
        k=np.array([[600.,0,320],[0,600.,240],[0,0,1.]])
        x=np.eye(4);x[:3,:3]=np.diag([1.,-1.,-1.]);x[2,3]=.8
        plan,_,_=build_preview(image,depth,k,np.zeros(5),x,clearance=.01)
        np.testing.assert_allclose(np.array(plan['tip_base_m'])[:,2],.21,atol=1e-6)
        self.assertEqual(plan['clearance_m'],.01)
        with self.assertRaisesRegex(ValueError,'10–200'):
            build_preview(image,depth,k,np.zeros(5),x,clearance=.009)

    def test_reverse_tilt_flips_horizontal_axis_and_keeps_tip_path(self):
        image=np.zeros((480,640,3),np.uint8);image[150:300,240:390]=(0,200,0)
        depth=np.full((480,640),.8);depth[150:300,240:390]=.6
        k=np.array([[600.,0,320],[0,600.,240],[0,0,1.]])
        x=np.eye(4);x[:3,:3]=np.diag([1.,-1.,-1.]);x[2,3]=.8
        a,_,_=build_preview(image,depth,k,np.zeros(5),x)
        b,_,_=build_preview(image,depth,k,np.zeros(5),x,reverse_tilt=True)
        _,offset,axis,_=tool_model()
        ra=np.array(a['rotation_base_tool0']);rb=np.array(b['rotation_base_tool0'])
        na=ra@axis;nb=rb@axis
        np.testing.assert_allclose(na[:2],-nb[:2],atol=1e-9)
        self.assertAlmostEqual(na[2],-np.sqrt(.5))
        self.assertAlmostEqual(nb[2],na[2])
        np.testing.assert_allclose(a['tip_base_m'],b['tip_base_m'])
        np.testing.assert_allclose(np.array(b['tool0_base_m'])+rb@offset,b['tip_base_m'])
        self.assertTrue(b['reverse_tilt'])

if __name__=='__main__':unittest.main()
