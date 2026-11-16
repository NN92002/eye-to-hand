"""Live pixels and calibrated projection checks; no ROS/hardware required."""
import unittest
import numpy as np
from edge_live_view import draw_live_view,projected

class LiveViewTests(unittest.TestCase):
    def setUp(self):
        self.k=np.array([[100.,0,160],[0,100.,120],[0,0,1.]])
        self.d=np.zeros(5);self.x=np.eye(4)
        self.plan=dict(edge_base_m=[[-.2,0,1],[.2,0,1]],
                       tip_base_m=[[-.2,0,1],[.2,0,1]],tool0_base_m=[[-.2,.2,1],[.2,.2,1]])

    def test_each_image_is_live_and_input_is_not_modified(self):
        first=np.full((240,320,3),30,np.uint8);second=np.full_like(first,90)
        a=draw_live_view(first,self.k,self.d,self.x,self.plan)
        b=draw_live_view(second,self.k,self.d,self.x,self.plan)
        np.testing.assert_array_equal(a[200,20],[30,30,30])
        np.testing.assert_array_equal(b[200,20],[90,90,90])
        self.assertTrue(np.all(first==30))

    def test_projection_marker_and_overlay_toggle(self):
        np.testing.assert_allclose(projected([[0,0,1]],self.k,self.d,self.x),[[160,120]])
        image=np.zeros((240,320,3),np.uint8)
        shown=draw_live_view(image,self.k,self.d,self.x,self.plan,measured_tip=[0,0,1])
        self.assertTrue(shown[120,160].any())
        hidden=draw_live_view(image,self.k,self.d,self.x,self.plan,measured_tip=[0,0,1],show_overlays=False)
        self.assertFalse(hidden[120,160].any())

    def test_behind_camera_and_extreme_projection_are_ignored(self):
        image=np.zeros((240,320,3),np.uint8)
        self.plan['tip_base_m']=[[0,0,-1],[1e8,0,1]]
        output=draw_live_view(image,self.k,self.d,self.x,self.plan,measured_tip=[0,0,-1])
        self.assertEqual(output.shape,image.shape)
        self.assertTrue(np.isnan(projected([[0,0,-1]],self.k,self.d,self.x)).all())

if __name__=='__main__':unittest.main()
