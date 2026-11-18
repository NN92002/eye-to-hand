import unittest
import numpy as np
from fabric_overlay import draw_vectors, vector_geometry, project_world, draw_path

class OverlayTests(unittest.TestCase):
    def test_straight_skeleton_becomes_one_segment(self):
        geometry={'corner':[[30,60]],'outer edge':[[[x,60] for x in range(30,100)]],'inner edge':[]}
        vectors=vector_geometry(geometry)
        self.assertEqual(vectors['outer edge'],[[[30.,60.],[99.,60.]]])
        self.assertEqual(vectors['corner'],[[30.,60.]])
        overlay,_=draw_vectors(np.zeros((120,160,3),np.uint8),geometry)
        self.assertTrue(np.any(overlay[60,30]))

    def test_disconnected_predictions_display_without_target(self):
        geometry={'corner':[],'outer edge':[[[30,60],[40,60]],[[80,60],[90,60]]],'inner edge':[]}
        overlay,vectors=draw_vectors(np.zeros((120,160,3),np.uint8),geometry)
        self.assertEqual(len(vectors['outer edge']),2)
        self.assertFalse(np.any(overlay[60,60]))

    def test_world_path_projection_and_preview(self):
        camera=np.eye(4)
        camera[:3,3]=[.4,.2,0.]
        k=np.array([[100.,0,80],[0,100,60],[0,0,1]])
        points=np.array([[.4,.2,1.],[.5,.2,1.]])
        np.testing.assert_allclose(project_world(points,camera,k),[[80,60],[90,60]])
        geometry={'corner':[], 'outer edge':[], 'inner edge':[]}
        plan={'contact':points,'tcp':points+[0,.1,0], 'closure':[(points[-1]+[0,.1,0],0.),(points[-1]+[0,.12,0],.7)]}
        overlay=draw_path(np.zeros((160,200,3),np.uint8),geometry,plan,camera,k)
        self.assertTrue(np.any(overlay[60,85]))
        with self.assertRaises(ValueError):project_world([[0,0,-1]],camera,k)

    def test_bend_preserved(self):
        geometry={'corner':[],'outer edge':[[[30,60],[50,60],[50,80]]],'inner edge':[]}
        self.assertEqual(len(vector_geometry(geometry)['outer edge'][0]),3)

if __name__=='__main__':unittest.main()
