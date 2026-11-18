import unittest
from pathlib import Path
import numpy as np
from edge_tip_path import URDFModel,tool_orientation,transform_points
from paper_slide import contact_at_target
from fabric_fold import append_inward_fold, mirror_point_across_edge, append_mirror_fold, append_axis_aimed_fold
from test_paper_slide import RATIOS

class FoldTests(unittest.TestCase):
    def test_inset_axis_mirrors_original_point_60mm_inward(self):
        point=np.array([.3,0.,.03])
        edge=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        np.testing.assert_allclose(mirror_point_across_edge(point,edge),[.3,.06,.03],atol=1e-12)
        mirrored=mirror_point_across_edge(point,edge)
        np.testing.assert_allclose(mirror_point_across_edge(mirrored,edge),point,atol=1e-12)

    def test_mirror_arc_keeps_original_45_degree_orientation(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_mirror_fold(plan,model,RATIOS,tool_turn_deg=0.)
        np.testing.assert_allclose(plan['fold_tip'][-1],[.3,.06,.03],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tip'][90],[.3,.03,.06],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        for r in plan['fold_rotations']:np.testing.assert_allclose(r,rotation,atol=1e-10)
        radius=np.linalg.norm(plan['fold_tip']-np.array([.3,.03,.03]),axis=1)
        np.testing.assert_allclose(radius,.03,atol=1e-10)

    def test_close_then_upright_and_vertical_mirror_transfer(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_mirror_fold(plan,model,RATIOS,tool_turn_deg=0.,upright_before_transfer=True)
        np.testing.assert_allclose(plan['upright_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['upright_tcp'][-1],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tip'][-1],[.3,.06,.03],atol=1e-10)
        for r in plan['fold_rotations']:np.testing.assert_allclose(r[:,2],[0,0,-1],atol=1e-10)
        values={name:.7*ratio for name,ratio in RATIOS.items()}
        inverse=np.linalg.inv(model.pose('tool0',values))
        for tcp,r in zip(np.r_[plan['upright_tcp'],plan['fold_tcp']],np.r_[plan['upright_rotations'],plan['fold_rotations']]):
            for name,vertices in model._paper_geometry:
                if 'finger' in name or 'knuckle' in name or 'robotiq_140_base' in name:
                    points=transform_points(inverse@model.pose(name,values),vertices)@r.T+tcp
                    self.assertGreaterEqual(points[:,2].min(),.03-1e-8,name)

    def test_arc_aim_then_rigid_rotation_stops_before_table(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_axis_aimed_fold(plan,model,RATIOS)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        i=plan['axis_alignment_index'];pivot=np.array([.3,.03,.03])
        toward=pivot-plan['fold_tcp'][i]
        toward[0]=0; toward/=np.linalg.norm(toward)
        np.testing.assert_allclose(plan['fold_rotations'][i,:,2],toward,atol=1e-9)
        self.assertAlmostEqual(plan['axis_alignment_deg'],30.6961031123,places=6)
        self.assertTrue(plan['stopped_before_mirror'])
        self.assertLess(plan['fold_angle_deg'],180)
        values={name:.7*ratio for name,ratio in RATIOS.items()}
        inverse=np.linalg.inv(model.pose('tool0',values))
        geometry=[transform_points(inverse@model.pose(n,values),v) for n,v in model.collision_vertices() if n.startswith('robotiq_')]
        minimum=[]
        for j,(tcp,r) in enumerate(zip(plan['fold_tcp'],plan['fold_rotations'])):
            np.testing.assert_allclose(tcp+r@plan['fold_offset'],plan['fold_tip'][j],atol=1e-10)
            if j>=i:
                turn=r@rotation.T
                np.testing.assert_allclose(tcp,pivot+turn@(plan['fold_tcp'][i]-pivot),atol=1e-10)
                minimum.append(min((v@r.T+tcp)[:,2].min() for v in geometry)-.03)
        self.assertGreaterEqual(min(minimum),.003-1e-10)
        self.assertAlmostEqual(minimum[-1],.003,places=8)
        np.testing.assert_allclose(plan['mirror_reference'],[.3,.06,.03],atol=1e-10)
        self.assertNotIn('mirror_target',plan)

    def test_rigid_fold_about_inset_axis(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_inward_fold(plan,model,RATIOS,90)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tip'][:,0],.3)
        radius=np.linalg.norm(plan['fold_tip'][:,1:]-np.array([.03,.0305]),axis=1)
        np.testing.assert_allclose(radius,radius[0],atol=1e-10)
        self.assertGreater(plan['fold_tip'][-1,1],plan['corner'][1])
        self.assertGreater(plan['fold_tip'][-1,2],plan['corner'][2])
        self.assertEqual(len(plan['fold_tip']),91)
        relative=plan['fold_rotations'][-1]@plan['rotation'].T
        self.assertAlmostEqual(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)),np.pi/2)
        np.testing.assert_allclose(plan['fold_tip'][-1],[.3,.0295,.0605],atol=1e-8)
        for tcp,r in zip(plan['fold_tcp'],plan['fold_rotations']):
            values={name:.7*ratio for name,ratio in RATIOS.items()}
            inverse=np.linalg.inv(model.pose('tool0',values))
            for name,vertices in model._paper_geometry:
                if 'finger' in name or 'knuckle' in name or 'robotiq_140_base' in name:
                    points=transform_points(inverse@model.pose(name,values),vertices)@r.T+tcp
                    self.assertGreaterEqual(points[:,2].min(),.03-1e-8,name)

if __name__=='__main__':unittest.main()
