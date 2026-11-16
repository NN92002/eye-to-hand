"""Offline checks for the zero-endpoint quintic trajectory timing."""
import unittest
import numpy as np
from edge_motion import retime,retime_task,continuous_task_timing,evaluate_cubic


class TimingTests(unittest.TestCase):
    def test_quintic_limits(self):
        q=np.zeros((4,6));q[1:,0]=[.01,.03,.04]
        tip=np.array([[0,0,0],[.002,0,0],[.004,0,0],[.006,0,0]])
        dt=np.diff(retime(q,tip_positions=tip))
        dq=np.abs(np.diff(q,axis=0))
        # Analytic extrema for s(u)=10u^3-15u^4+6u^5.
        self.assertTrue(np.all(1.875*dq/dt[:,None]<=.08))
        self.assertTrue(np.all((10/np.sqrt(3))*dq/dt[:,None]**2<=.15))
        np.testing.assert_allclose(retime(q,tip_positions=tip)[1:],np.cumsum(dt))
        self.assertTrue(np.all(1.875*np.linalg.norm(np.diff(tip,axis=0),axis=1)/dt<=.005))

    def test_task_speeds_apply_to_work_and_travel_segments_separately(self):
        q=np.zeros((4,6));tip=np.array([[0,0,0],[.02,0,0],[.04,0,0],[.06,0,0]])
        limits=dict(edge_speed_m_s=.005,travel_speed_m_s=.01,joint_speed_rad_s=.08)
        dt=np.diff(retime_task(q,tip,1,2,limits))
        np.testing.assert_allclose(dt,[4.,8.,4.])
        limits['edge_speed_m_s']=.01
        dt=np.diff(retime_task(q,tip,1,2,limits))
        np.testing.assert_allclose(dt,[4.,4.,4.])
        with self.assertRaises(ValueError):retime_task(q,tip,1,2,dict(edge_speed_m_s=1.001))

    def test_1000_mm_s_retains_joint_limits_and_zero_rejects(self):
        q=np.zeros((3,6));q[1:,0]=[.02,.04]
        tip=np.array([[0,0,0],[.1,0,0],[.2,0,0]])
        limits=dict(edge_speed_m_s=1.,travel_speed_m_s=1.,joint_speed_rad_s=.08)
        dt=np.diff(retime_task(q,tip,1,2,limits))
        self.assertTrue(np.all(1.875*np.abs(np.diff(q,axis=0))/dt[:,None]<=.08))
        self.assertTrue(np.all((10/np.sqrt(3))*np.abs(np.diff(q,axis=0))/dt[:,None]**2<=.15))
        for field in ('edge_speed_m_s','travel_speed_m_s'):
            with self.assertRaises(ValueError):retime_task(q,tip,1,2,dict(limits,**{field:0.}))

    def test_continuous_cubic_respects_limits_and_stops_at_phase_boundaries(self):
        rng=np.random.default_rng(7);q=np.cumsum(rng.uniform(-.004,.004,(40,6)),axis=0)
        tip=np.c_[np.linspace(0,.1,40),np.zeros((40,2))]
        limits=dict(edge_speed_m_s=.03,travel_speed_m_s=.04,joint_speed_rad_s=.12)
        t,v,coeff,_=continuous_task_timing(q,tip,10,29,limits)
        np.testing.assert_allclose(v[[0,10,29,39]],0,atol=1e-12)
        for i,(aa,bb,cc,dd) in enumerate(coeff):
            h=t[i+1]-t[i]
            for u in np.linspace(0,1,101):
                velocity=(3*aa*u*u+2*bb*u+cc)/h
                acceleration=(6*aa*u+2*bb)/h**2
                self.assertLessEqual(np.abs(velocity).max(),.12+1e-9)
                self.assertLessEqual(np.abs(acceleration).max(),.15+1e-9)
                actual=evaluate_cubic(coeff[i],u)
                self.assertTrue(np.all(actual>=np.minimum(q[i],q[i+1])-1e-10))
                self.assertTrue(np.all(actual<=np.maximum(q[i],q[i+1])+1e-10))
            np.testing.assert_allclose(cc/h,v[i],atol=1e-9)
            np.testing.assert_allclose((3*aa+2*bb+cc)/h,v[i+1],atol=1e-9)

    def test_continuous_motion_is_faster_than_stop_go(self):
        q=np.zeros((81,6));q[:,0]=np.linspace(0,.5,81)
        tip=np.c_[np.linspace(0,.1,81),np.zeros((81,2))]
        limits=dict(edge_speed_m_s=.1,travel_speed_m_s=.1,joint_speed_rad_s=.2)
        old=retime_task(q,tip,20,60,limits)
        t,v,_,_=continuous_task_timing(q,tip,20,60,limits)
        self.assertLess(t[-1],old[-1]*.8)
        self.assertGreater(abs(v[10,0]),0)

    def test_reject_invalid(self):
        for q in ([],np.zeros((1,6)),np.full((2,6),np.nan),np.array([[0]*6,[.2]*6])):
            with self.assertRaises(ValueError): retime(q)
        for value in (0,-1,float('nan')):
            with self.assertRaises(ValueError): retime(np.zeros((2,6)),velocity=value)
        with self.assertRaises(ValueError): retime(np.zeros((2,6)),tip_positions=[[0,0,0]])

    def test_matches_previous_timing(self):
        q=np.arange(60).reshape(10,6)*.001
        jump=np.max(np.abs(np.diff(q,axis=0)),axis=1)
        expected=np.r_[0,np.cumsum(np.maximum.reduce([np.full(9,.1),2*jump/.08,3*np.sqrt(jump/.15)]))]
        np.testing.assert_allclose(retime(q),expected)


if __name__=='__main__': unittest.main()
