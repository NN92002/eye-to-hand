"""Offline homing interlocks: all process launches are mocked; no ROS connection."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from unittest.mock import patch
from PyQt5 import QtWidgets
from calibration_gui import CalibrationWindow


class HomingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = CalibrationWindow(monitor=False)
        self.window.timer.stop()
        self.window.robot_ready = lambda: True
        self.window.external_control_running = lambda: False

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    def test_home_speed_scales_duration_and_rejects_invalid_values(self):
        import math
        from uarm_control import home_duration
        initial=[0.]*6;target=[math.radians(120)]*6
        self.assertAlmostEqual(home_duration(initial,target,3)/home_duration(initial,target,6),2.)
        self.assertEqual(home_duration(initial,initial,15),10.)
        for speed in (0,16,float('nan'),float('inf')):
            with self.assertRaises(ValueError):home_duration(initial,target,speed)

    def test_edge_start_launches_camera_and_uses_requested_default_result(self):
        from pathlib import Path
        self.assertEqual(Path(self.window.edge_calibration.text()),Path('/home/n/eye-to-hand/real_robot/data/11062/result.json'))
        with patch.object(self.window,'launch',return_value=True) as launch, patch('calibration_gui.external_processes',return_value=[]):
            self.window.launch_edge()
            commands={call.args[0]:call.args[1] for call in launch.call_args_list}
            self.assertIn('camera',commands)
            self.assertIn('align_depth.enable:=true',commands['camera'])
            self.assertIn('edge',commands)

    def test_camera_already_running_not_relaunched(self):
        self.window.alive=lambda name:name == 'camera'
        with patch.object(self.window,'launch') as launch:
            self.window.start_camera()
            launch.assert_not_called()
        self.window.alive=lambda name:False

    def test_edge_speed_controls_accept_zero_to_1000(self):
        for widget in (self.window.edge_speed,self.window.travel_speed):
            self.assertEqual(widget.minimum(),0.)
            self.assertEqual(widget.maximum(),1000.)
            widget.setValue(1000);self.assertEqual(widget.value(),1000.)
            widget.setValue(0);self.assertEqual(widget.value(),0.)
        self.assertEqual(self.window.edge_joint_speed.maximum(),15.)

    def test_compensation_change_revokes_execution_confirmation(self):
        from gui_ipc import read_status
        status=dict(edge_plan=dict(compensation=dict(translation_mm=[0.]*3,rotation_xyz_deg=[0.]*3)))
        self.assertTrue(self.window.compensation_matches(status))
        self.window.edge_ack.setChecked(True)
        self.window.compensation_fields[2].setValue(10.)
        self.assertFalse(self.window.edge_ack.isChecked())
        self.assertFalse(self.window.compensation_matches(status))
        self.assertFalse(read_status(self.window.edge_ipc/'execution_gate.json')['allowed'])
        self.window.reset_compensation()
        self.assertTrue(self.window.compensation_matches(status))

    def test_latest_test_parameters_are_defaults_without_auto_execution(self):
        self.assertEqual(self.window.edge_clearance.value(),30.)
        self.assertEqual(self.window.edge_tilt.value(),45.)
        self.assertTrue(self.window.reverse_tilt.isChecked())
        self.assertEqual(self.window.edge_speed.value(),1000.)
        self.assertEqual(self.window.travel_speed.value(),1000.)
        self.assertEqual(self.window.edge_joint_speed.value(),15.)
        self.assertEqual(self.window.compensation_values(),[0.]*6)
        self.assertFalse(self.window.edge_ack.isChecked())
        self.assertFalse(self.window.edge_empty_trial.isChecked())
        self.assertFalse(self.window.processes)

    def test_initial_control_is_locked(self):
        self.assertFalse(self.window.widgets['control'].isEnabled())
        with patch.object(self.window, 'launch') as launch:
            self.window.start_control()
            launch.assert_not_called()

    def test_home_command_has_no_follow_mode(self):
        with patch.object(self.window, 'launch', return_value=True) as launch, patch('uarm_control.load_start_pose'):
            self.window.return_home()
            name, command = launch.call_args.args[:2]
            self.assertEqual(name, 'home')
            self.assertIn('--home-only', command)
            self.assertEqual(float(command[command.index('--home-speed')+1]),6.0)
            self.assertNotIn('--follow', command)
            self.assertFalse(self.window.home_completed)

    def test_exit_zero_without_arrival_does_not_unlock(self):
        self.window.on_end('home', 0)
        self.assertFalse(self.window.home_completed)

    def test_arrival_and_success_required(self):
        self.window.on_output('home', 'HOME_COMPLETE: measured start pose reached.')
        self.window.on_end('home', 1)
        self.assertFalse(self.window.home_completed)
        self.window.on_end('home', 0)
        self.assertTrue(self.window.home_completed)

    def test_stop_prevents_late_unlock(self):
        self.window.home_arrival_confirmed = True
        self.window.stop_all()
        self.window.on_end('home', 0)
        self.assertFalse(self.window.home_completed)

    def test_control_launch_consumes_homing_and_does_not_home_again(self):
        self.window.home_completed = True
        self.window.alive = lambda name: name == 'sender'
        with patch.object(self.window, 'launch', return_value=True) as launch:
            self.window.start_control()
            command = launch.call_args.args[1]
            self.assertIn('--follow', command)
            self.assertNotIn('--start-pose', command)
            self.assertFalse(self.window.home_completed)

    def test_motion_modes_block_homing(self):
        for running in ('control', 'edge', 'home'):
            self.window.alive = lambda name: name == running
            with patch.object(self.window, 'launch') as launch:
                self.window.return_home()
                launch.assert_not_called()
        self.window.alive = lambda name: False

    def test_lost_connection_and_changed_path_invalidate(self):
        self.window.home_completed = True
        self.window.home_path.setText('/tmp/changed_start_pose.json')
        self.assertFalse(self.window.home_completed)
        self.window.home_completed = True
        self.window.robot_ready = lambda: False
        self.window.update_ros({})
        self.assertFalse(self.window.home_completed)


if __name__ == '__main__':
    unittest.main()
