"""One desktop GUI for real UR5e / U-Arm / D435 and hand-eye capture."""
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time

from PyQt5 import QtCore, QtGui, QtWidgets
from gui_ipc import read_status, write_status

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT/'real_robot'


def external_processes(needle):
    found = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            tokens = (folder/'cmdline').read_bytes().split(b'\0')
            if any(Path(t.decode(errors='replace')).name == needle for t in tokens if t):
                found.append(int(folder.name))
        except (OSError, ValueError):
            pass
    return found


class RosObserver(QtCore.QThread):
    updated = QtCore.pyqtSignal(dict)
    error = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.done = threading.Event()

    def run(self):
        node = executor = context = None
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Bool, Float64
            from controller_manager_msgs.srv import ListControllers
            context = Context()
            rclpy.init(context=context)
            node = rclpy.create_node('hand_eye_gui_status', context=context)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            status = dict(joint_time=0., program=None, scaling=None, scaling_time=0., controller=False, controller_time=0.)
            subs = [node.create_subscription(JointState, '/joint_states',
                    lambda m: status.update(joint_time=time.monotonic()), qos_profile_sensor_data),
                    node.create_subscription(Bool, '/io_and_status_controller/robot_program_running',
                    lambda m: status.update(program=m.data),
                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)),
                    node.create_subscription(Float64, '/speed_scaling_state_broadcaster/speed_scaling',
                    lambda m: status.update(scaling=m.data, scaling_time=time.monotonic()), 1)]
            client = node.create_client(ListControllers, '/controller_manager/list_controllers')
            pending, next_query, next_emit = None, 0., 0.
            while not self.done.is_set():
                executor.spin_once(timeout_sec=.05)
                now = time.monotonic()
                if pending is not None and pending.done():
                    response = pending.result()
                    status.update(controller=bool(response and any(c.name=='scaled_joint_trajectory_controller'
                                  and c.state=='active' for c in response.controller)), controller_time=now)
                    pending = None
                if pending is None and now >= next_query and client.service_is_ready():
                    pending = client.call_async(ListControllers.Request())
                    next_query = now+.7
                if now >= next_emit:
                    self.updated.emit(dict(status))
                    next_emit = now+.2
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if node is not None: node.destroy_node()
            if executor is not None: executor.shutdown(timeout_sec=1.)
            if context is not None and context.ok(): context.shutdown()


class ManagedProcess(QtCore.QObject):
    output = QtCore.pyqtSignal(str, str)
    ended = QtCore.pyqtSignal(str, int)

    def __init__(self, name, command, parent):
        super().__init__(parent)
        self.name = name
        self.child_group = None
        self.buffer = ''
        self.process = QtCore.QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONUNBUFFERED', '1')
        self.process.setProcessEnvironment(env)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read)
        self.process.finished.connect(lambda code, _: self.ended.emit(name, code))
        self.process.errorOccurred.connect(lambda _: self.output.emit(name, self.process.errorString()))
        self.command = command

    def start(self):
        # All user settings are separate argv values; never interpolate shell text.
        self.process.start('/usr/bin/python3', [str(HERE/'gui_process.py'), '/bin/bash', '-c',
            'source "$1"; shift; exec "$@"', 'gui-env', str(HERE/'env_local.sh'), *self.command])

    def read(self):
        self.buffer += bytes(self.process.readAllStandardOutput()).decode(errors='replace')
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line.startswith('GUI_CHILD_PID='):
                self.child_group = int(line.split('=',1)[1])
            else:
                self.output.emit(self.name, line)

    def alive(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def send(self, command):
        if not self.alive(): return False
        return self.process.write((command+'\n').encode()) >= 0

    def stop(self, graceful=None):
        if not self.alive(): return
        if graceful: self.send(graceful)
        # Wrapper relays SIGINT and reaps its owned process group.
        QtCore.QTimer.singleShot(300 if graceful else 0, self.terminate)

    def terminate(self):
        if self.alive(): self.process.terminate()


class CalibrationWindow(QtWidgets.QMainWindow):
    def __init__(self, monitor=True):
        super().__init__()
        self.setWindowTitle('UR5e Hand-Eye Calibration Workstation')
        self.resize(1380, 900)
        self.ipc = Path(tempfile.mkdtemp(prefix='hand_eye_gui_'))
        self.edge_ipc = self.ipc/'edge'
        self.edge_ipc.mkdir()
        self.pending_edge_start = False
        self.processes = {}
        self.preview_status = None
        self.ros_status = {}
        self.control_initialized = self.following = self.pause_confirmed = False
        self.pending_capture = None
        self.capture_baseline = 0
        self.session = None
        self.closing = False
        self.stopping = False
        self.stop_remaining = False
        self.home_completed = False
        self.home_arrival_confirmed = False
        self.active_control = None
        self.external_follow = False
        self.next_external_check = 0.
        self.preview_mtime = 0
        self.widgets = {}
        self.log_file = ROOT/'logs'/f'calibration_gui_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}.log'
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.build_ui()
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(100)
        self.observer = RosObserver() if monitor else None
        if self.observer:
            self.observer.updated.connect(self.update_ros)
            self.observer.error.connect(lambda text: self.log('ROS', text))
            self.observer.start()
        self.log('System', 'Connecting does not start following. Run External Control manually on the pendant.')
        self.log('System', 'Exit any previous controller first. This GUI only stops processes it started.')

    def build_ui(self):
        body = QtWidgets.QWidget()
        self.setCentralWidget(body)
        layout = QtWidgets.QVBoxLayout(body)
        title = QtWidgets.QLabel('UR5e × U-Arm  /  Hand-Eye Calibration Workstation')
        title.setStyleSheet('font-size:24px;font-weight:600;color:#eef3ff;padding:8px')
        layout.addWidget(title)
        self.summary = QtWidgets.QLabel('Waiting for connection - following inactive')
        layout.addWidget(self.summary)
        splitter = QtWidgets.QSplitter()
        layout.addWidget(splitter, 1)
        side = QtWidgets.QWidget()
        side.setMaximumWidth(480)
        controls = QtWidgets.QVBoxLayout(side)
        splitter.addWidget(side)
        tabs = QtWidgets.QTabWidget()
        controls.addWidget(tabs)
        device, settings, edge_settings = QtWidgets.QWidget(), QtWidgets.QWidget(), QtWidgets.QWidget()
        for widget, label in ((device, 'Control'), (settings, 'Board Capture'), (edge_settings, 'Green Edge')):
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(widget)
            tabs.addTab(scroll, label)
        form = QtWidgets.QFormLayout(device)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        self.robot_ip = self.text(form, 'UR5e IP', '192.168.1.30')
        self.pc_ip = self.text(form, 'Computer / Host IP', '192.168.1.100')
        self.serial = self.text(form, 'U-Arm serial port', '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE7044528-if00')
        self.speed = self.decimal(form, 'Nominal follow speed (deg/s)', 1, 1000, 1000, 0)
        self.horizon = self.decimal(form, 'Follow horizon (s)', .01, .5, .05, 3)
        self.linear = QtWidgets.QCheckBox('Linear following')
        self.linear.setChecked(True); form.addRow(self.linear)
        self.home_speed = self.decimal(form, 'Nominal home speed (deg/s)', 1, 15, 6, 1)
        self.home_path = self.text(form, 'Saved home pose', str(HERE/'config/start_pose.json'))
        self.calibration = self.text(form, 'UR calibration YAML', str(HERE/'config/ur5e_calibration.yaml'))
        self.button(form, 'Connect devices & camera (no following)', self.start_devices, 'devices')
        self.button(form, 'Activate UR trajectory controller', self.activate, 'activate')
        self.button(form, '1. Return to saved home (MOVES ROBOT)', self.return_home, 'home')
        self.home_status = QtWidgets.QLabel('Home: not reached; U-Arm controller locked')
        form.addRow(self.home_status)
        self.home_path.textChanged.connect(self.invalidate_home)
        self.button(form, '2. Start U-Arm controller', self.start_control, 'control')
        self.widgets['control'].setEnabled(False)
        self.button(form, 'Anchor & start / resume following', self.anchor, 'anchor')
        self.button(form, 'Pause following', self.pause, 'pause')
        stop = self.button(form, 'Stop all processes started by this window', self.stop_all, 'stop')
        stop.setStyleSheet('background:#843b45;color:white')
        self.control_label = QtWidgets.QLabel('Control: not started')
        form.addRow(self.control_label)
        note = QtWidgets.QLabel('Closing this window stops its processes.\nSoftware stop is not a hardware emergency stop. Investigate unusual noise before following.')
        note.setWordWrap(True); form.addRow(note)
        board_form = QtWidgets.QFormLayout(settings)
        board_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        self.columns = self.decimal(board_form, 'Board columns (squares)', 3, 30, 5, 0)
        self.rows = self.decimal(board_form, 'Board rows (squares)', 3, 30, 5, 0)
        self.square = self.decimal(board_form, 'Square size (mm)', 1, 200, 17, 3)
        self.marker = self.decimal(board_form, 'Marker size (mm)', 1, 200, 12, 3)
        self.dictionary = self.text(board_form, 'Dictionary', 'auto')
        self.marker_start = self.text(board_form, 'First marker ID', 'auto')
        self.face = self.text(board_form, 'Fixed board face', 'face_A')
        self.base = self.text(board_form, 'Base frame', 'base')
        self.tool = self.text(board_form, 'Tool frame', 'tool0')
        self.image_topic = self.text(board_form, 'RGB topic', '/camera/camera/color/image_raw')
        self.info_topic = self.text(board_form, 'CameraInfo topic', '/camera/camera/color/camera_info')
        self.depth_topic = self.text(board_form, 'Depth topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.output_dir = self.text(board_form, 'Output directory', str(HERE/'data'))
        self.button(board_form, 'Start detection / new session', self.start_detection, 'detect')
        self.button(board_form, 'Stop detection', lambda: self.stop('capture', 'q'), 'stop_detect')
        self.button(board_form, 'Open session folder', self.open_session, 'folder')
        note = QtWidgets.QLabel('17 mm assumes the 85 mm board excludes its outer white margin.\nUse the same physical face. Stop detection and start a new session after changing board settings.')
        note.setWordWrap(True); board_form.addRow(note)
        edge_form = QtWidgets.QFormLayout(edge_settings)
        edge_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        self.edge_calibration=self.text(edge_form,'Camera extrinsics JSON',str(HERE/'data/11062/result.json'))
        self.edge_index=self.decimal(edge_form,'Edge index (-1: automatic top edge)',-1,7,-1,0)
        self.edge_index.valueChanged.connect(self.select_edge)
        self.edge_clearance=self.decimal(edge_form,'Vertical clearance (mm)',10,200,30,1)
        self.edge_tilt=self.decimal(edge_form,'Tool tilt (deg)',5,85,45,1)
        self.reverse_tilt=QtWidgets.QCheckBox('Reverse tilt direction')
        self.reverse_tilt.setChecked(True);edge_form.addRow(self.reverse_tilt)
        self.edge_speed=self.decimal(edge_form,'Nominal edge speed (mm/s)',0,1000,1000,1)
        self.travel_speed=self.decimal(edge_form,'Nominal approach / retreat speed (mm/s)',0,1000,1000,1)
        for speed_widget in (self.edge_speed,self.travel_speed):
            speed_widget.setToolTip('0 disables executable planning. 1-1000 mm/s is nominal and remains subject to joint, acceleration and pendant scaling limits. Restart the task and re-plan after changing it.')
        self.edge_joint_speed=self.decimal(edge_form,'Joint speed limit (deg/s)',1,15,15,1)
        self.compensation_fields=[]
        for axis in ('X','Y','Z','Rx','Ry','Rz'):
            rotation_axis=axis.startswith('R')
            field=self.decimal(edge_form,f'Base {axis} compensation '+('°' if rotation_axis else 'mm'),-30 if rotation_axis else -100,30 if rotation_axis else 100,0,1)
            field.valueChanged.connect(self.compensation_changed)
            self.compensation_fields.append(field)
        self.button(edge_form,'Apply compensation & re-detect (no motion)',self.apply_compensation,'edge_compensate')
        self.button(edge_form,'Reset compensation (apply again)',self.reset_compensation,'edge_compensate_reset')
        comp_note=QtWidgets.QLabel('Positive Base Z moves upward. Rotate about the path midpoint using fixed Base axes in Rx -> Ry -> Rz order. Re-plan after compensation.')
        comp_note.setWordWrap(True);edge_form.addRow(comp_note)
        self.hue_low=self.decimal(edge_form,'Green hue minimum',0,178,40,0)
        self.hue_high=self.decimal(edge_form,'Green hue maximum',1,179,85,0)
        self.button(edge_form,'Start green preview (end U-Arm following)',self.start_edge,'edge_start')
        self.button(edge_form,'Detect / freeze edge & 3D path',self.edge_detect,'edge_detect')
        self.button(edge_form,'Plan complete path (no motion)',lambda:self.send('edge','p'),'edge_plan')
        self.button(edge_form,'Ignore collisions: diagnostic preview ONLY',lambda:self.send('edge','v'),'edge_diagnostic')
        self.edge_ack=QtWidgets.QCheckBox('Gripper closed and empty; path reviewed')
        edge_form.addRow(self.edge_ack)
        self.edge_empty_trial=QtWidgets.QCheckBox('Empty-space trial (run frozen path)')
        self.edge_empty_trial.setToolTip('Remove the object only after complete planning. Executes the frozen path without the target-change guard.')
        edge_form.addRow(self.edge_empty_trial)
        self.button(edge_form,'Execute edge path (MOVES ROBOT)',self.edge_execute,'edge_execute')
        self.button(edge_form,'Stop edge motion',lambda:self.send('edge','s'),'edge_stop')
        self.button(edge_form,'Close edge task',self.stop_edge,'edge_close')
        self.edge_live_overlay=QtWidgets.QCheckBox('Show path and TF TCP on live camera')
        self.edge_live_overlay.setChecked(True)
        self.edge_live_overlay.toggled.connect(lambda checked:self.send('edge','o '+('1' if checked else '0')) if self.alive('edge') else None)
        edge_form.addRow(self.edge_live_overlay)
        self.edge_details=QtWidgets.QLabel('TCP offset: tool0 local +Z, 230 mm.\nDefault clearance: 30 mm; nominal edge speed: 1000 mm/s.')
        self.edge_details.setWordWrap(True);edge_form.addRow(self.edge_details)
        note=QtWidgets.QLabel('Planner: multi-seed damped IK; OMPL approach / retreat.\n'
            'Red: object edge; cyan: tip path; orange: tool0 path.\n'
            'Extrinsics are provisional. Validate with clearance before contact.\n'
            'Switching tasks does not execute motion. U-Arm following cannot run during the edge task.')
        note.setWordWrap(True);edge_form.addRow(note)
        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        splitter.addWidget(right)
        self.detection_label = QtWidgets.QLabel('Camera not started')
        self.detection_label.setStyleSheet('font-size:18px;padding:8px;background:#263248')
        right_layout.addWidget(self.detection_label)
        self.preview = QtWidgets.QLabel('Start the camera and detection to view images here')
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumSize(640, 360)
        self.preview.setStyleSheet('background:#0c121e;border:1px solid #344158')
        right_layout.addWidget(self.preview, 1)
        action_row = QtWidgets.QHBoxLayout()
        right_layout.addLayout(action_row)
        self.capture_button = QtWidgets.QPushButton('Capture & record (Enter; following unchanged)')
        self.capture_button.clicked.connect(self.request_capture)
        self.capture_button.setMinimumHeight(44)
        action_row.addWidget(self.capture_button)
        self.solve_button = QtWidgets.QPushButton('Solve hand-eye calibration')
        self.solve_button.clicked.connect(lambda: self.send('capture', 's'))
        action_row.addWidget(self.solve_button)
        self.sample_label = QtWidgets.QLabel('Saved samples: 0')
        right_layout.addWidget(self.sample_label)
        self.event_log = QtWidgets.QPlainTextEdit()
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumBlockCount(1500)
        self.event_log.setMaximumHeight(175)
        layout.addWidget(self.event_log)
        self.setStyleSheet('QMainWindow,QWidget{background:#172030;color:#dce5f5;} '
            'QLineEdit,QDoubleSpinBox,QPlainTextEdit{background:#0e1726;border:1px solid #344158;padding:5px;} '
            'QPushButton{background:#285e91;border:0;border-radius:4px;padding:8px;} '
            'QPushButton:disabled{background:#303c4c;color:#8793a6;} '
            'QTabBar::tab{padding:8px;} QTabBar::tab:selected{background:#285e91;}')

    def text(self, form, label, value):
        widget = QtWidgets.QLineEdit(value)
        widget.setCursorPosition(0); widget.setToolTip(value)
        form.addRow(label, widget); return widget

    def decimal(self, form, label, lo, hi, value, digits):
        widget = QtWidgets.QDoubleSpinBox(); widget.setDecimals(digits)
        widget.setRange(lo, hi); widget.setValue(value); form.addRow(label, widget); return widget

    def button(self, form, text, callback, key):
        widget = QtWidgets.QPushButton(text); widget.clicked.connect(callback)
        form.addRow(widget); self.widgets[key] = widget; return widget

    def log(self, name, text):
        if not text.strip(): return
        line = f'{time.strftime("%H:%M:%S")} [{name}] {text.rstrip()}'
        self.event_log.appendPlainText(line)
        try:
            with self.log_file.open('a') as stream: stream.write(line+'\n')
        except OSError:
            pass

    def alive(self, name):
        return name in self.processes and self.processes[name].alive()

    def launch(self, name, command, duplicate=None):
        if self.closing or self.stopping: return False
        if self.alive(name):
            self.log(name, 'Already running; duplicate start skipped'); return False
        if duplicate and external_processes(duplicate):
            self.log(name, 'External process detected; duplicate start skipped. This GUI does not manage that process.'); return False
        proc = ManagedProcess(name, command, self)
        self.processes[name] = proc
        proc.output.connect(self.on_output)
        proc.ended.connect(self.on_end)
        proc.start()
        self.log(name, 'Starting: '+' '.join(command))
        return True

    def start_devices(self):
        if not Path(self.calibration.text()).is_file():
            self.log('UR', 'Calibration YAML not found; check its path'); return
        self.launch('driver', ['ros2','launch','ur_robot_driver','ur_control.launch.py',
            'ur_type:=ur5e', 'robot_ip:='+self.robot_ip.text().strip(),
            'reverse_ip:='+self.pc_ip.text().strip(), 'kinematics_params_file:='+self.calibration.text(),
            'launch_rviz:=false','activate_joint_controller:=false','headless_mode:=false',
            'launch_dashboard_client:=false'], 'ur_control.launch.py')
        self.launch('sender', ['/usr/bin/python3',str(HERE/'read_uarm.py'),'--udp','--port',self.serial.text()], 'read_uarm.py')
        self.start_camera()
        self.start_detection()
        self.log('Pendant', f'Set External Control Host IP to {self.pc_ip.text()}, port 50002, then press Play manually.')

    def start_camera(self):
        if self.alive('camera'): return
        self.launch('camera', ['ros2','launch','realsense2_camera','rs_launch.py',
            'camera_namespace:=camera','camera_name:=camera','enable_color:=true','enable_depth:=true',
            'align_depth.enable:=true','enable_sync:=true'], 'rs_launch.py')

    def activate(self):
        if self.ros_status.get('controller') and time.monotonic()-self.ros_status.get('controller_time',0) < 2:
            self.log('Controller', 'scaled_joint_trajectory_controller is already active; no switch needed'); return
        if self.alive('home') or self.alive('control') or self.alive('edge'):
            self.log('Controller', 'Motion process running; controller switch blocked'); return
        self.launch('activate', ['ros2','control','switch_controllers','--activate',
                                'scaled_joint_trajectory_controller','--strict'])

    def invalidate_home(self, *_):
        self.home_completed = False
        self.home_status.setText('Home: return required; U-Arm controller locked')

    def return_home(self):
        if (self.closing or self.stopping or self.alive('control') or self.alive('home') or
                self.alive('edge') or self.pending_edge_start or self.external_control_running()):
            self.log('Homing', 'Exit U-Arm control and the edge task before returning home'); return
        if not self.robot_ready():
            self.log('Homing', 'Requires live robot data, running External Control, an active controller and valid speed scaling'); return
        try:
            from uarm_control import load_start_pose
            load_start_pose(self.home_path.text())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.log('Homing', 'Invalid home pose file: '+str(exc)); return
        self.invalidate_home()
        self.home_arrival_confirmed = False
        if self.launch('home', ['/usr/bin/python3', str(HERE/'uarm_control.py'),
                               '--execute', '--home-only', '--home-speed', str(self.home_speed.value()), '--start-pose', self.home_path.text()], 'uarm_control.py'):
            self.home_status.setText('Home: returning; U-Arm control unlocks after arrival')

    def start_control(self):
        if not self.home_completed or self.alive('home'):
            self.log('Control', 'Return to saved home and wait for successful arrival first'); return
        if self.alive('edge') or self.pending_edge_start:
            self.log('Control','Close the edge task first; simultaneous control sources are blocked'); return
        if self.alive('control'): return
        if not self.robot_ready():
            self.log('Control', 'Requires fresh JointState, running External Control, an active controller and valid speed scaling'); return
        if not self.alive('sender') and not external_processes('read_uarm.py'):
            self.log('Control', 'Start the U-Arm reader first'); return
        command = ['/usr/bin/python3', str(HERE/'uarm_control.py'), '--execute','--follow',
                   '--follow-speed',str(self.speed.value()),'--follow-horizon',str(self.horizon.value())]
        if self.linear.isChecked(): command.append('--follow-linear')
        self.control_initialized = self.pause_confirmed = self.following = False
        if self.launch('control', command, 'uarm_control.py'):
            self.active_control = dict(follow_speed=self.speed.value(), follow_horizon=self.horizon.value(),
                follow_linear=self.linear.isChecked(), start_pose=self.home_path.text(),
                source='GUI launched arguments; not measured hardware speed')
            self.invalidate_home()
            self.log('Control', 'Home reached. Press Anchor & start after the controller initializes to begin following.')
            self.control_label.setText('Control: starting (not following)')

    def robot_ready(self):
        s, now = self.ros_status, time.monotonic()
        scaling = s.get('scaling')
        return (now-s.get('joint_time',0) < .5 and s.get('program') is True
                and s.get('controller') and now-s.get('controller_time',0) < 2
                and scaling is not None and .1 < scaling <= 100 and now-s.get('scaling_time',0) < 1)

    def update_ros(self, status):
        self.ros_status = status
        if self.home_completed and not self.robot_ready():
            self.invalidate_home()

    def send(self, name, command):
        if not self.alive(name):
            self.log(name, 'Process not running'); return False
        return self.processes[name].send(command)

    def anchor(self):
        self.pending_capture = None
        if self.control_initialized and self.robot_ready() and not self.stopping and not self.closing:
            self.pause_confirmed = False
            self.send('control','z')
        else: self.log('Control', 'Controller not ready or robot connection requirements not met')

    def pause(self):
        self.pause_confirmed = False
        if self.alive('control'): self.send('control','p')

    def external_control_running(self):
        return not self.alive('control') and not self.alive('home') and bool(external_processes('uarm_control.py'))

    def request_capture(self):
        if self.alive('home'):
            self.log('Capture', 'Returning home; wait for arrival before capture'); return
        if self.alive('edge'):
            self.edge_detect(); return
        if not self.alive('capture'):
            self.log('Capture', 'Start live detection first'); return
        if self.external_control_running():
            self.log('Capture', 'Exit external uarm_control.py and use GUI-managed control to record its state'); return
        if self.alive('control') and not self.control_initialized:
            self.log('Capture', 'Controller starting or homing; capture is blocked'); return
        if self.pending_capture is not None:
            return
        self.pending_capture = time.monotonic()
        self.capture_baseline = (self.preview_status or {}).get('samples',0)
        self.log('Capture', 'Capture requested; following unchanged. Hold the leader still while board and TF stability are checked.')

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            if self.isActiveWindow():
                focus = QtWidgets.QApplication.focusWidget()
                # Enter in a settings field edits that field; it must never trigger a robot button.
                editing = isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox,
                                             QtWidgets.QPlainTextEdit, QtWidgets.QTextEdit))
                if not editing:
                    if not event.isAutoRepeat(): self.request_capture()
                    return True
        return super().eventFilter(watched, event)

    def start_detection(self):
        if self.alive('edge') or self.pending_edge_start:
            self.log('Capture','Close the edge task before starting board capture');return
        if self.alive('capture'): return
        if not self.face.text().strip() or self.marker.value() >= self.square.value():
            self.log('Capture', 'Enter a fixed face name; marker size must be smaller than square size'); return
        for name in ('preview.jpg','status.json'):
            (self.ipc/name).unlink(missing_ok=True)
        self.preview_status = None; self.preview_mtime = 0
        self.launch('capture', ['/usr/bin/python3', str(HERE/'live_calibration.py'),
            '--board','charuco','--columns',str(int(self.columns.value())),'--rows',str(int(self.rows.value())),
            '--square',str(self.square.value()/1000),'--marker',str(self.marker.value()/1000),
            '--dictionary',self.dictionary.text().strip(),'--target-id',self.face.text().strip(),
            '--marker-start-id',self.marker_start.text().strip(),
            '--base',self.base.text().strip(),'--tool',self.tool.text().strip(),
            '--image',self.image_topic.text().strip(),'--info',self.info_topic.text().strip(),
            '--depth',self.depth_topic.text().strip(),'--output',self.output_dir.text(),
            '--ipc-dir',str(self.ipc)], 'live_calibration.py')

    def on_output(self, name, line):
        self.log(name, line)
        if name == 'home' and line.startswith('HOME_PROGRESS:'):
            self.home_status.setText('Returning home: '+line.removeprefix('HOME_PROGRESS:').strip())
        if name == 'home' and line.startswith('HOME_COMPLETE:'):
            self.home_arrival_confirmed = True
        if name == 'control':
            if 'FOLLOW mode:' in line:
                self.control_initialized = True; self.pause_confirmed = True
                self.control_label.setText('Control: ready / paused; anchor required')
            if 'Anchored. Following U-Arm continuously.' in line:
                self.following = True; self.pause_confirmed = False
                self.control_label.setText('Control: following')
            if 'Paused;' in line or 'Paused:' in line or 'Sender restarted or interrupted; paused.' in line:
                self.following = False; self.pause_confirmed = True
                self.control_label.setText('Control: paused; re-anchor to resume')
        if name == 'capture' and line.startswith(('Saved sample', 'Rejected:', 'Save failed:')):
            self.pending_capture = None

    def on_end(self, name, code):
        self.log(name, f'Process ended, exit={code}')
        if name == 'home':
            self.home_completed = bool(code == 0 and self.home_arrival_confirmed and self.robot_ready() and not self.stopping and not self.closing)
            self.home_status.setText('Home: reached; U-Arm control may start' if self.home_completed else 'Home: incomplete; U-Arm controller locked')
        if name == 'control':
            self.following = self.control_initialized = self.pause_confirmed = False
            self.pending_capture = None
            self.control_label.setText('Control: stopped; verify the robot has stopped')
        if name == 'capture': self.pending_capture = None

    def start_edge(self):
        if self.alive('home'):
            self.log('Edge', 'Wait for homing to finish'); return
        self.invalidate_home()
        if self.alive('edge'):return
        if not Path(self.edge_calibration.text()).is_file():
            self.log('Edge','Select the calibration extrinsics JSON / inspection report');return
        if self.external_control_running():
            self.log('Edge','Exit external U-Arm control before starting the edge task');return
        self.pending_capture=None
        self.pending_edge_start=True
        self.stop('control','q')
        self.stop('sender')
        self.stop('capture','q')
        self.log('Edge','Stopping U-Arm control and board capture; only preview will start, with no motion.')

    def launch_edge(self):
        self.start_camera()
        self.pending_edge_start=False;self.edge_ack.setChecked(False);self.edge_live_overlay.setChecked(True)
        for name in ('status.json','preview.jpg'):(self.edge_ipc/name).unlink(missing_ok=True)
        self.preview_mtime=0
        if not self.alive('edge_moveit'):
            if external_processes('move_group'):
                self.log('Edge','External MoveIt detected; left unchanged. Complete planning requires the GUI live calibrated model.')
            else:
                self.launch('edge_moveit',['/usr/bin/python3',str(HERE/'start_edge_moveit.py'),
                    '--runtime-dir',str(self.ipc/'edge_motion')],'start_edge_moveit.py')
        self.launch('edge',['/usr/bin/python3',str(HERE/'green_edge_task.py'),
            '--calibration',self.edge_calibration.text(),'--ipc-dir',str(self.edge_ipc),
            '--planning-model',str(self.ipc/'edge_motion/robot.urdf'),
            '--image',self.image_topic.text(),'--info',self.info_topic.text(),'--depth',self.depth_topic.text(),
            '--base',self.base.text(),'--tool',self.tool.text(),
            '--edge-index',str(int(self.edge_index.value())),
            '--clearance',str(self.edge_clearance.value()/1000),'--tilt',str(self.edge_tilt.value()),
            '--hue-low',str(int(self.hue_low.value())),'--hue-high',str(int(self.hue_high.value())),
            '--edge-speed',str(self.edge_speed.value()),'--travel-speed',str(self.travel_speed.value()),
            '--joint-speed',str(self.edge_joint_speed.value()),'--compensation',*[str(x) for x in self.compensation_values()]]+(['--reverse-tilt'] if self.reverse_tilt.isChecked() else ['--no-reverse-tilt']),
            'green_edge_task.py')

    def compensation_values(self):
        return [field.value() for field in self.compensation_fields]

    def compensation_matches(self,status):
        plan=(status or {}).get('edge_plan')
        if not plan:return False
        setting=plan.get('compensation',{})
        values=setting.get('translation_mm',[0.]*3)+setting.get('rotation_xyz_deg',[0.]*3)
        return len(values)==6 and all(abs(a-b)<1e-8 for a,b in zip(values,self.compensation_values()))

    def compensation_changed(self,*_):
        if hasattr(self,'edge_ack'):self.edge_ack.setChecked(False)
        if 'edge_execute' in self.widgets:self.widgets['edge_execute'].setEnabled(False)
        write_status(self.edge_ipc/'execution_gate.json',dict(allowed=False,reason='Compensation changed; apply and re-plan'))

    def apply_compensation(self):
        self.edge_ack.setChecked(False)
        if not self.alive('edge'):
            self.log('Compensation','Settings will apply when the edge preview starts');return
        self.send('edge','c '+' '.join(str(x) for x in self.compensation_values()))

    def reset_compensation(self):
        for field in self.compensation_fields:field.setValue(0.)

    def edge_detect(self):
        if not self.alive('edge'):
            self.log('Edge','Start the green-edge preview first');return
        self.edge_ack.setChecked(False)
        self.send('edge','d')

    def select_edge(self,value):
        if self.alive('edge'):
            self.edge_ack.setChecked(False)
            self.send('edge',f'i {int(value)}')

    def edge_execute(self):
        status=read_status(self.edge_ipc/'status.json')
        if (not status or not status.get('planning') or status.get('busy') or not self.compensation_matches(status) or
            not self.edge_ack.isChecked() or not self.robot_ready() or self.alive('control') or
            self.external_control_running()):
            self.log('Edge','Requires complete planning, robot readiness, closed-tool and path confirmation, and U-Arm control stopped');return
        write_status(self.edge_ipc/'execution_gate.json',dict(allowed=True,empty_trial=self.edge_empty_trial.isChecked(),
            tool='closed Robotiq 2F-140; TCP +Z 230 mm; operator confirmed preview'))
        self.send('edge','e')

    def stop_edge(self):
        self.pending_edge_start=False
        self.stop('edge','q')
        # Planner has no execution capability; it can be stopped independently.
        self.stop('edge_moveit')

    def tick(self):
        now = time.monotonic()
        if self.pending_edge_start and not self.alive('control') and not self.alive('capture'):
            self.launch_edge()
        edge_allowed=(not self.closing and not self.stopping and self.alive('edge') and
                      self.edge_ack.isChecked() and self.compensation_matches(read_status(self.edge_ipc/'status.json')) and not self.alive('control') and not self.external_follow)
        write_status(self.edge_ipc/'execution_gate.json',dict(allowed=edge_allowed,empty_trial=self.edge_empty_trial.isChecked(),
                    tool='closed Robotiq 2F-140; TCP +Z 230 mm; operator confirmation'))
        if now >= self.next_external_check:
            self.external_follow = self.external_control_running()
            self.next_external_check = now+.5
        allowed = (not self.closing and not self.stopping and not self.external_follow and
                   (not self.alive('control') or self.control_initialized) and not self.alive('home'))
        write_status(self.ipc/'capture_gate.json', dict(allowed=allowed,
            control_context=dict(requested=self.active_control, following=self.following,
                                 pause_confirmed=self.pause_confirmed,
                                 control_process_running=self.alive('control'))))
        if self.stop_remaining and not self.alive('control') and not self.alive('edge') and not self.alive('home'):
            self.stop_remaining = False
            for name in ('capture','sender','activate','edge_moveit','camera','driver'):
                self.stop(name,'q' if name=='capture' else None)
        if self.stopping and not any(p.alive() for p in self.processes.values()):
            self.stopping = False
        s = self.ros_status
        connected = now-s.get('joint_time',0) < .5
        scaling = s.get('scaling')
        scale_text = f'{scaling:g}%' if scaling is not None and now-s.get('scaling_time',0)<1 else 'unknown'
        program_text = 'running' if s.get('program') is True else 'stopped' if s.get('program') is False else 'unknown'
        self.summary.setText(f'UR data: {"connected" if connected else "waiting"}   |   '
            f'External Control: {program_text}   |   '
            f'Trajectory controller: {"active" if s.get("controller") and now-s.get("controller_time",0)<2 else "waiting"}   |   '
            f'Speed scaling: {scale_text}')
        edge_mode=self.alive('edge')
        active_ipc=self.edge_ipc if edge_mode else self.ipc
        status = read_status(active_ipc/'status.json') if edge_mode or self.alive('capture') else None
        self.preview_status = status
        if status:
            self.session = status['session']
            detected = status['detected'] and status['image_fresh']
            detail = ('Green target detected' if detected else 'No green target detected') if edge_mode else (
                f'Detected {status["corners"]} corners' if detected else 'No board detected')
            rms = status.get('reprojection_rms_px')
            if detected and rms is not None: detail += f' / RMS {rms:.3f}px'
            if edge_mode:
                stage=('Planning / executing' if status.get('busy') else
                       'Complete plan ready; review before execution' if status.get('planning') else
                       'Preview only; complete planning required' if status.get('edge_plan') else 'Waiting for detection to build a path')
                if status.get('edge_plan') and not self.compensation_matches(status):
                    stage='Compensation not applied; apply it and re-plan'
                self.detection_label.setText(detail+'  ·  '+stage)
            else:
                self.detection_label.setText(detail+'  ·  '+('READY to capture' if status['ready'] else status['problem'][:90]))
            self.sample_label.setText(status['notice'] if edge_mode else f'Saved {status["samples"]} samples  |  {status["notice"]}')
            if edge_mode and status.get('edge_plan'):
                plan=status['edge_plan'];ends=[plan['tip_base_m'][0],plan['tip_base_m'][-1]]
                self.edge_details.setText(f'Edge length {plan["edge_length_m"]*1000:.1f} mm; clearance {plan["clearance_m"]*1000:.0f} mm\n'
                    +'Tip start / end in Base (mm):\n'+'\n'.join(str([round(v*1000,1) for v in p]) for p in ends))
            try:
                mtime = (active_ipc/'preview.jpg').stat().st_mtime_ns
                if mtime != self.preview_mtime:
                    pixmap = QtGui.QPixmap(str(active_ipc/'preview.jpg'))
                    if not pixmap.isNull():
                        self.preview.setPixmap(pixmap.scaled(self.preview.size(), QtCore.Qt.KeepAspectRatio,
                                                            QtCore.Qt.SmoothTransformation))
                        self.preview_mtime = mtime
            except OSError: pass
        else:
            self.detection_label.setText('Waiting for camera / detection (no fresh status)')
        self.widgets['anchor'].setEnabled(self.control_initialized and self.alive('control') and self.robot_ready()
                                          and self.pending_capture is None and not self.stopping and not self.closing)
        self.widgets['pause'].setEnabled(self.alive('control'))
        idle = not self.stopping and not self.closing and not self.alive('home') and not self.alive('control') and not self.alive('edge') and not self.pending_edge_start
        self.widgets['home'].setEnabled(idle and self.robot_ready() and not self.external_follow)
        self.widgets['control'].setEnabled(idle and self.home_completed and self.robot_ready() and not self.external_follow)
        self.capture_button.setText('Detect green edge / preview path (Enter)' if edge_mode else 'Capture & record (Enter; following unchanged)')
        self.capture_button.setEnabled(bool(status and status['detected'] and status['image_fresh'])
                                       and self.pending_capture is None and not self.closing)
        self.solve_button.setEnabled(not edge_mode and bool(status and status['samples'] >= 10) and self.pending_capture is None)
        busy=bool(edge_mode and status and status.get('busy'))
        self.widgets['edge_detect'].setEnabled(edge_mode and not busy)
        self.widgets['edge_plan'].setEnabled(bool(edge_mode and status and status.get('edge_plan')) and not busy
            and self.edge_speed.value()>0 and self.travel_speed.value()>0 and self.compensation_matches(status))
        self.widgets['edge_plan'].setToolTip('Complete planning disabled when either speed is zero' if min(self.edge_speed.value(),self.travel_speed.value())==0 else 'Generate a complete collision-checked trajectory')
        self.widgets['edge_diagnostic'].setEnabled(bool(edge_mode and status and status.get('edge_plan')) and not busy and self.compensation_matches(status))
        self.widgets['edge_execute'].setEnabled(bool(edge_mode and status and status.get('planning')) and not busy
            and self.edge_ack.isChecked() and self.robot_ready() and self.compensation_matches(status))
        self.widgets['edge_compensate'].setEnabled(not busy)
        self.widgets['edge_compensate_reset'].setEnabled(not busy)
        for field in self.compensation_fields:field.setEnabled(not busy)
        self.edge_empty_trial.setEnabled(not busy)
        self.edge_index.setEnabled(not busy)
        for widget in (self.edge_calibration,self.edge_clearance,self.edge_tilt,self.reverse_tilt,self.edge_speed,self.travel_speed,self.edge_joint_speed,self.hue_low,self.hue_high):
            widget.setEnabled(not edge_mode)
        for widget in (self.speed,self.horizon,self.linear):
            widget.setEnabled(not self.alive('control'))
        self.home_path.setEnabled(not self.alive('home') and not self.alive('control'))
        self.home_speed.setEnabled(not self.alive('home') and not self.alive('control'))
        if self.pending_capture is not None:
            if now-self.pending_capture > 12:
                reason = (status or {}).get('problem') or 'No fresh capture status'
                self.log('Capture', 'Not saved: wait timed out. '+reason)
                self.pending_capture = None
            elif status and status['ready'] and allowed and self.capture_baseline >= 0:
                self.send('capture','c')
                self.capture_baseline = -1  # One request, one capture; never repeat on the next timer tick.

    def stop(self, name, command=None):
        if self.alive(name): self.processes[name].stop(command)

    def stop_all(self):
        self.pending_edge_start=False
        self.invalidate_home()
        self.pending_capture = None
        self.stopping = True
        self.stop_remaining = True
        self.pause()
        self.stop('control','q')
        self.stop('home')
        self.stop('edge','q')

    def open_session(self):
        if self.session: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.session))

    def closeEvent(self, event):
        if not self.closing:
            self.closing = True
            self.stop_all()
            if self.observer: self.observer.done.set()
            self.log('System', 'Stopping GUI-managed processes; verify that the robot stops.')
        if any(p.alive() for p in self.processes.values()) or (self.observer and self.observer.isRunning()):
            event.ignore()
            QtCore.QTimer.singleShot(250,self.close)
        else:
            self.timer.stop()
            QtWidgets.QApplication.instance().removeEventFilter(self)
            event.accept()


def main():
    lock_path = Path(tempfile.gettempdir())/f'hand_eye_gui_{os.getuid()}.lock'
    lock = lock_path.open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('The hand-eye calibration GUI is already running; use the existing window.')
    app = QtWidgets.QApplication(sys.argv)
    window = CalibrationWindow()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    signal.signal(signal.SIGTERM, lambda *_: window.close())
    window.show()
    result = app.exec_()
    lock.close()
    return result


if __name__ == '__main__':
    raise SystemExit(main())
