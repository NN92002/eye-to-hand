"""RGB-D fabric_perception adapter for Isaac UR5e sliding grasp."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import cv2
from run_paper_slide import PaperDetector, PaperExecutor, spawn_paper, host
from paper_slide import pixels_on_table, contact_at_target
from edge_tip_path import tool_orientation, unit
from fabric_target import select_target
from fabric_short_edge import short_edge_targets, inward_offset_segment
from fabric_models import discover_models
from fabric_overlay import draw_vectors, draw_path
from fabric_fold import append_axis_aimed_fold
from calibration_comparison import load_calibration


class FabricDetector(PaperDetector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.worker = None
        self.worker_directory = None
        self.worker_log = None
        self.fabric_geometry = None
        self.folder_picker = None
        self.calibration_files = []
        self.models = []
        self.inference_model = None
        self.use_scene_pose = True
        self._autopreview_started = False

    def create_control_window(self):
        ui = host.lrbo.SCENE.ui
        self._control_window = ui.Window("Fabric sliding grasp", width=650, height=500, position_x=20, position_y=100)
        with self._control_window.frame:
            with ui.VStack(spacing=8, height=0):
                with ui.HStack(height=25):
                    self.scene_pose_model = ui.SimpleBoolModel(True)
                    ui.CheckBox(self.scene_pose_model, width=24)
                    ui.Label("Use Isaac scene camera/base pose (simulation)")
                    self.scene_pose_model.add_value_changed_fn(self.change_coordinate_source)
                ui.Label("Saved hand-eye calibration folder (used when unchecked)", height=24)
                with ui.HStack(height=28, spacing=6):
                    self.folder_model = ui.StringField().model
                    default = os.environ.get("OPENCV_CALIBRATION_FILE", "")
                    self.folder_model.set_value(str(Path(default).parent if default else host.lrbo.WORKSPACE_ROOT / "isaac_sim/calibration"))
                    ui.Button("Browse folder", width=115, clicked_fn=self.browse_folder)
                    ui.Button("Load folder", width=100, clicked_fn=self.load_folder)
                self.files_frame = ui.Frame(height=28)
                with self.files_frame:
                    self.file_combo = ui.ComboBox(0, "No calibration loaded")
                self.calibration_status = ui.Label("", height=36, word_wrap=True)
                ui.Label("Vision model folder (RGB-D nnU-Net)", height=24)
                with ui.HStack(height=28, spacing=6):
                    self.model_folder = ui.StringField().model
                    project = Path(os.environ.get('FABRIC_PROJECT','/home/n/fabric_perception'))
                    self.model_folder.set_value(str(project/'experiments'))
                    ui.Button("Browse folder", width=115, clicked_fn=self.browse_model_folder)
                    ui.Button("Scan models", width=100, clicked_fn=self.scan_models)
                self.models_frame = ui.Frame(height=28)
                self.model_status = ui.Label("", height=28, word_wrap=True)
                with ui.HStack(height=38, spacing=8):
                    ui.Button("1. Enable vision", clicked_fn=self.request_detection)
                    ui.Button("2. Generate path", clicked_fn=self.request_preview)
                    ui.Button("3. Execute motion", clicked_fn=self.request_execution)
                ui.Button("STOP", height=32, clicked_fn=self.request_stop)
                self._path_status = ui.Label("Select saved calibration, then Enable vision.", height=70, word_wrap=True)
        self.load_folder()
        self.scan_models()
        return self._control_window

    def _show_image(self, title, rgba):
        if os.environ.get("ISAAC_HEADLESS") == "1": return
        super()._show_image(title, rgba)
        window = self._image_windows[title]
        window.position_x = 700
        window.position_y = 100

    def busy(self):
        return self.worker is not None or (self.executor is not None and self.executor.active)

    def browse_folder(self):
        from omni.kit.window.filepicker import FilePickerDialog
        if self.busy():
            self._set_path_status("Stop/wait before changing calibration")
            return
        def selected(filename, directory):
            path = Path(directory) / filename if filename else Path(directory)
            if path.is_file(): path = path.parent
            self.folder_model.set_value(str(path))
            self.folder_picker.hide()
            self.load_folder()
        self.folder_picker = FilePickerDialog("Select calibration folder", allow_multi_selection=False,
            apply_button_label="Select folder", click_apply_handler=selected,
            click_cancel_handler=lambda *_: self.folder_picker.hide())

    def load_folder(self):
        if self.busy():
            self._set_path_status("Stop/wait before changing calibration")
            return
        self._invalidate_path()
        folder = Path(self.folder_model.get_value_as_string()).expanduser()
        files = []
        for pattern in ("*.yaml", "*.yml", "*.json"):
            for path in folder.glob(pattern):
                try:
                    load_calibration(path)
                    files.append(path.resolve())
                except (ValueError, OSError, KeyError, TypeError):
                    continue
        self.calibration_files = sorted(files, key=lambda path:path.name, reverse=True)
        self.files_frame.clear()
        with self.files_frame:
            self.file_combo = host.lrbo.SCENE.ui.ComboBox(0, *([p.name for p in self.calibration_files] or ["No valid calibration files"]))
        self.calibration_status.text = f"{len(files)} saved calibration files. Select the existing file to use."

    def change_coordinate_source(self, model):
        if self.busy():
            model.set_value(self.use_scene_pose)
            self._set_path_status('Stop/wait before changing coordinate source')
            return
        self.use_scene_pose = model.as_bool
        self._invalidate_path()
        self._set_path_status('Coordinate source changed; generate path again')

    def load_selected_calibration(self):
        if self.use_scene_pose:
            scene = host.lrbo.SCENE
            world_base = scene.get_prim_world_matrix(self.stage, self.robot_base_path)
            p, q = self.camera.get_world_pose(camera_axes='ros')
            world_camera = scene._matrix_from_rt(scene.quaternion_wxyz_to_matrix(q), p)
            matrix = np.linalg.inv(world_base) @ world_camera
            self.calibration_source = 'Isaac scene pose'
            return dict(matrix=matrix, ground_truth=matrix.copy(), path='isaac://current-scene',
                        metadata={'camera_resolution': f'{scene.CAMERA_RESOLUTION[0]} x {scene.CAMERA_RESOLUTION[1]}'})
        index = self.file_combo.model.get_item_value_model().as_int
        if not self.calibration_files or not 0 <= index < len(self.calibration_files):
            raise ValueError("Choose a folder containing saved calibration YAML/JSON")
        self.calibration_source = "Saved file"
        return load_calibration(self.calibration_files[index])

    def browse_model_folder(self):
        from omni.kit.window.filepicker import FilePickerDialog
        if self.busy():
            self._set_path_status('Wait/stop before changing models')
            return
        def selected(filename, directory):
            path = Path(directory)/filename if filename else Path(directory)
            if path.is_file(): path = path.parent
            self.model_folder.set_value(str(path))
            self.folder_picker.hide()
            self.scan_models()
        self.folder_picker = FilePickerDialog('Select vision model folder', allow_multi_selection=False,
            apply_button_label='Select folder', click_apply_handler=selected,
            click_cancel_handler=lambda *_: self.folder_picker.hide())

    def scan_models(self):
        if self.busy():
            self._set_path_status('Wait/stop before changing models')
            return
        self._invalidate_path()
        self.fabric_geometry = None
        self.models = discover_models(self.model_folder.get_value_as_string())
        default = os.environ.get('FABRIC_EXPERIMENT','custom_rgbd_eight_finetune_20261110')
        index = next((i for i, record in enumerate(self.models)
                      if Path(record['experiment']).name == default and record['checkpoint'].endswith('checkpoint_final.pth')), 0)
        self.models_frame.clear()
        with self.models_frame:
            self.model_combo = host.lrbo.SCENE.ui.ComboBox(index, *([r['label'] for r in self.models] or ['No compatible models']))
        self.model_combo.model.add_item_changed_fn(self.model_changed)
        self.model_status.text = f'{len(self.models)} RGB-D checkpoints. Switching requires new vision detection.'

    def selected_model(self):
        index = self.model_combo.model.get_item_value_model().as_int
        if not self.models or not 0 <= index < len(self.models):
            raise ValueError('Select a compatible RGB-D model first')
        return self.models[index]['checkpoint']

    def model_changed(self, *_):
        if self.busy():
            self._set_path_status('Selection applies to the next detection; current operation keeps its model')
            return
        self._invalidate_path()
        self.fabric_geometry = None
        self._set_path_status('Model changed. Enable vision again before generating a path.')

    def clear_detection(self):
        if self.worker is not None:
            self._set_path_status('Inference running; wait for completion before clearing')
            return
        super().clear_detection()
        self.fabric_geometry = None

    def request_detection(self):
        if self.busy():
            self._set_path_status('Motion/inference already running')
            return
        try:
            self.load_selected_calibration()
            self.inference_model = self.selected_model()
            self.fabric_geometry = None
            super().request_detection()
        except Exception as error:
            self._set_path_status(f'Vision rejected: {error}')

    def request_preview(self):
        if self.busy():
            self._set_path_status('Wait for vision/motion to finish')
            return
        if self.fabric_geometry is None or self.selected_model() != self.inference_model:
            self._set_path_status('Enable vision with the selected model first')
            return
        super().request_preview()

    def request_execution(self):
        if self.busy():
            self._set_path_status('Wait for current operation to finish')
            return
        if self.selected_model() != self.inference_model:
            self._set_path_status("Model changed; enable vision and generate path again")
            return
        super().request_execution()

    def update_detection(self, rgba, show_window=True):
        if self.worker is not None or (self._frozen and not self._detect_requested): return
        frame = self.camera.get_current_frame()
        rgb = frame.get('rgb')
        if rgb is None: rgb = rgba
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.size == 0: return
        self.rgb_frame = rgb[..., :3].astype(np.uint8).copy()
        if self._detect_requested:
            self._detect_requested = False
            self._frozen = True
            self.target_edge = None
            self.fabric_geometry = None
            try:
                depth = frame.get('distance_to_image_plane')
                if depth is None or np.asarray(depth).shape != self.rgb_frame.shape[:2]:
                    raise ValueError('Need aligned RGB/optical-Z depth from the same camera frame')
                depth = np.asarray(depth, dtype=np.float32).copy()
                depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
                if not np.any(depth > 0): raise ValueError('No valid depth pixels')
                scene = host.lrbo.SCENE
                self.captured_intrinsics = self.camera.get_intrinsics_matrix().copy()
                self.captured_world_base = scene.get_prim_world_matrix(self.stage, self.robot_base_path).copy()
                p, q = self.camera.get_world_pose(camera_axes='ros')
                world_camera = scene._matrix_from_rt(scene.quaternion_wxyz_to_matrix(q), p)
                self.captured_camera_gt = np.linalg.inv(self.captured_world_base) @ world_camera
                self.captured_cube_world = scene.get_prim_world_matrix(self.stage, '/GreenCube').copy()
                project = Path(os.environ.get('FABRIC_PROJECT', '/home/n/fabric_perception'))
                python = Path(os.environ.get('FABRIC_PYTHON', str(project/'experiments/nnunet_v2_AB/venv/bin/python')))
                if not python.is_file(): raise ValueError(f'Fabric Python missing: {python}')
                self.worker_directory = tempfile.TemporaryDirectory(prefix='isaac_fabric_')
                folder = Path(self.worker_directory.name)
                np.savez_compressed(folder/'frame.npz', rgb=self.rgb_frame, depth=depth)
                if os.environ.get('FABRIC_FRAME_DIAGNOSTICS'):
                    np.savez_compressed(os.environ['FABRIC_FRAME_DIAGNOSTICS'], rgb=self.rgb_frame, depth=depth)
                    print(f'RGB diagnostic range: {self.rgb_frame.min()}..{self.rgb_frame.max()}', flush=True)
                self.worker_log = open(folder/'worker.log', 'w+')
                # Isaac's LD/Python paths must not leak into the model environment.
                env = os.environ.copy()
                for name in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONEXE', 'LD_LIBRARY_PATH', 'LD_PRELOAD'):
                    env.pop(name, None)
                self.worker_started = time.monotonic()
                self.worker = subprocess.Popen([str(python), str(Path(__file__).with_name('fabric_worker.py')),
                    '--project', str(project), '--checkpoint', self.inference_model,
                    '--device', os.environ.get('FABRIC_DEVICE','cuda'), '--input', str(folder/'frame.npz'),
                    '--output', str(folder/'geometry.json')], env=env, stdout=self.worker_log, stderr=subprocess.STDOUT)
                self._set_path_status('Fabric RGB-D inference running; simulation remains responsive')
            except Exception as error:
                self._set_path_status(f'Fabric capture rejected: {error}')
        if show_window:
            self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(self.rgb_frame, cv2.COLOR_RGB2RGBA))

    def close(self):
        if self.folder_picker is not None: self.folder_picker.hide()
        if self.worker is not None:
            self.worker.terminate()
            try: self.worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.worker.kill(); self.worker.wait(timeout=2)
            self.worker = None
        if self.worker_log is not None: self.worker_log.close()
        if self.worker_directory is not None: self.worker_directory.cleanup()
        super().close()

    def process_commands(self):
        if os.environ.get('FABRIC_AUTOPREVIEW') == '1' and not self._autopreview_started and self.world is not None and self.world.current_time > 2.:
            self._autopreview_started = True
            self.request_detection()
        if self.worker is not None and time.monotonic()-self.worker_started > 300:
            self.worker.kill()
        if self.worker is not None and self.worker.poll() is not None:
            try:
                if self.worker.returncode:
                    self.worker_log.flush(); self.worker_log.seek(0)
                    raise ValueError(self.worker_log.read()[-3000:])
                geometry = json.loads((Path(self.worker_directory.name)/'geometry.json').read_text())
                overlay, self.fabric_vectors = draw_vectors(self.rgb_frame, geometry)
                self.fabric_geometry = geometry
                # Recognition display must not depend on grasp target validity.
                self.target_edge = {'kind': 'fabric vectors'}
                self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA))
                if os.environ.get("FABRIC_AUTOPREVIEW") == "1": self._preview_requested = True
                count = len(self.fabric_vectors['corner'])
                self._set_path_status(f'Vector geometry ready: {count} corners. Red=corner, yellow=outer edge, green=inner edge. Generate path when ready.')
                print(f'Fabric model: {geometry["model"]}; threshold={geometry["threshold"]}', flush=True)
            except Exception as error:
                self._set_path_status(f'Fabric inference rejected: {error}')
            finally:
                self.worker = None
                self.worker_log.close(); self.worker_log = None
                self.worker_directory.cleanup(); self.worker_directory = None
        super().process_commands()

    def _invalidate_path(self):
        super()._invalidate_path()
        if self.stage is not None:
            self.stage.RemovePrim('/PaperSlidePreview')
        if self.fabric_geometry is not None and self.rgb_frame is not None:
            overlay, _ = draw_vectors(self.rgb_frame, self.fabric_geometry)
            self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA))

    def build_path_preview(self):
        self._invalidate_path()
        super().build_path_preview()
        plan = self.path_plan
        world_camera = plan['world_base'] @ plan['base_camera']
        overlay = draw_path(self.rgb_frame, self.fabric_geometry, plan, world_camera, self.captured_intrinsics)
        self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA))
        from pxr import UsdGeom, Gf
        # Raise only preview geometry so the thin cloth cannot hide the line.
        visible_contact = plan['contact'] + [0.,0.,.002]
        curve = UsdGeom.BasisCurves(self.stage.GetPrimAtPath('/PaperSlidePreview/Contact'))
        curve.GetPointsAttr().Set([Gf.Vec3f(*map(float,p)) for p in visible_contact])
        curve.GetWidthsAttr().Set([.004])
        for name, point, color in [('Start',visible_contact[0],(0,1,1)),
                                    ('GraspCorner',visible_contact[-1],(1,0,.8))]:
            sphere=UsdGeom.Sphere.Define(self.stage,'/PaperSlidePreview/'+name)
            sphere.CreateRadiusAttr(.005)
            sphere.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdGeom.XformCommonAPI(sphere.GetPrim()).SetTranslate(Gf.Vec3d(*map(float,point)))
        for name,key,color in [('UprightTCP','upright_tcp',(0.2,1,0.4)),('FoldTipArc','fold_tip',(1,.3,.7)),('FoldTCPArc','fold_tcp',(.4,.7,1))]:
            if key not in plan: continue
            points=plan[key]
            curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/'+name)
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
            curve.CreateWidthsAttr([.003]);curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if plan.get('axis_aimed_fold'):
            for label,index in [('Aim',plan['axis_alignment_index']),('Stop',-1)]:
                p=plan['fold_tcp'][index];z=plan['fold_rotations'][index,:,2]
                curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/ToolZ'+label)
                curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2])
                curve.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in [p,p+.08*z]])
                curve.CreateWidthsAttr([.003]);curve.SetWidthsInterpolation('constant')
                curve.CreateDisplayColorAttr([Gf.Vec3f(.1,1,.2)])
        if 'fold_stop_point' in plan:
            sphere=UsdGeom.Sphere.Define(self.stage,'/PaperSlidePreview/FoldStopBeforeTable')
            sphere.CreateRadiusAttr(.005);sphere.CreateDisplayColorAttr([Gf.Vec3f(1,.2,.1)])
            UsdGeom.XformCommonAPI(sphere.GetPrim()).SetTranslate(Gf.Vec3d(*map(float,plan['fold_stop_point'])))
        if 'inset_edge_world' in plan:
            points=plan['inset_edge_world']+[0.,0.,.002]
            curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/InsetEdge30mm')
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
            curve.CreateWidthsAttr([.004]);curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(.7,.2,1)])
        if 'approach_tcp' in plan:
            points=plan['approach_tcp']
            curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/ValidatedApproach')
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
            curve.CreateWidthsAttr([.003]);curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(1,1,0)])
        self._set_path_status('IK VALIDATED PREVIEW: yellow=approach; cyan=perpendicular to SHORT edge; purple=inset axis; pink=arc to aim tool Z, then rigid rotation; stops before table contact. Execute motion to move.')
        if os.environ.get('FABRIC_TEST_EXECUTE') == '1': self.request_execution()

    def make_contact_plan(self, model, world_camera, table):
        if self.fabric_geometry is None: raise ValueError('Run fabric inference first')
        scene=host.lrbo.SCENE
        candidates=short_edge_targets(self.fabric_geometry,self.captured_intrinsics,world_camera,
                                      table+.0005,self.captured_world_base[:2,3])
        _,axis,roll,_=model.closed_tip(scene.ROBOTIQ_JOINT_MULTIPLIERS)
        errors=[]
        for candidate_index,candidate in enumerate(candidates):
            points=pixels_on_table(candidate['pixels'],self.captured_intrinsics,world_camera,table+.0005)
            edge=unit(points[1]-points[0]);inward=unit(points[2]-points[0])
            rotation,_,_=tool_orientation(edge,[0,0,1],axis,roll,45.,toward=inward)
            direction=unit(np.cross([0,0,1],edge))
            if direction@inward<0:direction*=-1
            plan=contact_at_target(model,scene.ROBOTIQ_JOINT_MULTIPLIERS,points[0],rotation,direction,table)
            plan['selected_edge_world']=candidate['world_edge'].copy()
            plan['inset_edge_world']=inward_offset_segment(candidate['world_edge'],direction,.03)
            plan['inset_distance_m']=.03
            append_axis_aimed_fold(plan,model,scene.ROBOTIQ_JOINT_MULTIPLIERS)
            plan.update(world_base=self.captured_world_base.copy(),paper_pose=self.captured_cube_world.copy())
            checker=PaperExecutor(scene,self.stage,self.robot,self.world,self.robot_base_path,
                                  self.tool_path,model,host,self._set_path_status)
            try:
                checker.preflight(plan)
                plan['short_edge_length_m']=candidate['length_m']
                self.target_pixels=candidate['pixels']
                print(f'SHORT EDGE selected: {candidate["length_m"]:.4f}m; candidate={candidate_index}; inward={direction.tolist()}',flush=True)
                return plan
            except ValueError as error:
                errors.append(f'short-edge corner {candidate_index}: {error}')
                print(f'Candidate rejected: {errors[-1]}',flush=True)
            finally:
                checker.close()
        raise ValueError('No feasible short-edge grasp. '+' | '.join(errors))


def spawn_fabric_proxy(world, stage):
    scene = host.lrbo.SCENE
    if os.environ.get('ISAAC_HEADLESS') == '1':
        from pxr import UsdLux
        light = UsdLux.DomeLight.Define(stage, '/FabricHeadlessLight')
        light.CreateIntensityAttr(1000.)
    rng = np.random.default_rng()
    yaw = np.radians(float(os.environ['FABRIC_TEST_YAW_DEG'])) if 'FABRIC_TEST_YAW_DEG' in os.environ else rng.uniform(-np.pi, np.pi)
    size = np.array([.50, .25, .0005])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    extent = np.abs(rotation) @ (size[:2]/2)
    available = np.minimum(np.array([scene.TABLE_WIDTH, scene.TABLE_DEPTH])/2-extent-.04, [.08,.04])
    if np.any(available <= 0): raise ValueError('Fabric and slide margin do not fit table')
    xy = scene.WORKSPACE_CENTER[:2]+rng.uniform(-available, available)
    if os.environ.get('FABRIC_TEST_CENTER_XY'):
        xy=np.fromstring(os.environ['FABRIC_TEST_CENTER_XY'],sep=',')
        if xy.shape!=(2,) or np.any(abs(xy-scene.WORKSPACE_CENTER[:2])>available):
            raise ValueError('Test cloth center is outside allowed workspace')
    proxy = scene.FixedCuboid(prim_path='/GreenCube', name='fabric_proxy', size=1., scale=size,
        position=np.r_[xy, scene.TABLE_HEIGHT+scene.TABLE_THICKNESS+size[2]/2],
        orientation=np.array([np.cos(yaw/2),0.,0.,np.sin(yaw/2)]), color=np.ones(3))
    from pxr import UsdPhysics
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath('/GreenCube')).CreateCollisionEnabledAttr(False)
    world.scene.add(proxy)
    print(f'White fabric: 0.50 x 0.25 m; center={xy.tolist()}; yaw={np.degrees(yaw):.1f}', flush=True)
    return proxy


def configure_fabric_scene(scene):
    if os.environ.get("ISAAC_HEADLESS") == "1": scene.create_d435_viewport = lambda: None
    scene.TABLE_WIDTH = 1.40
    scene.TABLE_DEPTH = 1.00
    scene.UR5E_BASE_POSITION = np.array([scene.WORKSPACE_CENTER[0],
        scene.WORKSPACE_CENTER[1]-scene.TABLE_DEPTH/2,
        scene.TABLE_HEIGHT+scene.TABLE_THICKNESS], dtype=np.float32)
    scene.UR5E_BASE_YAW_DEG = 90.
    scene.CAMERA_POSITION = np.array([scene.WORKSPACE_CENTER[0], .65, .85], dtype=np.float32)
    scene.CAMERA_TARGET = np.array([scene.WORKSPACE_CENTER[0], .08,
        scene.TABLE_HEIGHT+scene.TABLE_THICKNESS], dtype=np.float32)
    original_create_camera = scene.create_d435

    def create_zoomed_camera():
        camera = original_create_camera()
        camera.set_focal_length(1.88 * 2.30)
        return camera

    scene.create_d435 = create_zoomed_camera
    print('Fabric scene: table 1.40 x 1.00 m; base at long-edge center; oblique camera from opposite side', flush=True)
    return install_fabric_initial_pose(scene)


# Native Isaac joint order: shoulder pan/lift, elbow, wrist 1/2/3.
FABRIC_INITIAL_JOINTS_DEG = np.array([90., -90., 90., -90., -90., 0.])


def install_fabric_initial_pose(scene):
    """Initialize before the detector/UI starts; preserve other scene modes."""
    original_finalize = scene.finalize_ur5e_articulation

    def finalize_with_clear_view(robot):
        result = original_finalize(robot)
        _, arm_indices, gripper_indices, _, _ = result
        positions = np.asarray(robot.get_joint_positions()).copy()
        positions[arm_indices] = np.radians(FABRIC_INITIAL_JOINTS_DEG)
        positions[gripper_indices] = 0.
        robot.set_joints_default_state(positions=positions, velocities=np.zeros_like(positions))
        robot.set_joint_positions(positions)
        robot.set_joint_velocities(np.zeros_like(positions))
        robot.get_articulation_controller().apply_action(scene.ArticulationAction(joint_positions=positions))
        print(f'Fabric initial pose (Isaac native degrees): {FABRIC_INITIAL_JOINTS_DEG.tolist()}', flush=True)
        return result

    scene.finalize_ur5e_articulation = finalize_with_clear_view
    return scene


if __name__ == '__main__':
    original_load_scene = host.lrbo._load_scene_module
    host.lrbo._load_scene_module = lambda: configure_fabric_scene(original_load_scene())
    host.PATH_ARM_STIFFNESS = 100000.0
    host.PATH_ARM_DAMPING = 2000.0
    host._start_detection_control_gui = lambda _scene: {'refresh': lambda: None}
    host.CubeEdgeDetector = FabricDetector
    host.spawn_random_green_cube = spawn_fabric_proxy
    host.main()
