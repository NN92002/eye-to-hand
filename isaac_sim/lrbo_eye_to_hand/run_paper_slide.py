"""Isaac UR5e paper sliding grasp. Reuses host scene and calibration UI."""
import numpy as np
import cv2
import run_lrbo_cube_edge as host
from edge_tip_path import URDFModel, SlowEdgeExecutor, quaternion, transform_points, PAD_FRAMES, unit
from paper_slide import detect_paper, pixels_on_table, contact_path, support
from continuous_ik import solve_pose
from motion_completion import upright_mirror_settled
from contact_tracking import measured_pad_contact, measured_gripper_clearance


class PaperExecutor(SlowEdgeExecutor):
    def _checked_target(self, previous, target, plan, geometry, lower, upper):
        count=len(self.arm_indices)
        if np.any(target[:count]<lower) or np.any(target[:count]>upper):
            raise ValueError('Joint limit violation')
        names=list(self.scene.ROBOTIQ_JOINT_MULTIPLIERS)
        table=self.scene.TABLE_HEIGHT+self.scene.TABLE_THICKNESS
        for blend in (.25,.5,.75,1.):
            sample=previous+blend*(target-previous)
            values=dict(zip(self.solver.get_joint_names(),sample[:count]))
            values.update(zip(names,sample[count:]))
            for link,vertices in geometry:
                if link in ('world','base','base_link','base_link_inertia'):continue
                points=transform_points(plan['world_base']@self.model.pose(link,values),vertices)
                on_table=np.all(abs(points[:,:2]-self.scene.WORKSPACE_CENTER[:2])<=np.array([self.scene.TABLE_WIDTH,self.scene.TABLE_DEPTH])/2,axis=1)
                tolerance=.0005 if link==plan['pad'] else 0.
                if np.any(on_table & (points[:,2]<table-tolerance)):
                    raise ValueError(f'{link} penetrates table')

    def preflight(self,plan):
        if self.active: raise ValueError('Already moving')
        q=self._solver()
        self.plan=plan
        ratios=np.array(list(self.scene.ROBOTIQ_JOINT_MULTIPLIERS.values()))
        fingers=self._joints()[self.gripper_indices]
        if np.max(abs(fingers))>.025: raise ValueError('Gripper must be open before planning')
        lower,upper=self.solver.get_cspace_position_limits()
        geometry=self.model.collision_vertices()
        initial=np.r_[q,fingers]
        rotation=plan['rotation']
        from edge_tip_path import linear_path
        errors=[]
        # Solve a high pre-start pose, then validate a finely sampled joint-space
        # transition. Avoid forcing an arbitrary park-to-grasp Cartesian rotation
        # through singular/unreachable poses.
        seeds=[q.copy()]
        for shoulder,elbow,wrist in ((-90,90,-90),(-60,100,-130),(-120,120,-90)):
            seed=q.copy();seed[1:4]=np.radians([shoulder,elbow,wrist]);seeds.append(seed)
        fk=lambda angles:self.solver.compute_forward_kinematics('tool0',angles)
        for height in (.10,.18,.26):
            pre=plan['tcp'][0]+[0,0,height]
            for seed_index,seed in enumerate(seeds):
                try:
                    goal,ok=self.solver.compute_inverse_kinematics('tool0',pre,quaternion(rotation),warm_start=seed,
                        position_tolerance=.0001,orientation_tolerance=.001)
                    if ok:
                        goal=self._nearest_solution(goal,q,lower,upper,'pre-start')
                    else:
                        goal=solve_pose(fk,pre,rotation,seed,lower,upper)
                    samples=[initial.copy()];phases=['current']
                    n=max(2,int(np.ceil(max(abs(goal-q))/np.radians(3))))
                    for f in np.linspace(0,1,n+1)[1:]:
                        target=np.r_[q+f*(goal-q),np.zeros(len(ratios))]
                        self._checked_target(samples[-1],target,plan,geometry,lower,upper)
                        samples.append(target);phases.append('joint approach')
                    current=goal
                    poses=[(p,rotation,0.,'lower to slide') for p in linear_path(pre,plan['tcp'][0],.001)[1:]]
                    poses += [(p,rotation,0.,'short-side slide') for p in plan['tcp'][1:]]
                    poses += [(p,rotation,angle,'contact closure') for p,angle in plan['closure']]
                    if 'upright_tcp' in plan:
                        poses += [(p,r,.7,'upright at corner') for p,r in zip(plan['upright_tcp'][1:],plan['upright_rotations'][1:])]
                    if 'fold_tcp' in plan:
                        fold_phases=plan.get('fold_phases',['mirror transfer' if 'mirror_target' in plan else 'inward fold']*len(plan['fold_tcp']))
                        poses += [(p,r,.7,phase) for p,r,phase in zip(plan['fold_tcp'][1:],plan['fold_rotations'][1:],fold_phases[1:])]
                    for index,(position,target_rotation,angle,phase) in enumerate(poses):
                        try:
                            solution=solve_pose(fk,position,target_rotation,current,lower,upper,max_delta=np.radians(8))
                        except ValueError as error:
                            raise ValueError(f'{phase} waypoint {index}: {error}') from error
                        target=np.r_[solution,angle*ratios]
                        self._checked_target(samples[-1],target,plan,geometry,lower,upper)
                        samples.append(target);phases.append(phase);current=solution
                    times=[0.];tcp_path=[]
                    last_tcp=self._matrix(self.tool_path)[:3,3]
                    for previous,target in zip(samples[:-1],samples[1:]):
                        tcp,_=self.solver.compute_forward_kinematics('tool0',target[:len(q)])
                        delta=max(abs(target-previous))
                        duration=max(.1,1.875*delta/self.settings.JOINT_SPEED_RAD_S,
                                     np.sqrt(5.78*delta/self.settings.JOINT_ACCEL_RAD_S2),
                                     1.875*np.linalg.norm(tcp-last_tcp)/self.settings.TIP_SPEED_M_S)
                        times.append(times[-1]+duration);tcp_path.append(tcp);last_tcp=tcp
                    self.samples=np.array(samples);self.times=np.array(times);self.phases=phases
                    plan['approach_tcp']=np.array(tcp_path[:n])
                    print(f'Preflight passed: height={height:.2f}m seed={seed_index}; {len(samples)} samples; {times[-1]:.1f}s',flush=True)
                    return
                except ValueError as error:
                    errors.append(f'height={height:.2f}, seed={seed_index}: {error}')
        raise ValueError('No validated approach: '+' | '.join(errors))

    @staticmethod
    def _nearest_solution(solution,previous,lower,upper,phase):
        equivalents=np.asarray(solution)[:,None]+2*np.pi*np.arange(-2,3)
        distance=abs(equivalents-previous[:,None])
        distance[(equivalents<lower[:,None]) | (equivalents>upper[:,None])]=np.inf
        choice=distance.argmin(axis=1)
        if not np.all(np.isfinite(distance[np.arange(len(previous)),choice])):
            raise ValueError(f'{phase}: joint limits have no equivalent IK solution')
        return equivalents[np.arange(len(previous)),choice]

    def start(self,plan):
        self.preflight(plan)
        self._contact_min_error=np.inf
        self._contact_max_error=-np.inf
        self._contact_count=0
        controller=self.robot.get_articulation_controller()
        kps,kds=controller.get_gains()
        kps=np.asarray(kps).reshape(-1).copy();kds=np.asarray(kds).reshape(-1).copy()
        kps[self.arm_indices]=self.settings.PATH_ARM_STIFFNESS
        kds[self.arm_indices]=self.settings.PATH_ARM_DAMPING
        controller.set_gains(kps=kps,kds=kds,save_to_usd=False)
        self.last_time=float(self.world.current_time);self.elapsed=0.
        self.active=True
        self._last_phase = None
        self.status('Executing validated approach, short-side slide, closure and inset-axis fold')

    def tick(self):
        if not self.active: return
        try:
            now = float(self.world.current_time)
            if now < self.last_time: raise ValueError('Simulation reset')
            self.elapsed += now-self.last_time; self.last_time = now
            if not np.allclose(self._matrix(self.base_path), self.plan['world_base'], atol=1e-5):
                raise ValueError('Base moved')
            if not np.allclose(self._matrix('/GreenCube'), self.plan['paper_pose'], atol=1e-5):
                raise ValueError('Paper moved; detect again')
            i = min(len(self.times)-2, max(0, np.searchsorted(self.times, self.elapsed)-1))
            phase = self.phases[i+1]
            if phase != self._last_phase:
                self.status(f'Moving: {phase}; simulation {self.elapsed:.1f}/{self.times[-1]:.1f}s')
                self._last_phase = phase
            f = np.clip((self.elapsed-self.times[i])/(self.times[i+1]-self.times[i]), 0, 1)
            f = 10*f**3-15*f**4+6*f**5
            target = self.samples[i]+f*(self.samples[i+1]-self.samples[i])
            indices = np.r_[self.arm_indices, self.gripper_indices]
            all_actual=self._joints()
            actual = all_actual[indices]
            if max(abs(actual-target)) > .15:
                worst=int(np.argmax(abs(actual-target)))
                name=list(self.robot.dof_names)[indices[worst]]
                raise ValueError(f'Tracking error: {name} {np.degrees(actual[worst]-target[worst]):.2f} deg at {self.elapsed:.3f}s during {phase}')
            # Compare commanded and measured support heights, including closure.
            ratios = self.scene.ROBOTIQ_JOINT_MULTIPLIERS
            main_index = list(ratios).index('robotiq_finger_joint')
            expected_tcp, expected_rotation = self.solver.compute_forward_kinematics('tool0', target[:len(self.arm_indices)])
            _, expected_offset = support(self.model, ratios, target[len(self.arm_indices)+main_index],
                                          expected_rotation, self.plan['pad'])
            expected_height = (expected_tcp+expected_rotation@expected_offset)[2]
            table = self.scene.TABLE_HEIGHT+self.scene.TABLE_THICKNESS
            if phase in ('lower to slide','short-side slide','contact closure','upright at corner','mirror transfer','arc to aim reference') and expected_height < table+.002:
                contact=measured_pad_contact(self.model,list(self.robot.dof_names),all_actual,
                                             self.plan['world_base'],self.plan['pad'])
                height=contact[2]
                error_mm=float((height-table)*1000)
                self._contact_min_error=min(self._contact_min_error,error_mm)
                self._contact_max_error=max(self._contact_max_error,error_mm)
                self._contact_count+=1
                if height < table-.001 or height > table+.003:
                    raise ValueError(f'Contact height error (all-joint FK): {error_mm:.2f} mm during {phase}; expected={(expected_height-table)*1000:.2f} mm; joints_deg={np.degrees(actual-target).round(3).tolist()}')
            if phase == 'rigid reference rotation' and self.plan.get('axis_aimed_fold'):
                clearance=measured_gripper_clearance(self.model,list(self.robot.dof_names),all_actual,
                                                     self.plan['world_base'],table)
                measured=self._matrix(self.tool_path)
                axis=unit(self.plan['fold_axis'][1]-self.plan['fold_axis'][0])
                toward=self.plan['fold_axis'][0]-measured[:3,3]
                toward-=axis*(toward@axis)
                aim_error=np.arccos(np.clip(measured[:3,2]@unit(toward),-1.,1.))
                if aim_error>np.radians(2.):
                    raise ValueError(f'Tool Z departed reference line by {np.degrees(aim_error):.2f} deg')
                if clearance<.001:
                    raise ValueError(f'Gripper table clearance too small: {clearance*1000:.2f} mm')
            if phase == 'mirror transfer' and self.plan.get('tool_axis_vertical'):
                measured=self._matrix(self.tool_path)
                error=np.arccos(np.clip(measured[:3,2]@np.array([0.,0.,-1.]),-1.,1.))
                if error>np.radians(2.):raise ValueError(f'Tool Z departed vertical by {np.degrees(error):.2f} deg')
            self._apply(target, indices)
            if self.elapsed > self.times[-1]:
                desired_p,desired_r=self.solver.compute_forward_kinematics('tool0',self.samples[-1][:len(self.arm_indices)])
                measured=self._matrix(self.tool_path)
                position_error=float(np.linalg.norm(measured[:3,3]-desired_p))
                angular_error=float(np.arccos(np.clip((np.trace(desired_r.T@measured[:3,:3])-1)/2,-1,1)))
                arm_error=float(max(abs(actual[:len(self.arm_indices)]-target[:len(self.arm_indices)])))
                finger_error=float(max(abs(actual[len(self.arm_indices):]-target[len(self.arm_indices):])))
                main_angle=float(actual[len(self.arm_indices)+main_index])
                ready=(upright_mirror_settled(arm_error,finger_error,position_error,angular_error,main_angle)
                       if self.plan.get('tool_axis_vertical') or self.plan.get('axis_aimed_fold') else max(abs(actual-target)) < .015)
                if ready:
                    self.active = False
                    if self.plan.get('axis_aimed_fold'):
                        message=f'Completed; holding before table contact. Arc={self.plan["fold_angle_deg"]:.2f} deg; planned gripper clearance={self.plan["fold_clearance_m"]*1000:.1f} mm.'
                    elif 'mirror_target' in self.plan:
                        message=('Completed; holding mirror target (+60 mm inward), tool Z vertical.'
                                 if self.plan.get('tool_axis_vertical') else
                                 'Completed; holding mirror target (+60 mm inward), tool orientation stays 45 deg.')
                    elif 'fold_tcp' in self.plan:
                        message='Completed; holding inward fold pose.'
                    else:
                        message='Completed; holding closed grasp at table. No lift requested.'
                    print(f'Contact trace: {self._contact_count} samples; min={self._contact_min_error:.3f} mm max={self._contact_max_error:.3f} mm',flush=True)
                    self.status(message+f' TCP error={position_error*1000:.3f} mm; orientation={np.degrees(angular_error):.3f} deg; gripper main={main_angle/.7*100:.1f}%.')
                elif self.elapsed > self.times[-1]+5:
                    raise ValueError(f'Settling timeout: TCP error {position_error*1000:.3f} mm, orientation {np.degrees(angular_error):.3f} deg; joint errors deg={np.degrees(actual-target).round(3).tolist()}')
        except Exception as error:
            self.stop(str(error))


def spawn_paper(world, stage):
    scene = host.lrbo.SCENE
    rng = np.random.default_rng()
    yaw = rng.uniform(-np.pi, np.pi)
    size = np.array([.21, .148, .0005])
    extent = np.abs(np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])) @ (size[:2]/2)
    available = np.array([scene.TABLE_WIDTH, scene.TABLE_DEPTH])/2-extent-.07
    if np.any(available <= 0): raise ValueError('Paper and approach margin do not fit table')
    xy = scene.WORKSPACE_CENTER[:2]+rng.uniform(-available, available)
    paper = scene.FixedCuboid(prim_path='/GreenCube', name='paper_proxy', size=1., scale=size,
        position=np.r_[xy, scene.TABLE_HEIGHT+scene.TABLE_THICKNESS+size[2]/2],
        orientation=np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)]), color=np.array([0., .8, .1]))
    # Visual rigid proxy: no collider, so table-contact fingers can enter the thin sheet.
    from pxr import UsdPhysics
    prim = stage.GetPrimAtPath('/GreenCube')
    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    world.scene.add(paper)
    return paper


class PaperDetector(host.CubeEdgeDetector):
    def update_detection(self, rgba, show_window=True):
        if self._frozen and not self._detect_requested: return
        frame = self.camera.get_current_frame()
        image = frame.get('rgb')
        if image is None: image = rgba
        image = np.asarray(image)
        if image.ndim != 3 or image.size == 0: return
        self.rgb_frame = image[..., :3].astype(np.uint8).copy()
        display = self.rgb_frame.copy()
        if self._detect_requested:
            self._detect_requested = False; self._frozen = True
            self.target_edge = None
            try:
                self.green_mask, self.paper_pixels = detect_paper(self.rgb_frame)
                self.captured_intrinsics = self.camera.get_intrinsics_matrix().copy()
                scene = host.lrbo.SCENE
                self.captured_world_base = scene.get_prim_world_matrix(self.stage, self.robot_base_path).copy()
                p, q = self.camera.get_world_pose(camera_axes='ros')
                world_camera = scene._matrix_from_rt(scene.quaternion_wxyz_to_matrix(q), p)
                self.captured_camera_gt = np.linalg.inv(self.captured_world_base) @ world_camera
                self.captured_cube_world = scene.get_prim_world_matrix(self.stage, '/GreenCube').copy()
                self.target_edge = {'p1': self.paper_pixels[0], 'p2': self.paper_pixels[1]}
                cv2.polylines(display, [self.paper_pixels], True, (255, 0, 0), 2)
                for i, point in enumerate(self.paper_pixels):
                    cv2.circle(display, tuple(point), 5, (255,255,0), -1)
                    cv2.putText(display, str(i), tuple(point), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
                self._preview_requested = True
            except ValueError as error: self._set_path_status(str(error))
        if show_window: self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(display, cv2.COLOR_RGB2RGBA))

    def make_contact_plan(self, model, world_camera, table):
        corners = pixels_on_table(self.paper_pixels, self.captured_intrinsics, world_camera, table+.0005)
        return contact_path(model, host.lrbo.SCENE.ROBOTIQ_JOINT_MULTIPLIERS, corners, table)

    def build_path_preview(self):
        if self.executor is not None and self.executor.active: raise ValueError('Stop first')
        self.path_plan = None
        if self.target_edge is None: raise ValueError('Detect paper first')
        scene = host.lrbo.SCENE
        selected = self.load_selected_calibration()
        if selected['ground_truth'] is None or not np.allclose(selected['ground_truth'], self.captured_camera_gt, atol=1e-5):
            raise ValueError('Saved calibration camera/base pose does not match scene')
        world_camera = self.captured_world_base @ selected['matrix']
        table = scene.TABLE_HEIGHT+scene.TABLE_THICKNESS
        model = URDFModel(scene.SOURCE_URDF)
        plan = self.make_contact_plan(model, world_camera, table)
        half = np.array([scene.TABLE_WIDTH, scene.TABLE_DEPTH])/2-.005
        if np.any(abs(plan['contact'][:, :2]-scene.WORKSPACE_CENTER[:2]) > half):
            raise ValueError('Slide starts outside table; generate another scene')
        plan.update(world_base=self.captured_world_base.copy(), paper_pose=self.captured_cube_world.copy(),
                    calibration_source=self.calibration_source, calibration_file=selected['path'],
                    base_camera=selected['matrix'], camera_gt=self.captured_camera_gt.copy(), cube_world=self.captured_cube_world.copy())
        from pxr import UsdGeom, Gf
        self.stage.RemovePrim('/PaperSlidePreview')
        for name, points, color in [('Contact', plan['contact'], (0,1,1)), ('TCP', plan['tcp'], (1,.5,0)),
                                     ('ClosureTCP', np.array([p for p, _ in plan['closure']]), (.2,.5,1))]:
            curve = UsdGeom.BasisCurves.Define(self.stage, '/PaperSlidePreview/'+name)
            curve.CreateTypeAttr('linear'); curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points]); curve.CreateWidthsAttr([.002])
            curve.SetWidthsInterpolation('constant'); curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if self.executor is not None: self.executor.close()
        self.executor = PaperExecutor(scene, self.stage, self.robot, self.world, self.robot_base_path,
                                      self.tool_path, model, host, self._set_path_status)
        self.path_plan = plan
        self._set_path_status(f'Paper preview: outside normal -> corner, 45 degrees, contact pad={plan["pad"]}. OPEN then EXECUTE PATH.')


if __name__ == '__main__':
    host.CubeEdgeDetector = PaperDetector
    host.spawn_random_green_cube = spawn_paper
    host.main()
