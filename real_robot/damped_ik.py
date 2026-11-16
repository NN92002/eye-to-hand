"""Warm-start, multi-seed damped IK against the locally calibrated robot model.

No ROS imports, serial access, trajectory publication, or permissive pose acceptance.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from green_edge import _geometry,TCP_OFFSET_TOOL0_M
from uarm_control import JOINTS


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_error_m: float
    rotation_error_rad: float
    iterations: int


class DampedIK:
    def __init__(self, model_path, tcp=TCP_OFFSET_TOOL0_M):
        model=_geometry.URDFModel(model_path)
        self.model=model
        self.tcp=np.array(tcp,dtype=float)
        # Cache the calibrated chain once rather than recursively parsing XML per iteration.
        # base and tool0 can be siblings below base_link; use the common root transform.
        self.chain=[]
        frame='tool0'
        while frame in model.joints:
            joint=model.joints[frame];self.chain.append(joint);frame=joint.find('parent').get('link')
        self.chain.reverse()
        self.origins=[model.origin(j) for j in self.chain]
        self.axes=[np.fromstring(j.find('axis').get('xyz'),sep=' ') if j.find('axis') is not None else np.array([0.,0.,1.]) for j in self.chain]
        self.base_inv=np.linalg.inv(model.pose('base',dict(zip(JOINTS,[0.]*6))))
        self.lower=[];self.upper=[]
        for name in JOINTS:
            limit=next(j for j in model.root.findall('joint') if j.get('name')==name).find('limit')
            self.lower.append(float(limit.get('lower')));self.upper.append(float(limit.get('upper')))
        self.lower=np.array(self.lower);self.upper=np.array(self.upper)

    def fk(self,q):
        values=dict(zip(JOINTS,q));t=self.base_inv.copy()
        for joint,origin,axis in zip(self.chain,self.origins,self.axes):
            t=t@origin
            if joint.get('type')!='fixed':
                angle=values.get(joint.get('name'),0.)
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(axis*angle).as_matrix();t=t@r
        t[:3,3]+=t[:3,:3]@self.tcp
        return t

    def solve(self,target,warm,max_iterations=80,timeout=.15,multi_seed=True,accept=None):
        target=np.asarray(target,float);warm=np.asarray(warm,float)
        if target.shape!=(4,4) or warm.shape!=(6,) or not np.isfinite(target).all() or not np.isfinite(warm).all():
            raise ValueError('Invalid IK input')
        if not np.allclose(target[:3,:3].T@target[:3,:3],np.eye(3),atol=1e-6) or np.linalg.det(target[:3,:3])<.999:
            raise ValueError('Target rotation is not rigid')
        seeds=[warm]
        if multi_seed:
            for axis in (1,2,0):
                for delta in (.35,-.35):
                    seed=warm.copy();seed[axis]+=delta;seeds.append(seed)
            for elbow in (np.pi/2,-np.pi/2):
                seed=warm.copy();seed[1]=-np.pi/2;seed[2]=elbow;seed[3]=-np.pi/2
                seeds.append(seed)
            rng=np.random.default_rng(42)
            for _ in range(8):
                seeds.append(rng.uniform(np.maximum(self.lower,-np.pi),np.minimum(self.upper,np.pi)))
        deadline=time.monotonic()+timeout;best=None;iterations=0
        for seed in seeds:
            q=np.clip(seed,self.lower,self.upper)
            for _ in range(min(max_iterations,40)):
                if time.monotonic()>deadline:break
                iterations+=1;actual=self.fk(q)
                ep=target[:3,3]-actual[:3,3]
                er=Rotation.from_matrix(target[:3,:3]@actual[:3,:3].T).as_rotvec()
                p=float(np.linalg.norm(ep));r=float(np.linalg.norm(er))
                result=IKResult(q.copy(),p<=.001 and r<=np.radians(.5),p,r,iterations)
                if best is None or p+.25*r<best.position_error_m+.25*best.rotation_error_rad:best=result
                if result.success:
                    if accept is None or accept(result.q):return result
                    result.success=False
                    break
                jac=np.empty((6,6));epsilon=1e-5
                for i in range(6):
                    shifted=q.copy();shifted[i]+=epsilon;t=self.fk(shifted)
                    jac[:3,i]=(t[:3,3]-actual[:3,3])/epsilon
                    jac[3:,i]=Rotation.from_matrix(t[:3,:3]@actual[:3,:3].T).as_rotvec()/epsilon
                weight=np.array([1.,1.,1.,.5,.5,.5]);j=jac*weight[:,None];error=np.r_[ep,er]*weight
                damping=.01
                dq=j.T@np.linalg.solve(j@j.T+damping*damping*np.eye(6),error)
                q=np.clip(q+np.clip(.5*dq,-.1,.1),self.lower,self.upper)
            # A trust-region fallback escapes stagnation of the fixed damped update.
            # Re-evaluate full FK residuals; solver status alone never grants success.
            if time.monotonic()<deadline:
                def residual(q_trial):
                    if time.monotonic()>deadline:raise TimeoutError('IK budget exhausted')
                    actual=self.fk(q_trial)
                    return np.r_[actual[:3,3]-target[:3,3],
                                 .5*Rotation.from_matrix(target[:3,:3]@actual[:3,:3].T).as_rotvec()]
                try:
                    fitted=least_squares(residual,np.clip(seed,self.lower+1e-9,self.upper-1e-9),
                                         bounds=(self.lower,self.upper),max_nfev=120,
                                         ftol=1e-9,xtol=1e-9,gtol=1e-9)
                    error=residual(fitted.x);iterations+=fitted.nfev
                    p=float(np.linalg.norm(error[:3]));r=float(np.linalg.norm(error[3:])/.5)
                    result=IKResult(fitted.x.copy(),p<=.001 and r<=np.radians(.5),p,r,iterations)
                    if best is None or p+.25*r<best.position_error_m+.25*best.rotation_error_rad:best=result
                    if result.success:
                        if accept is None or accept(result.q):return result
                        result.success=False
                except TimeoutError:pass
            if time.monotonic()>deadline:break
        if best is None:
            actual=self.fk(warm);best=IKResult(warm.copy(),False,float(np.linalg.norm(actual[:3,3]-target[:3,3])),float(np.linalg.norm(Rotation.from_matrix(target[:3,:3]@actual[:3,:3].T).as_rotvec())),iterations)
        if accept is not None and best.success:
            best.success=False
        return best
