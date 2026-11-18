"""Bounded numerical IK that preserves the previous joint branch."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def solve_pose(fk, position, rotation, seed, lower, upper, max_delta=None):
    seed=np.asarray(seed,dtype=float)
    lo=np.asarray(lower,dtype=float).copy();hi=np.asarray(upper,dtype=float).copy()
    if max_delta is not None:
        lo=np.maximum(lo,seed-max_delta);hi=np.minimum(hi,seed+max_delta)
    def residual(q):
        p,r=fk(q)
        return np.r_[np.asarray(p)-position,.20*Rotation.from_matrix(rotation@np.asarray(r).T).as_rotvec()]
    result=least_squares(residual,np.clip(seed,lo+1e-9,hi-1e-9),bounds=(lo,hi),
        max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    p,r=fk(result.x)
    position_error=np.linalg.norm(np.asarray(p)-position)
    angle_error=np.linalg.norm(Rotation.from_matrix(rotation@np.asarray(r).T).as_rotvec())
    if position_error>.0002 or angle_error>.002:
        raise ValueError(f'continuous IK residual {position_error*1000:.2f}mm/{np.degrees(angle_error):.2f}deg')
    return result.x
