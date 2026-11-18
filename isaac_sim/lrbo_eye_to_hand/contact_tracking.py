"""Instantaneous contact geometry from every measured arm and finger joint."""
import numpy as np
from edge_tip_path import transform_points


def measured_pad_contact(model,joint_names,joint_positions,world_base,pad):
    positions=np.asarray(joint_positions,dtype=float)
    if positions.shape!=(len(joint_names),) or not np.isfinite(positions).all():
        raise ValueError('Invalid measured joint state')
    if not hasattr(model,'_contact_pad_vertices'):
        model._contact_pad_vertices=dict(model.collision_vertices())
    vertices=model._contact_pad_vertices[pad]
    # Independent Robotiq links need their actual angles, not ideal mimic ratios.
    pose=world_base@model.pose(pad,dict(zip(joint_names,positions)))
    points=transform_points(pose,vertices)
    height=float(points[:,2].min())
    return points[points[:,2]<=height+1e-7].mean(axis=0)


def measured_gripper_clearance(model,joint_names,joint_positions,world_base,table_z):
    """Lowest measured collision vertex over all Robotiq links."""
    positions=np.asarray(joint_positions,dtype=float)
    if positions.shape!=(len(joint_names),) or not np.isfinite(positions).all():
        raise ValueError('Invalid measured joint state')
    values=dict(zip(joint_names,positions))
    if not hasattr(model,'_contact_pad_vertices'):
        model._contact_pad_vertices=dict(model.collision_vertices())
    return min(float(transform_points(world_base@model.pose(name,values),vertices)[:,2].min()-table_z)
               for name,vertices in model._contact_pad_vertices.items() if name.startswith('robotiq_'))
