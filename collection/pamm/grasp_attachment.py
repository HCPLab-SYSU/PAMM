"""Rigid transforms for assisted grasping."""
import numpy as np


def capture(eef_position, eef_rotation, object_position, object_rotation):
    """Preserve the contact pose; centering the object can embed a finger in it."""
    rotation = np.asarray(eef_rotation, float)
    return (rotation.T @ (np.asarray(object_position) - np.asarray(eef_position)),
            rotation.T @ np.asarray(object_rotation))


def follow(eef_position, eef_rotation, relative_position, relative_rotation):
    rotation = np.asarray(eef_rotation, float)
    return (np.asarray(eef_position) + rotation @ relative_position,
            rotation @ relative_rotation)
