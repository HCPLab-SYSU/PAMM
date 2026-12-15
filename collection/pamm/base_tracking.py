"""Track a validated straight segment despite unequal axis friction."""
import numpy as np
from .collision_nav import ROUTE_MARGIN


def line_command(start, goal, current, gain, limit):
    """Return the world-frame velocity with along-track and lateral feedback."""
    start, goal, current = (np.asarray(p,float)[:2] for p in (start,goal,current))
    delta=goal-start
    length=float(np.linalg.norm(delta))
    if length < 1e-9:
        return gain*(goal-current)
    direction=delta/length
    progress=float(np.clip(np.dot(current-start,direction),0.,length))
    nearest=start+progress*direction
    forward=min(gain*(length-progress),limit)*direction
    return forward-(limit/ROUTE_MARGIN)*(current-nearest)
