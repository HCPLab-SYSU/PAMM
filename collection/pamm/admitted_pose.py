"""Match measured grasp poses to the current scene."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def controller_revision():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ('motion_primitives.py', 'carry_clearance.py', 'collision_nav.py',
                 'grasp_attachment.py', 'grasp_constraint.py', 'sim_state.py',
                 'furniture_guard.py', 'pick_approach.py', 'navigation_evidence.py',
                 'navigation_prepare.py', 'base_tracking.py', 'release_verify.py',
                 'counter_placement.py'):
        digest.update((root/name).read_bytes())
    return digest.hexdigest()


def model_identity(ctrl):
    env = ctrl.env
    model = env.sim.model
    key = id(model)
    cached = getattr(env, '_mm_admission_model_identity', None)
    if cached is None or cached[0] != key:
        from .replay_state import model_source_xml
        digest = hashlib.sha256(model_source_xml(env).encode())
        for field in ('jnt_type', 'jnt_qposadr', 'jnt_range', 'body_mass', 'geom_size', 'geom_contype', 'geom_conaffinity'):
            digest.update(np.asarray(getattr(model, field)).tobytes())
        cached = (key, digest.hexdigest())
        env._mm_admission_model_identity = cached
    return cached[1]


def signature(ctrl, body):
    model, data = ctrl.env.sim.model, ctrl.env.sim.data
    bid = model.body_name2id(body)
    settings = {k:v for k,v in os.environ.items() if k.startswith(('PAMM_', 'DEMO_'))
                and k not in ('PAMM_ROOT', 'PAMM_RUN_SIM_TESTS')}
    return dict(schema='mm-admitted-pose/1', model=model_identity(ctrl),
                controller=controller_revision(), settings=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest(),
                position=np.asarray(data.body_xpos[bid]).tolist(), quaternion=np.asarray(data.body_xquat[bid]).tolist())


def compatible(recorded, current, position_tolerance=.04, angle_tolerance=np.deg2rad(5)):
    if not recorded or any(recorded.get(k) != current.get(k) for k in ('schema','model','controller','settings')):
        return False
    try:
        p, q = np.asarray(recorded['position']), np.asarray(recorded['quaternion'])
        other_p, other_q = np.asarray(current['position']), np.asarray(current['quaternion'])
        if p.shape != (3,) or other_p.shape != (3,) or q.shape != (4,) or other_q.shape != (4,):
            return False
        if not np.isfinite(np.r_[p,q,other_p,other_q]).all() or min(np.linalg.norm(q),np.linalg.norm(other_q)) < 1e-8:
            return False
        angle = 2*np.arccos(np.clip(abs(np.dot(q,other_q)/(np.linalg.norm(q)*np.linalg.norm(other_q))),0,1))
        return bool(np.linalg.norm(p-other_p) <= position_tolerance and angle <= angle_tolerance)
    except (ValueError, KeyError, TypeError):
        return False


def valid_entry(ctrl, body, entry):
    return bool(entry and entry.get('pose_signature') and
                compatible(entry['pose_signature'], signature(ctrl, body)))
