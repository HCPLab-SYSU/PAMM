"""Record per-frame flags for contacts, furniture displacement and drops during assisted
collection. Invalid physics terminates the episode.
"""
from __future__ import annotations
import numpy as np

RESPONSE = 'annotate_v2'

PENETRATION_FLAG = .005     # m: frame flagged
PENETRATION_EVENT = .02     # m: logged once per excursion (visible to the eye)
SLIDE_STEP, HINGE_STEP = .001, .005      # per control step: furniture is being pushed now
SLIDE_EVENT, HINGE_EVENT = .03, .15      # cumulative: logged once per joint excursion
HOME_SLIDE_EVENT = .05      # m: the task drawer itself was pushed (can block placement)

FLAGS = ('penetration', 'furniture', 'falling')


def _kind(name, model):
    joint = model.joint_name2id(name)
    return int(model.jnt_type[joint])


def frame(env, contacts, emitted):
    """Return (flags, events) for the control step that was just executed."""
    flags, events = [], []
    memory = env._quality_memory
    depth = float(contacts.get('max_penetration_m', 0.))
    if depth > PENETRATION_FLAG:
        flags.append('penetration')
    deep = depth > PENETRATION_EVENT
    if deep and not memory.get('deep'):
        worst = max(contacts.get('contacts', {}).items(), key=lambda item: item[1], default=(None, depth))
        events.append(dict(kind='deep_penetration', step=env.steps, severe=False, depth_m=depth, pair=worst[0]))
    memory['deep'] = deep
    row = (getattr(env.ctrl, '_furniture_watch', {}) or {}).get('step') or {}
    displacement = row.get('displacement') or {}
    last = memory.setdefault('furniture', {})
    logged = memory.setdefault('furniture_logged', {})
    home_prefixes = tuple(fixture.name + '_' for fixture in env.fixtures.values() if hasattr(fixture, 'name'))
    model = env.env.sim.model
    kinds = memory.setdefault('joint_kinds', {})
    moving = False
    for name, delta in displacement.items():
        if name not in kinds:
            kinds[name] = _kind(name, model)
        slide = kinds[name] == 2
        change = abs(delta - last.get(name, 0.))
        if change > (SLIDE_STEP if slide else HINGE_STEP):
            moving = True
        last[name] = delta
        task = name.startswith(home_prefixes)
        limit = (HOME_SLIDE_EVENT if task else SLIDE_EVENT) if slide else HINGE_EVENT
        beyond = abs(delta) > limit
        if beyond and not logged.get(name):
            events.append(dict(kind='home_fixture_moved' if task else 'furniture_moved', step=env.steps,
                severe=False, joint=name, displacement=float(delta)))
        logged[name] = beyond
    if moving:
        flags.append('furniture')
    observer = env.observer
    if any(name not in observer.released for name in observer.lost):
        flags.append('falling')
    for event in emitted:
        if event['kind'] == 'drop':
            events.append(dict(kind='drop', step=env.steps, obj=event['obj'], severe=False))
    data = env.env.sim.data
    if contacts.get('numerical_warnings') or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        events.append(dict(kind='invalid_physics', step=env.steps, severe=True))
    return flags, events


def idle_mask(states, actions, gripper_index=6):
    """Frames where nothing was commanded and nothing moved (base, hand, fingers)."""
    states, actions = np.asarray(states), np.asarray(actions)
    if not len(states):
        return np.zeros(0, bool)
    step = lambda values: np.r_[0., np.linalg.norm(np.diff(values, axis=0), axis=1)]
    still = (step(states[:, 13:16]) < 1e-3) & (step(states[:, 8:10]) < 1e-3) & \
        (np.r_[0., np.abs(np.diff(states[:, 7]))] < 1e-4)
    commanded = (np.abs(actions[:, :6]).sum(1) > 1e-6) | (np.abs(actions[:, 7:10]).sum(1) > 1e-6) | \
        np.r_[False, np.diff(actions[:, gripper_index]) != 0]
    return still & ~commanded


def export_arrays(transitions, states, actions):
    flags = [set((t.get('quality') or {}).get('flags') or ()) for t in transitions]
    arrays = {'flag_' + name: np.array([name in row for row in flags], bool) for name in FLAGS}
    arrays['flag_idle'] = idle_mask(states, actions)
    arrays['problem'] = arrays['flag_penetration'] | arrays['flag_furniture'] | arrays['flag_falling']
    arrays['control_source'] = np.array([t.get('control_source', 'human') for t in transitions])
    return arrays


def summary(arrays):
    return {name: int(np.count_nonzero(arrays[name])) for name in
            ('problem', 'flag_penetration', 'flag_furniture', 'flag_falling', 'flag_idle')}
