"""Franka policy interface for two RGB views, state, task text and native actions."""
import json
import os
from pathlib import Path

import numpy as np


def native_action(action, metadata):
    """Policy output -> what env.step accepts, and how many components were clipped. Gripper and mode are +-1 in the
    data; a regressed value lands in between, so they are thresholded at 0."""
    action = np.asarray(action, np.float32)
    if action.shape != (metadata['dimension'],) or not np.isfinite(action).all():
        raise ValueError(f'Expected a finite {metadata["dimension"]}D action, got shape {action.shape}')
    result = action.copy()
    lo, hi = metadata['splits']['right_gripper']
    result[lo:hi] = np.where(result[lo:hi] >= 0, 1., -1.)
    mode = metadata['mode_index']
    result[mode] = 1. if result[mode] >= 0 else -1.
    clipped = np.clip(result, metadata['low'], metadata['high']).astype(np.float32)
    return clipped, int(np.count_nonzero(result != clipped))


def policy_input(observation, prompt):
    """Keys of openpi's pamm_policy.PAMMInputs. observation['target'] stays out: a model per preference."""
    return {'observation/image': observation['image'], 'observation/wrist_image': observation['wrist_image'],
            'observation/state': observation['state'], 'prompt': np.array(prompt)}


def scene_prompt(env):
    """The task text of the scene, as exported into the dataset's tasks.jsonl."""
    return env.env.get_ep_meta().get('lang', 'Tidy the kitchen')


def load_requests(catalogs, split=None, target=None, ids=None):
    """Scene requests of admission catalogs (room_screen_v2_*/catalog.json); split = the rooms' train/test split."""
    from .preference_labels import canonical_record, preference
    if target is not None:
        preference(target)
    rows = []
    for path in catalogs:
        rows += json.loads(Path(path).read_text())['requests']
    canonical_record(rows)
    return [row for row in rows if (split is None or row['split'] == split)
            and (target is None or row['config']['target'] == target) and (ids is None or row['id'] in ids)]


def open_env(config, contact_response='annotate_v2', max_steps=None):
    """A new environment on a scene configuration -> env, observation, info.

    contact_response: annotate_v2 = as during collection (only invalid physics ends the episode, other severe events
    are recorded in info['quality']); strict = the first severe event ends the episode."""
    os.environ['PAMM_GRASP_ATTACHMENT'] = 'position'
    os.environ['PAMM_GRASP_ASSIST'] = '0'
    from pamm.interactive_env import PreferenceTidyEnv
    options = dict(preference_scoring='online', human_contact_response=contact_response)
    config = {**config, **options, 'grasp_assist': False, 'guidance': False, 'defer_images': False, 'options': options}
    if max_steps:
        config['max_steps'] = max_steps
    env = PreferenceTidyEnv(config)
    observation, info = env.reset(seed=config.get('seed'), options=options)
    if (config.get('expected_room_identity') and config['expected_room_identity'] != env.room_identity
            or config.get('expected_initial_state_id') and config['expected_initial_state_id'] != env.initial_state_id):
        env.close()
        raise ValueError('Screened physical initial state could not be reproduced')
    env.set_contact_response(contact_response)
    return env, observation, info


def severe_events(info):
    return [event for event in info['quality'].get('events', []) if event.get('severe')]
