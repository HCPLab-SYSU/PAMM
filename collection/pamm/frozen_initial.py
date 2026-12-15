"""Load the verified initial scene before recording."""
import hashlib
import json
from pathlib import Path
from .collection_contract import manifest_digest, tidy_objects


def prepare(request):
    from .runtime import ROOT
    from .asset_variants import admissible_variant
    from .replay_state import recorded_environment, restore_model, restore_physics, restore_controller
    from .archive_io import load_checkpoint
    from .motion_primitives import ArmController
    from pamm.scene_setup import home_fx
    source = request['initial_artifact']
    directory = Path(source['directory'])
    directory = directory if directory.is_absolute() else ROOT/directory
    path = directory/'result.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source['result_sha256']:
        raise ValueError('Frozen initial-state evidence changed')
    record = json.loads(raw)
    if record.get('passed') is not True:
        raise ValueError('Initial-state admission did not pass')
    execution = request['execution']
    if (record['provenance']['commit'] != execution['commit'] or
            manifest_digest(record['provenance']['files_sha256']) != execution['files_sha256']):
        raise ValueError('Frozen initial-state admission belongs to another code version')
    for name, digest in source['files_sha256'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen initial-state artifact changed: '+name)
    if any(not admissible_variant(v) for v in record['assets_used']['variants'].values()):
        raise ValueError('Frozen initial state contains an excluded asset')
    original = record['request']
    if any(original[k] != request[k] for k in ('episode', 'seeds')):
        raise ValueError('Frozen initial state does not match requested objects or seeds')
    if record['initial_state_id'] != request['expected_initial_state_id']:
        raise ValueError('Frozen state identity mismatch')
    meta = dict(request=original, info=dict(assets_used=record['assets_used']))
    env = recorded_environment(meta)
    try:
        restore_model(env, record['model'], directory)
        ctrl = ArmController(env)
        checkpoint = load_checkpoint(directory)
        restore_physics(env, checkpoint)
        restore_controller(ctrl, checkpoint)
        ctrl._target_preference = request['target']
        specs = list(ctrl._semantic_specs.values())
        fixtures = {s['home']: home_fx(env, s['home']) for s in specs}
        for cfg in env.object_cfgs:
            actual = getattr(ctrl, 'scene_admission', {}).get('objects', {}).get(cfg['name'], {})
            if actual.get('fixture'):
                cfg['placement']['fixture'] = env.fixtures[actual['fixture']]
        return dict(env=env, ctrl=ctrl, tidy=tidy_objects(request['episode'],4), specs=specs,
                    fixtures=fixtures, home_of={s['name']:s['home'] for s in specs},
                    assets_used=record['assets_used'], obj_assets=record['assets_used']['per_object'],
                    obj_variants=record['assets_used']['variants']), {}
    except BaseException:
        env.close()
        raise
