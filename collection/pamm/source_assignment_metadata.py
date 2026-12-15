"""Read-only source-assignment evidence at the final preparation boundary."""
from copy import deepcopy
import numpy as np


def record_resolved_assignments(env, ctrl, tidy, assets_used, surface_at):
    """Record proposed and observed support surfaces after scene preparation."""
    bootstrap = assets_used.get('source_surface_assignment')
    if bootstrap is not None:
        bootstrap = deepcopy(bootstrap)
        bootstrap.setdefault('role', 'bootstrap_before_physical_admission')
        assets_used['source_surface_assignment'] = bootstrap
    configs = {cfg['name']: cfg for cfg in env.object_cfgs}
    objects = []
    for obj in tidy:
        name = obj['name']
        bid = env.obj_body_id[name]
        position = np.asarray(env.sim.data.body_xpos[bid], float).copy()
        quaternion = np.asarray(env.sim.data.body_xquat[bid], float).copy()
        configured = configs[name]['placement']['fixture']
        configured_name = configured if isinstance(configured, str) else configured.name
        actual_name = surface_at(position[:2])
        objects.append(dict(object=name, fixture=actual_name,
            configured_fixture=configured_name,
            configured_matches_resolved=actual_name == configured_name,
            position=position.tolist(), quaternion=quaternion.tolist()))
    admission = getattr(ctrl, 'scene_admission', {}) or {}
    assets_used['resolved_assignments'] = dict(
        schema='mm-resolved-source-assignments/1',
        role='final_initial_state_after_admission_and_augmentation',
        fixture_evidence='existing_horizontal_support_lookup_at_object_xy',
        quaternion_order='wxyz', objects=objects,
        rebindings={key: deepcopy(admission.get(key, [])) for key in
                    ('zone_rebindings', 'source_rebindings', 'source_rebinding_attempts')})
    return assets_used['resolved_assignments']
