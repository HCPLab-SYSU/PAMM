"""Fingerprint the complete resolved physical initial state, not seed names."""
import numpy as np
from .collection_contract import manifest_digest


def resolved_snapshot(ctx, room_identity):
    env, ctrl = ctx['env'], ctx['ctrl']
    model, data = env.sim.model, env.sim.data
    fields = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat', 'qacc_warmstart',
              'qfrc_applied', 'xfrc_applied')
    return dict(schema='mm-initial-state/2', room_identity=room_identity,
        variants=ctx['assets_used']['variants'],
        joints=[model.joint_id2name(j) for j in range(model.njnt)],
        physics={k: np.asarray(getattr(data, k)).tolist() for k in fields},
        time=float(data.time), drawer=ctx['assets_used'].get('drawer_selection', {}).get('selected'))


def identity(ctx, room_identity):
    value = resolved_snapshot(ctx, room_identity)
    return manifest_digest(value), value
