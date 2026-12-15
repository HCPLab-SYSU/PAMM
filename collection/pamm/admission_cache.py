"""Cache motion previews by exact simulator state on the local host. Each augmented layout
undergoes its own physical admission check.
"""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np

from .collection_contract import manifest_digest


@lru_cache(maxsize=1)
def implementation():
    from .runtime import provenance
    import mujoco
    import robocasa
    import robosuite
    evidence = provenance()
    deps = {}
    for module in (robocasa, robosuite):
        root = Path(module.__file__).parent
        deps[module.__name__] = manifest_digest({str(p.relative_to(root)):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.py'))})
    return dict(code=manifest_digest(evidence['files_sha256']), commit=evidence['commit'],
                dependencies=deps, mujoco=mujoco.__version__, numpy=np.__version__,
                python=evidence['python_version'])


def exact_state(ctrl):
    """Include native model, integration state, controller goals and RNG state."""
    import mujoco
    from .replay_state import snapshot, file_sha256, plain
    env = ctrl.env
    checkpoint = snapshot(ctrl)
    with tempfile.TemporaryDirectory(prefix='mm-admission-model-') as tmp:
        path = Path(tmp)/'model.mjb'
        mujoco.mj_saveModel(env.sim.model._model, str(path))
        model = file_sha256(path)
    controller = json.loads(checkpoint['controller'])
    # Cached evidence is observational metadata, not controller state.
    def strip_evidence(value):
        if isinstance(value, dict):
            return {k:strip_evidence(v) for k,v in value.items() if k != 'admission_cache'}
        if isinstance(value, list):
            return [strip_evidence(v) for v in value]
        return value
    controller = strip_evidence(controller)
    rng = getattr(env, 'rng', None)
    return dict(model=model,
        physics=hashlib.sha256(checkpoint['state'].tobytes()).hexdigest(),
        state_spec=checkpoint['state_spec'], controller=hashlib.sha256(json.dumps(
            controller,sort_keys=True,separators=(',',':'),allow_nan=True).encode()).hexdigest(),
        rng=manifest_digest(plain(dict(numpy=np.random.get_state(), python=random.getstate(),
            environment=rng.bit_generator.state if hasattr(rng,'bit_generator') else None))),
        settings={k:v for k,v in sorted(os.environ.items())
                  if k.startswith(('PAMM_','DEMO_')) and k not in ('PAMM_ROOT','PAMM_RUN_SIM_TESTS')})


def memoized(root, identity, compute, unchanged=lambda: True):
    """Publish complete evidence atomically; concurrent misses may both compute."""
    from .collection_schedule import atomic_manifest
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    key = manifest_digest(identity)
    path = root/(key+'.json')
    try:
        entry = json.loads(path.read_text())
        payload = {k:v for k,v in entry.items() if k != 'sha256'}
        if (entry.get('schema') == 'mm-base-admission-cache/1' and
                entry.get('identity') == identity and
                entry.get('sha256') == manifest_digest(payload)):
            result = deepcopy(entry['result'])
            result['admission_cache'] = dict(hit=True, key=key, evidence_sha256=entry['sha256'],
                source_steps=result.get('steps',0), physical_steps=0, independent_trial=False,
                source_created=entry['created'])
            result['steps'] = 0
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    start = time.monotonic()
    result = compute()
    if not unchanged():
        result['admission_cache'] = dict(hit=False, stored=False, reason='state_changed')
        return result
    entry = dict(schema='mm-base-admission-cache/1', identity=identity,
                 result=deepcopy(result), created=time.time(), seconds=time.monotonic()-start)
    entry['sha256'] = manifest_digest(entry)
    atomic_manifest(path, entry)
    result['admission_cache'] = dict(hit=False, stored=True, key=key,
        evidence_sha256=entry['sha256'], physical_steps=result.get('steps',0), independent_trial=False)
    return result


def verify_base_approach(ctrl, body, stand, compute):
    root = os.environ.get('COLLECT_BASE_ADMISSION_CACHE')
    if not root:
        return compute()
    from .batch_workers import local_queue
    local_queue(Path(root)/'cache')
    before = exact_state(ctrl)
    identity = dict(implementation=implementation(), state=before, body=body,
                    stand=np.asarray(stand,dtype=float).tolist(), max_steps=2800)
    return memoized(root, identity, compute, lambda: exact_state(ctrl) == before)
