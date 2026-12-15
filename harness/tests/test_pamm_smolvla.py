import random
from types import SimpleNamespace

import numpy as np
import pytest

from pamm_harness.settings import load


def test_smolvla_changes_policy_and_output_preserves_evaluation():
    pi = load('configs/experiments/pamm_harness40.yaml').run_config()
    smol = load('configs/experiments/pamm_smolvla_harness40.yaml').run_config()
    assert smol.pamm['policy_config'] == 'smolvla'
    assert smol.output_root != pi.output_root
    assert (smol.model, smol.effort) == (pi.model, pi.effort)
    for key in ('catalogs', 'catalog_selection', 'seed', 'chunk', 'metrics', 'spl', 'ne', 'export', 'spl_cache'):
        assert smol.pamm[key] == pi.pamm[key]
    assert smol.action_review == pi.action_review


def test_smolvla_camera_mapping_and_state_contract():
    torch = pytest.importorskip('torch')
    from pamm_harness.vla.pamm_smolvla import make_batch
    sample = {'observation/image': np.full((224, 224, 3), 255, dtype=np.uint8),
              'observation/wrist_image': np.zeros((224, 224, 3), dtype=np.uint8),
              'observation/state': np.arange(20, dtype=np.float32), 'prompt': np.array('Pick up the bottle.')}
    batch = make_batch(sample)
    assert batch['task'] == ['Pick up the bottle.']
    torch.testing.assert_close(batch['observation.state'], torch.arange(20, dtype=torch.float32)[None])
    assert batch['observation.images.camera1'].shape == (1, 3, 224, 224)
    assert batch['observation.images.camera1'].min().item() == 1
    assert batch['observation.images.camera2'].max().item() == 0
    sample['observation/state'][0] = np.nan
    with pytest.raises(ValueError, match='20D'):
        make_batch(sample)


def test_smolvla_reset_repeats_rng_and_clears_policy_state():
    torch = pytest.importorskip('torch')
    from pamm_harness.vla.pamm_smolvla import reset_policy
    calls = []
    policy = SimpleNamespace(reset=lambda: calls.append('reset'))
    values = []
    for _ in range(2):
        reset_policy(policy, 42)
        values.append((random.random(), np.random.rand(), torch.rand(3)))
    assert calls == ['reset', 'reset']
    assert values[0][:2] == values[1][:2]
    torch.testing.assert_close(values[0][2], values[1][2], rtol=0, atol=0)
    for seed in (-1, True, 2**32, 1.5):
        with pytest.raises(ValueError, match='uint32'):
            reset_policy(policy, seed)
    assert len(calls) == 2
