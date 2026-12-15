from copy import deepcopy
import pytest
from pamm.smoke_batch import freeze_requests, reviewed_result


def requests():
    return [dict(episode=dict(objects=[dict(name=f'o{i}', group='utensil', home='drawer') for i in range(4)]),
        n_tidy=4, phase='formal_smoke', room_identity=f'room{room}',
        seeds=dict(env_seed=room, object_seed=room+1), target=target,
        expected_initial_state_id=f'state{room}', require_stage_repick=target in 'FC',
        opportunity=dict(passed=True, artifact_sha256='synthetic-proof',
                         risk_modes=['intrinsic' if room==0 else 'clash'], partial_cluster=room==0),
        max_steps=14000, max_wall_seconds=3600) for room in (0,1) for target in 'FCGS']


def test_exact_shared_quartets_and_all_four_stage_requirements():
    provenance = dict(commit='synthetic', files_sha256={}, environment={})
    rows = requests()
    assert len(freeze_requests(rows, provenance)) == 8
    for field, value in [('seeds', dict(env_seed=0,object_seed=22)),
                         ('require_stage_repick', False), ('expected_initial_state_id', 'other')]:
        invalid = deepcopy(rows)
        invalid[0][field] = value
        with pytest.raises(ValueError):
            freeze_requests(invalid, provenance)


def test_same_seed_but_different_actual_initial_state_cannot_pass():
    result = dict(status='completed',success=True,initial_state_id='different')
    assert reviewed_result(requests()[0], result)['reason'] == 'shared_initial_state_mismatch'
