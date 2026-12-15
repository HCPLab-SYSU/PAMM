"""Validate two shared-state quartets for scripted collection."""
from .collection_contract import SceneSeeds, manifest_digest, tidy_objects, validate_object_seed
from .collection_schedule import qualified
from .runtime import freeze_execution
from .preference_labels import canonical_record


def requests_for_worker(requests, machine):
    """Allocate each smoke case to one host."""
    bound = [bool(request.get('worker_machine')) for request in requests]
    if any(bound) and not all(bound):
        raise ValueError('Every smoke case must have an owner when host allocation is used')
    if not any(bound):
        return requests
    assigned = [request for request in requests if request['worker_machine']==machine]
    if not assigned:
        raise ValueError('This host owns no frozen smoke requests')
    return assigned


def freeze_requests(requests, provenance):
    requests = canonical_record(requests)
    if len(requests) != 8:
        raise ValueError('Formal smoke requires eight requests')
    frozen = []
    for request in requests:
        if request.get('n_tidy') != 4 or request.get('phase') != 'formal_smoke':
            raise ValueError('This batch permits only four-object formal smoke')
        tidy_objects(request['episode'], 4)
        seeds = SceneSeeds(**request['seeds'])
        validate_object_seed(4, seeds.object_seed)
        if request.get('target') not in ('F', 'C', "G", 'S'):
            raise ValueError('One preference is required')
        if (type(request.get('max_steps')) is not int or not 0 < request['max_steps'] <= 14000
                or not isinstance(request.get('max_wall_seconds'), (int, float))
                or not 0 < request['max_wall_seconds'] <= 3600):
            raise ValueError('Explicit bounded step and wall budgets are required')
        frozen.append(freeze_execution(request, provenance))
    if {r['target'] for r in frozen} != set('FCGS'):
        raise ValueError('Smoke must cover all four preferences')
    rooms = [r.get('room_identity') for r in frozen]
    if not all(rooms) or len(set(rooms)) < 2:
        raise ValueError('Smoke requires verified identities for at least two actual rooms')
    for target in ('F', 'C'):
        if not any(r['target'] == target and r.get('require_stage_repick') is True for r in frozen):
            raise ValueError('F and C must each include a stage/regrasp requirement')
    identities = [manifest_digest({k: r[k] for k in ('episode', 'n_tidy', 'seeds', 'target')}) for r in frozen]
    if len(set(identities)) != len(requests):
        raise ValueError('Repeated attempts do not count as distinct frozen smoke cases')
    validate_quartets(frozen)
    return frozen


def validate_quartets(requests):
    requests = canonical_record(requests)
    rooms = {r['room_identity'] for r in requests}
    if len(rooms) != 2:
        raise ValueError('Eight-case batch requires exactly two actual rooms')
    risks = set()
    partial = False
    for room in rooms:
        quartet = [r for r in requests if r['room_identity'] == room]
        if len(quartet) != 4 or {r['target'] for r in quartet} != set('FCGS'):
            raise ValueError('Each room must contain exactly F/C/G/S')
        common = [{k: r.get(k) for k in ('episode', 'seeds', 'expected_initial_state_id', 'opportunity',
                                       'initial_artifact')}
                  for r in quartet]
        if len({manifest_digest(c) for c in common}) != 1 or not common[0]['expected_initial_state_id']:
            raise ValueError('Each quartet must share a verified complete initial state')
        opportunity = common[0]['opportunity'] or {}
        if opportunity.get('passed') is not True or not opportunity.get('artifact_sha256'):
            raise ValueError('Resolved initial-state opportunity evidence is required')
        risks.update(opportunity.get('risk_modes', []))
        partial |= opportunity.get('partial_cluster') is True
        if any(r['target'] in 'FC' and r.get('require_stage_repick') is not True for r in quartet):
            raise ValueError('Every F and C case requires a real stage/regrasp cycle')
    if not {'intrinsic', 'clash'} <= risks or not partial:
        raise ValueError('Batch lacks both risk mechanisms or partial initial clustering')


def reviewed_result(request, result):
    if result is None:
        return dict(passed=False, reason='collection_missing')
    if result.get('status') != 'completed' or result.get('success') is not True:
        return dict(passed=False, reason='physical_failure')
    if (request.get('expected_initial_state_id') and
            result.get('initial_state_id') != request['expected_initial_state_id']):
        return dict(passed=False, reason='shared_initial_state_mismatch')
    inside = result.get('info', {}).get('per_obj_inside', [])
    if len(inside) != 4 or any(value is not True for value in inside):
        return dict(passed=False, reason='not_four_of_four')
    if request.get('require_stage_repick'):
        actions = result.get('info', {}).get('actions', [])
        staged = {a['obj'] for a in actions if a.get('kind') == 'stage'
                  and not a.get('skipped') and not a.get('fail_mode') and a.get('pick_ok') is True}
        returned = {a['obj'] for a in actions if a.get('kind') == 'place_from_stage'
                    and not a.get('skipped') and a.get('inside') is True}
        if not staged.intersection(returned):
            return dict(passed=False, reason='stage_repick_missing')
    if not (result.get('posterior_reviewed') is True and result.get('calibration_sha256')
            and result.get('quality_reviewer')):
        return dict(passed=False, reason='explicit_review_missing')
    if not qualified(result, request['target']):
        return dict(passed=False, reason='behavior_or_posterior_not_qualified')
    return dict(passed=True, reason='reviewed_pass')
