"""Record fixture-level room rejections. Room eligibility requires a statically accessible top
drawer before object generation.
"""
from copy import deepcopy

SCHEMA = 'mm-room-eligibility/1'
ROOM_CODES = frozenset({'no_eligible_top_drawer'})


def room_geometry_identity(fixtures):
    """Use the same actual fixture geometry identity as collected episodes."""
    from .collection_contract import manifest_digest
    return manifest_digest({name: dict(type=type(fx).__name__,
        pos=list(map(float, fx.pos)), size=list(map(float, fx.size)))
        for name, fx in sorted(fixtures.items())})


def valid_room_rejection(detail):
    if not isinstance(detail, dict):
        return False
    identity = detail.get('room_identity')
    if (detail.get('schema') != SCHEMA or detail.get('scope') != 'room'
            or detail.get('code') not in ROOM_CODES
            or not isinstance(identity, str) or len(identity) != 64
            or any(c not in '0123456789abcdef' for c in identity)):
        return False
    evidence = detail.get('evidence')
    if not isinstance(evidence, dict) or evidence.get('excluded_drawers') != []:
        return False
    selection = evidence.get('drawer_selection', {})
    if (not isinstance(selection, dict) or selection.get('policy') != 'interior_area_width_name/1'
            or selection.get('selected') is not None or selection.get('ranked') != []
            or not isinstance(selection.get('candidates'), list)):
        return False
    return all(isinstance(row, dict) and row.get('name')
               and row.get('operable') is False
               and row.get('reason') == 'front_clearance_unavailable'
               for row in selection['candidates'])


class RoomEligibilityError(RuntimeError):
    def __init__(self, code, room_identity, evidence):
        self.detail = dict(schema=SCHEMA, scope='room', code=code,
                           room_identity=room_identity, evidence=deepcopy(evidence))
        if not valid_room_rejection(self.detail):
            raise ValueError('Incomplete or non-room-specific room rejection evidence')
        super().__init__(f'Room eligibility rejected: {code} ({room_identity})')


def room_rejection_from_load(diagnostics):
    """Only a typed, validated construction verdict may close a room."""
    if len(diagnostics) != 1:
        return None
    row = diagnostics[0]
    detail = row.get('detail')
    if row.get('type') == 'RoomEligibilityError' and valid_room_rejection(detail):
        return deepcopy(detail)
    return None


def room_rejection_from_outcome(outcome):
    preparation = outcome.get('preparation', {})
    detail = preparation.get('room_rejection')
    if (outcome.get('status') == 'completed' and outcome.get('success') is False
            and preparation.get('err') == 'room_eligibility_rejected'
            and valid_room_rejection(detail)
            and outcome.get('room_identity') == detail['room_identity']):
        return deepcopy(detail)
    return None
