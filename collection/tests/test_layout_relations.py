import pytest
from pamm.layout_relations import validate_relations, satisfied


def test_actual_three_dimensional_positions_determine_risk_range():
    relations = [dict(objects=['a','b'],max_distance=.35)]
    validate_relations(relations, ['a','b','c'])
    assert satisfied(relations, {'a':[0,0,1]})
    assert satisfied(relations, {'a':[0,0,1],'b':[.25,0,1.1]})
    assert not satisfied(relations, {'a':[0,0,1],'b':[.25,0,1.3]})
    with pytest.raises(ValueError):
        validate_relations([dict(objects=['a','missing'])], ['a','b'])
