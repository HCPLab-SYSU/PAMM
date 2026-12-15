import numpy as np
from pamm.relation_candidates import near_peer
from pamm.scene_placement import footprint_clear


def test_narrow_band_missed_by_original_grid_is_sampled_without_reducing_gap():
    # Recorded 4200 separation sums: X=.221938, Y=.198780 at 12 cm gap;
    # height difference .078105 makes the horizontal maximum .232217 m.
    relative = np.array([[-.051, -.039], [.051, .039]])
    other = np.array([[-.050938, -.039780], [.050938, .039780]])
    peer = np.array([0., 0., 1.02322008])
    height = peer[2]-.078105
    grid = [np.array([x*.085715, y*.095238]) for x in range(-3,4) for y in range(-3,4)]
    legal = lambda xy: (footprint_clear(relative+xy, [other], [], gap=.12)
                       and np.linalg.norm(np.r_[xy, height]-peer) <= .245)
    assert not any(legal(p) for p in grid)
    points = near_peer(relative, other, peer, height, .245, .12, [0.,0.])
    assert points and all(legal(p) for p in points)
    assert len(points) <= 84


def test_reference_height_can_make_close_placement_impossible():
    box = np.array([[-.05,-.05],[.05,.05]])
    assert not near_peer(box, box, [0,0,1.], .7, .25, .04, [0,0])
    assert not near_peer(box*4, box*4, [0,0,1.], 1., .25, .12, [0,0])


def test_asymmetric_footprints_translations_and_obstacles_keep_their_meaning():
    relative = np.array([[-.10,-.02],[.02,.06]])
    other = np.array([[-.03,-.06],[.07,.03]])
    peer = np.array([2.,-3.,1.])
    candidates = near_peer(relative, other+peer[:2], peer, 1.08, .25, .04, peer)
    assert candidates
    for xy in candidates:
        assert footprint_clear(relative+xy, [other+peer[:2]], [], gap=.04)
        assert np.linalg.norm(np.r_[xy,1.08]-peer) <= .25
        assert not footprint_clear(relative+xy, [], [relative+xy])
    duplicate = near_peer(relative, other+peer[:2], peer, 1.08, .25, .04, peer)
    np.testing.assert_array_equal(candidates, duplicate)
