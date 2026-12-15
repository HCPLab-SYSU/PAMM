"""Shared v1.1 admission invariants, independent of simulator imports."""
from dataclasses import dataclass
import hashlib
import json


def tidy_objects(episode, n_tidy=4):
    if type(n_tidy) is not int or n_tidy not in (4, 5, 6):
        raise ValueError("n_tidy must be exactly 4, 5 or 6")
    objects = [o for o in episode["objects"] if not o.get("is_distractor")]
    if len(objects) != n_tidy:
        raise ValueError(f"Expected exactly {n_tidy} tidy objects, got {len(objects)}; no truncation allowed")
    names = [o["name"] for o in objects]
    if len(set(names)) != n_tidy:
        raise ValueError("Tidy object names must be unique")
    for obj in objects:
        if obj["home"] not in ("drawer", "sink", "tray"):
            raise ValueError(f"Unsupported home: {obj['home']}")
        if obj["group"] in ("food", "drink") and obj["home"] != "tray":
            raise ValueError("Food and drinks must go to tray")
    return objects


def assert_spawned(tidy, env):
    expected = {o["name"] for o in tidy}
    missing = expected - set(env.objects)
    if missing:
        raise ValueError(f"Missing spawned tidy objects: {sorted(missing)}")
    actual = {cfg["name"] for cfg in env.object_cfgs if cfg["name"] in expected}
    if actual != expected:
        raise ValueError("Spawned object configuration disagrees with tidy specification")


def preparation_status(error):
    """Only measured admission rejections consume physical layout trials.

    Unknown construction/configuration errors require execution review. A
    missing tray-clearance surface is an explicit geometric room rejection.
    """
    if error.get('err') in ('scene_layout_rejected', 'items_too_close', 'unreachable',
                           'aug_perturb_fail', 'aug_base_fail', 'aug_spacing_fail',
                           'aug_unreachable', 'aug_pick_exit_unverified',
                           'drawer_group_capacity_unavailable', 'tray_group_capacity_unavailable',
                           'no_operable_top_drawer'):
        # Geometric rejection completes the screening job.
        return 'completed'
    if error.get('err') == 'load_fail':
        diagnostics = error.get('load_diagnostics', [])
        def bounded(row):
            message = row.get('message','')
            return ((row.get('type') == 'ValueError' and (
                message.startswith('tray_home_no_surface_with_overhead_clearance:') or
                message == 'No eligible top drawer')) or
                (row.get('type') == 'SceneInitializationExhausted' and
                 (row.get('detail') or {}).get('reason') == 'bounded_scene_initialization_exhausted' and
                 (row.get('detail') or {}).get('attempts') == 49))
        if diagnostics and all(bounded(row) for row in diagnostics):
            return 'completed'
        return 'failed'
    return 'failed'


@dataclass(frozen=True)
class SceneSeeds:
    env_seed: int
    object_seed: int
    object_aug_seed: int | None = None
    robot_aug_seed: int | None = None

    def __post_init__(self):
        for value in self.__dict__.values():
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Seeds must be nonnegative integers")

    def rng(self, stream):
        import numpy as np
        if stream not in self.__dict__:
            raise ValueError(f"Unknown RNG stream: {stream}")
        seed = getattr(self, stream)
        if seed is None:
            raise ValueError(f"Disabled RNG stream: {stream}")
        return np.random.default_rng(seed)


def object_seed_for(n_tidy, index):
    """Disjoint finite strata, independent of environment reuse and preference."""
    if type(n_tidy) is not int or n_tidy not in (4, 5, 6):
        raise ValueError("Invalid difficulty")
    if type(index) is not int or not 0 <= index < 100_000_000:
        raise ValueError("Object seed index outside reserved range")
    return (n_tidy - 4) * 100_000_000 + index


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def validate_object_seed(n_tidy, seed):
    lower = object_seed_for(n_tidy, 0)
    upper = object_seed_for(n_tidy, 99_999_999)
    if type(seed) is not int or not lower <= seed <= upper:
        raise ValueError(f"Object seed for {n_tidy} objects must be in [{lower}, {upper}]")
