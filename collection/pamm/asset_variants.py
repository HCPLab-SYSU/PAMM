"""Portable, exact variant identities and measured variant exclusion rules."""
from pathlib import Path
import json
import os
from functools import lru_cache

from pamm.runtime import ROOT


def asset_root():
    import robocasa
    return (Path(robocasa.__file__).parent / "models/assets/objects").resolve()


def variant_key(filename):
    return str(Path(filename).resolve().relative_to(asset_root()))


def blocked_variants():
    if os.environ.get("PAMM_ASSET_POLICY") in ("screen", "unfiltered"):
        return set()
    grasp = set(json.loads((ROOT / "configs/pick_blacklist.json").read_text()).get("variant_blacklist", []))
    task = json.loads((ROOT / "configs/task_asset_exclusions.json").read_text())
    return grasp | set(task['variants'])


@lru_cache(maxsize=1)
def _measured_policy():
    policy = json.loads((ROOT / "configs/pick_whitelist.json").read_text())
    if policy.get("grasp_mode") != "assisted" or not policy.get("variant_whitelist"):
        raise ValueError("Missing or invalid assisted variant whitelist")
    return frozenset(policy["variant_whitelist"])


def allowed_variants():
    """Return the allowed variants or None for an unfiltered census."""
    if os.environ.get("PAMM_ASSET_POLICY") in ("screen", "unfiltered"):
        return None
    return _measured_policy()


def admissible_variant(key):
    if key.startswith("lightwheel/tray/"):
        return True
    allowed = allowed_variants()
    return key not in blocked_variants() and (allowed is None or key in allowed)


def sample_allowed(sample, groups, *args, **kwargs):
    """Keep native sampling order; only rejected variants consume another draw."""
    for _ in range(128):
        mjcf, info = sample(groups, *args, **kwargs)
        if admissible_variant(variant_key(info["mjcf_path"])):
            return mjcf, info
        if isinstance(groups, str) and groups.endswith(".xml"):
            raise ValueError(f"Explicit variant is excluded by measured grasp policy: {groups}")
    raise ValueError(f"Could not sample an admissible variant for {groups!r}")


def select_variant(category, requested=None):
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES
    model_category = OBJ_CATEGORIES.get(category, {}).get("lightwheel")
    if model_category is None:
        raise ValueError(f"No installed Lightwheel category: {category}")
    paths = {variant_key(p): p for p in model_category.mjcf_paths}
    if requested is not None:
        if requested not in paths:
            raise ValueError(f"Variant {requested!r} does not belong to {category}")
        if not admissible_variant(requested):
            raise ValueError(f"Variant is excluded by measured grasp policy: {requested}")
        return paths[requested]
    allowed = sorted(p for p in paths if admissible_variant(p))
    if not allowed:
        raise ValueError(f"No admissible variants remain in category: {category}")
    # Filtering happens in PreferenceTidy.sample_object, after the native draw.
    # Choosing here changes the RNG sequence of every later object and layout.
    return category


def actual_variants(env):
    return {cfg["name"]: variant_key(cfg["info"]["mjcf_path"])
            for cfg in env.object_cfgs if cfg.get("info", {}).get("mjcf_path")}
