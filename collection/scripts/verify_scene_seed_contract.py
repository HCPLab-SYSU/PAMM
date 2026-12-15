"""Check fixture-manifest stability across object seeds and counts, and object-pose repeatability
for the same four seeds.
"""
import argparse
import json
from pathlib import Path
from pamm.scene_setup import inst
from pamm.collection_contract import SceneSeeds
from pamm.asset_variants import actual_variants


def fixture_manifest(env):
    return {name: dict(type=type(fx).__name__, pos=list(map(float, fx.pos)),
                      size=list(map(float, fx.size))) for name, fx in sorted(env.fixtures.items())}


def run(env_seed, object_seed, n):
    objects = [dict(name=f"o{i}", group="utensil", home="drawer", zone=i % 3,
                    home_zone=1, asset="whisk") for i in range(n)]
    spec = dict(objects=objects, scene_seeds=SceneSeeds(env_seed, object_seed).__dict__)
    env = inst(spec, env_seed)
    if env is None:
        return dict(error="construction_failed", n=n, env_seed=env_seed, object_seed=object_seed)
    try:
        return dict(n=n, env_seed=env_seed, object_seed=object_seed,
                    layout_id=int(env.layout_id), fixtures=fixture_manifest(env), variants=actual_variants(env),
                    poses={o["name"]: env.sim.data.body_xpos[env.obj_body_id[o["name"]]].tolist() for o in objects})
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-seed", type=int, default=365814)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = [run(args.env_seed, seed, n) for n, seed in ((4, 17), (5, 100000017), (6, 200000017), (4, 17))]
    built = all("error" not in row for row in rows)
    result = dict(rows=rows, all_built=built,
        room_invariant=built and all(r["fixtures"] == rows[0]["fixtures"] for r in rows),
        repeat_invariant=built and rows[0] == rows[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    if not all(result[k] for k in ("all_built", "room_invariant", "repeat_invariant")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
