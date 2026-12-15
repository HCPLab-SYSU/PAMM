"""Record one scripted collection attempt and its outcome."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import numpy as np
from pamm.scene_setup import prepare_episode, _collect_prepared, _pick_assets
from pamm.collection_contract import SceneSeeds, tidy_objects, manifest_digest, validate_object_seed
from pamm.collection_schedule import atomic_manifest
from pamm.preference_labels import canonical_record, preference
from pamm.runtime import provenance, COLLECTION_BEHAVIOR_DEFAULTS
from pamm.trajectory_schema import component_arrays, episode_end, object_execution


def make_item(episode, n_tidy, seeds, target):
    episode, target = canonical_record(episode), preference(target)
    tidy = tidy_objects(episode, n_tidy)
    validate_object_seed(n_tidy, seeds.object_seed)
    groups = _pick_assets(seeds.object_seed, tidy)
    assets = groups.pop("per_object")
    assets.update({o['name']:o['asset'] for o in tidy if o.get('asset')})
    variants = {o['name']:o['asset_variant'] for o in tidy if o.get('asset_variant')}
    return dict(target_preference=target, obj_assets=assets, asset_groups=groups,
                obj_variants=variants, scene_seeds=asdict(seeds))


def run_job(episode, n_tidy, seeds, target, output, max_steps=14000, request_context=None,
            max_wall_seconds=3600):
    for key, value in COLLECTION_BEHAVIOR_DEFAULTS.items():
        os.environ.setdefault(key, value)
    episode, target = canonical_record(episode), preference(target)
    if request_context is not None:
        request_context = canonical_record(request_context)
    if target not in ("F", "C", "G", "S") or type(max_steps) is not int or max_steps <= 0:
        raise ValueError("Expected one target preference and a positive bounded step budget")
    item = make_item(episode, n_tidy, seeds, target)
    identity = dict(episode=episode, n_tidy=n_tidy, seeds=asdict(seeds), target=target)
    if request_context is not None:
        if any(request_context.get(k) != v for k, v in identity.items()):
            raise ValueError("Queue request disagrees with execution arguments")
        identity = dict(request_context)
        if identity.get("phase") == "augmentation":
            from pamm.collection_schedule import validate_split_request
            validate_split_request(identity)
    else:
        # Standalone diagnostics also need code/settings in their identity.
        # Otherwise two attachment modes share a job ID and overwrite each
        # other when offline review results are joined by ID.
        from pamm.runtime import freeze_execution
        identity = freeze_execution(dict(identity, phase='diagnostic', max_steps=max_steps,
                                         max_wall_seconds=max_wall_seconds))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(schema_version="mm-collection/1.1", job_id=manifest_digest(identity),
                    request=identity, provenance=provenance(), status="running", start_time=time.time())
    atomic_manifest(output / "manifest.json", metadata)
    from pamm.job_progress import JobProgress
    progress = JobProgress(output, max_wall_seconds=max_wall_seconds)
    progress.__enter__()
    ctx = None
    started = time.monotonic()
    try:
        with progress.phase("prepare_episode"):
            if identity.get('initial_artifact'):
                from pamm.frozen_initial import prepare as prepare_frozen
                ctx, error = prepare_frozen(identity)
            else:
                ctx, error = prepare_episode(episode, item, n_tidy)
        if ctx is None:
            from pamm.collection_contract import preparation_status
            metadata.update(status=preparation_status(error), success=False, preparation=error, frames=0)
            return metadata
        from collection.scripts.verify_scene_seed_contract import fixture_manifest
        metadata["room_identity"] = manifest_digest({name: {k: value for k, value in fixture.items()
            if k in ("type", "pos", "size")} for name, fixture in fixture_manifest(ctx["env"]).items()})
        from pamm.initial_state import identity as initial_identity
        metadata['initial_state_id'], metadata['initial_snapshot'] = initial_identity(ctx, metadata['room_identity'])
        metadata['info']=dict(assets_used=ctx['assets_used'])
        atomic_manifest(output/'manifest.json',metadata)
        if metadata['room_identity'] in identity.get('forbidden_rooms', []):
            metadata.update(status='completed', success=False, frames=0,
                            end_reason='room_split_excluded', raw_attempt_only=True)
            return metadata
        if (identity.get('expected_initial_state_id') and
                identity['expected_initial_state_id'] != metadata['initial_state_id']):
            raise ValueError('Frozen smoke initial state differs from the verified shared state')
        if identity.get("room_identity") and identity["room_identity"] != metadata["room_identity"]:
            raise ValueError("Augmentation changed the inherited room identity")
        if "split" in identity:
            metadata["split"] = identity["split"]
        with progress.phase("collect"):
            tr, success, info = _collect_prepared(ctx, max_steps)
        progress.flush()
        final = info.pop("final_obs", None)
        planner = getattr(ctx["ctrl"], "_live_planner", None)
        metadata.update(status="completed", success=bool(success), frames=len(tr), info=info,
                        initial_components=ctx['recorder'].initial_components,
                        semantic_objects=ctx['ctrl']._semantic_specs,
                        navigation=getattr(ctx['ctrl'], '_navigation_records', []),
                        furniture_stop=getattr(ctx['ctrl'], '_furniture_watch', {}).get('latch'),
                        normal_behavior=None, no_hazard=None, posterior=None, ambiguous=True,
                        posterior_reason="calibration_required", decisions=planner.decisions if planner else [],
                        **episode_end(bool(success), info.get("err")),
                        usable_intervals=[], quality_review_required=True)
        from pamm.behavior_evidence import collect as behavior_evidence
        metadata['behavior_evidence'] = behavior_evidence(ctx['ctrl'], info)
        if metadata['behavior_evidence']['rejected']:
            metadata['normal_behavior'] = False
        execution = object_execution([o["name"] for o in ctx["tidy"]], info,
                                     planner.decisions if planner else ())
        metadata["object_execution"] = execution
        metadata['object_travel'] = ctx['recorder'].object_travel.summary(
            {n: row['home'] for n, row in execution.items()})
        metadata["planned_unexecuted"] = [n for n, row in execution.items() if row["status"] == "not_executed"]
        # Make physical results and reconstruction metadata durable before the
        # potentially slow final archive. This is not a completed artifact yet.
        atomic_manifest(output/'manifest.json',dict(metadata,status='finalizing'))
        if tr:
            from pamm.replay_state import file_sha256
            from pamm.archive_io import save_checkpoint, write_from_chunks
            checkpoint_path = save_checkpoint(output, tr[-1]['replay_after'])
            replay_model = progress.model
            arrays = component_arrays(tr, include_replay=False)
            arrays.update(replay_model_json=np.array(json.dumps(replay_model)),
                          replay_state_spec=np.array(tr[0]['replay_before']['state_spec']),
                          observation_geometry=np.array(ctx['recorder'].observation_geometry))
            if final:
                for key, value in final.items():
                    arrays["final_" + key] = value
            arrays["terminated"] = np.zeros(len(tr), dtype=bool)
            arrays["truncated"] = np.zeros(len(tr), dtype=bool)
            arrays["terminated"][-1] = metadata["terminated"]
            arrays["truncated"][-1] = metadata["truncated"]
            from pamm.action_segments import frame_segment_ids
            arrays["segment_id"] = frame_segment_ids(info.get("segments", []), len(tr))
            arrays["n_tidy"] = np.array(n_tidy)
            with progress.phase('save_final',enforce_budget=False):
                with (output / "trajectory.tmp").open("xb") as stream:
                    chunks = [dict(row,path=output/row['path']) for row in progress.chunks]
                    from pamm.storage_budget import BudgetWriter
                    write_from_chunks(BudgetWriter(stream, output),chunks,arrays,progress=progress)
                    stream.flush()
                    os.fsync(stream.fileno())
                (output / "trajectory.tmp").replace(output / "trajectory.npz")
            metadata["artifacts"] = dict(trajectory=dict(relative_path="trajectory.npz",
                bytes=(output/"trajectory.npz").stat().st_size, sha256=file_sha256(output/"trajectory.npz")))
            metadata['artifacts']['final_checkpoint'] = dict(relative_path=checkpoint_path.name,
                bytes=checkpoint_path.stat().st_size,sha256=file_sha256(checkpoint_path))
            if replay_model and "binary_artifact" in replay_model:
                metadata["artifacts"]["replay_model"] = replay_model["binary_artifact"]
        return metadata
    except Exception as exc:
        metadata.update(status="failed", error=repr(exc))
        raise
    finally:
        try:
            progress.flush()
        finally:
            progress.__exit__()
            if ctx is not None:
                if ctx.get('recorder') is not None:
                    ctx['recorder'].close()
                ctx["env"].close()
            metadata["wall_seconds"] = time.monotonic()-started
            metadata["progress"] = progress.publish(finished=True)
            atomic_manifest(output / "manifest.json", metadata)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode", type=Path)
    ap.add_argument("--target", type=preference, choices=list("FCGS"), required=True)
    ap.add_argument("--n-tidy", type=int, choices=(4, 5, 6), default=4)
    ap.add_argument("--env-seed", required=True, type=int)
    ap.add_argument("--object-seed", required=True, type=int)
    ap.add_argument("--object-aug-seed", type=int)
    ap.add_argument("--robot-aug-seed", type=int)
    ap.add_argument("--max-steps", type=int, default=14000)
    ap.add_argument("--max-wall-seconds", type=float, default=3600)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = run_job(json.loads(args.episode.read_text()), args.n_tidy,
                     SceneSeeds(args.env_seed, args.object_seed, args.object_aug_seed, args.robot_aug_seed),
                     args.target, args.out, args.max_steps, max_wall_seconds=args.max_wall_seconds)
    print(json.dumps({k: result.get(k) for k in ("job_id", "status", "success", "frames")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
