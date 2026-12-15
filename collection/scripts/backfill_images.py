"""Render the two policy cameras offline from the recorded physics states.

Human exports can omit per-step RGB (it is ~85% of the bytes and of the save
time). Every frame's integration state is recorded (``replay_states``), so the
observations are re-rendered here with the recorded compiled model, exactly as
the live ObservationView does (copy state -> mj_forward -> render).

  python -m scripts.backfill_images JOB_DIR            # add image/wrist_image to trajectory.npz
  python -m scripts.backfill_images JOB_DIR --verify   # compare against stored images, write nothing
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import zipfile

import numpy as np

IMG = 224


def render_states(job, rows=None):
    import mujoco
    from pamm.replay_state import load_native_model
    from pamm.archive_io import array_rows, array_info
    from pamm.scene_setup import CAM_BASE, CAM_WRIST
    path = Path(job) / 'trajectory.npz'
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive['replay_model_json']))
        spec = int(archive['replay_state_spec'])
    model = load_native_model(manifest, base_dir=Path(job))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=IMG, width=IMG)
    options = mujoco.MjvOption()
    options.geomgroup[0], options.geomgroup[1] = 0, 1
    total = array_info(path, 'replay_states')['shape'][0]
    wanted = range(total) if rows is None else rows
    images, wrists = [], []
    index = 0
    for i, state in enumerate(array_rows(path, 'replay_states')):
        if rows is not None and i not in rows:
            continue
        mujoco.mj_setState(model, data, np.asarray(state, np.float64), spec)
        mujoco.mj_forward(model, data)
        out = []
        for camera in (CAM_BASE, CAM_WRIST):
            renderer.update_scene(data, camera=camera, scene_option=options)
            out.append(renderer.render().copy())
        images.append(out[0])
        wrists.append(out[1])
        index += 1
    renderer.close()
    return np.stack(images), np.stack(wrists), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path, help='Export directory, or a root with --all')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--sample', type=int, default=0, help='Verify only every Nth frame')
    parser.add_argument('--all', action='store_true', help='Backfill every */exports/*/ under JOB lacking images')
    args = parser.parse_args()
    if args.all:
        for trajectory in sorted(args.job.glob('**/exports/*/trajectory.npz')):
            with zipfile.ZipFile(trajectory) as archive:
                if 'image.npy' in archive.namelist():
                    continue
            print(trajectory.parent, flush=True)
            backfill(trajectory.parent)
        return
    path = args.job / 'trajectory.npz'
    started = time.monotonic()
    if args.verify:
        with np.load(path, allow_pickle=False) as archive:
            stored, stored_wrist = archive['image'], archive['wrist_image']
            final, final_wrist = archive['final_image'], archive['final_wrist_image']
        frames = len(stored)
        rows = set(range(0, frames + 1, args.sample)) if args.sample else None
        images, wrists, total = render_states(args.job, rows)
        order = sorted(rows) if rows else list(range(total))
        reference = np.concatenate([stored, final[None]])
        reference_wrist = np.concatenate([stored_wrist, final_wrist[None]])
        diff = np.abs(images.astype(int) - reference[order].astype(int))
        diff_w = np.abs(wrists.astype(int) - reference_wrist[order].astype(int))
        print(json.dumps(dict(frames=frames, checked=len(order), base_max=int(diff.max()),
                              base_identical=float((diff.reshape(len(order), -1).max(1) == 0).mean()),
                              wrist_max=int(diff_w.max()),
                              wrist_identical=float((diff_w.reshape(len(order), -1).max(1) == 0).mean()),
                              seconds=round(time.monotonic() - started, 1))))
        return
    backfill(args.job)


def backfill(job):
    started = time.monotonic()
    path = Path(job) / 'trajectory.npz'
    with zipfile.ZipFile(path) as archive:
        if 'image.npy' in archive.namelist():
            print('images already present')
            return
    images, wrists, total = render_states(job)
    arrays = dict(image=images[:-1], wrist_image=wrists[:-1], final_image=images[-1], final_wrist_image=wrists[-1])
    with zipfile.ZipFile(path, mode='a', compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                         allowZip64=True) as archive:
        for key, value in arrays.items():
            with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)
    manifest_path = Path(job) / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        from pamm.replay_state import file_sha256
        manifest['images'] = dict(status='backfilled', renderer='mujoco.Renderer', size=IMG,
                                  backfilled_at=time.time())
        if 'trajectory' in manifest.get('artifacts', {}):
            manifest['artifacts']['trajectory'].update(sha256=file_sha256(path), bytes=path.stat().st_size,
                                                       deferred_sha256=manifest['artifacts']['trajectory'].get('sha256'))
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False))
    print(json.dumps(dict(frames=total - 1, seconds=round(time.monotonic() - started, 1))))


if __name__ == '__main__':
    main()
