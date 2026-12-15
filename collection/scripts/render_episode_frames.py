"""Stream the two policy camera images of an exported episode to stdout (robocasa environment).

  python -m scripts.render_episode_frames JOB_DIR [--texture INDEX] [--size 224]

Render the recorded integration states from trajectory.npz using the episode model.

Output: one JSON header line {"frames", "size", "texture"}, then for every state row (frames + 1 rows, the last
is the final observation) the base image and the wrist image as raw RGB uint8 bytes (size*size*3 each).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--texture', type=int)
    parser.add_argument('--size', type=int, default=224)
    args = parser.parse_args()
    # Frames go to the real stdout; everything any library prints (robocasa registration lines, MuJoCo warnings)
    # is sent to stderr instead, at the file-descriptor level.
    import os
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    import mujoco
    from pamm.replay_state import load_native_model
    from pamm.archive_io import array_rows, array_info
    from pamm.observation_view import CAM_BASE, CAM_WRIST
    path = args.job / 'trajectory.npz'
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive['replay_model_json']))
        spec = int(archive['replay_state_spec'])
        robot = json.loads((args.job / 'manifest.json').read_text()).get('robot') or 'PandaOmron'
        if robot == 'G1DDex1':
            from pamm.robots.g1d_record import CAM_HEAD, CAM_WRIST as G1D_WRIST
            side = np.asarray(archive['state'][:, 36])
            side = np.append(side, side[-1])           # the final observation keeps the last arm
            cameras = [(CAM_HEAD, G1D_WRIST['left' if s > .5 else 'right']) for s in side]
        else:
            cameras = None
    model = load_native_model(manifest, base_dir=args.job)
    texture = None
    if args.texture is not None:
        from pamm.texture_augmentation import apply_textures
        record = apply_textures(model, int(args.texture))
        texture = dict(catalog_index=record['catalog_index'], groups=sorted({c['group'] for c in record['changed']}),
                       changed=len(record['changed']), physics_unchanged=record['physics_unchanged'])
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.size, width=args.size)
    options = mujoco.MjvOption()
    options.geomgroup[0], options.geomgroup[1] = 0, 1
    total = array_info(path, 'replay_states')['shape'][0]
    out.write((json.dumps(dict(frames=total - 1, rows=total, size=args.size, texture=texture)) + '\n').encode())
    for row, state in enumerate(array_rows(path, 'replay_states')):
        mujoco.mj_setState(model, data, np.asarray(state, np.float64), spec)
        mujoco.mj_forward(model, data)
        for camera in (cameras[row] if cameras else (CAM_BASE, CAM_WRIST)):
            renderer.update_scene(data, camera=camera, scene_option=options)
            out.write(np.ascontiguousarray(renderer.render(), dtype=np.uint8).tobytes())
    out.flush()
    renderer.close()


if __name__ == '__main__':
    main()
