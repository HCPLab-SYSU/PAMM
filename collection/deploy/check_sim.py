"""Check the shared simulation install. No network access, collection or policy execution."""
import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check_source(package, commit):
    spec = importlib.util.find_spec(package)
    if not spec or not spec.origin:
        raise SystemExit(f'{package} is not importable. Install the prepared editable source tree.')
    module = Path(spec.origin).resolve().parent
    actual = subprocess.check_output(['git', '-C', str(module.parent), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != commit:
        raise SystemExit(f'{package}: found revision {actual}, expected {commit}')
    print(package, md.version(package), actual)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', action='store_true', help='check files needed by the example; not a complete asset audit')
    p.add_argument('--render', action='store_true', help='render one small offscreen MuJoCo frame')
    a = p.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise SystemExit('Use Python 3.11 for the simulator.')
    suite = check_source('robosuite', '85abee228d1c43ab1939bce33028099945d453b4')
    casa = check_source('robocasa', 'be22d659b02db8f6d7f3a3c3edc742934fdcbaae')
    if hashlib.sha256((suite/'models/assets/grippers/panda_gripper.xml').read_bytes()).hexdigest() != '06712e319c352b3ebeb21bc5751dcb82d3d1a2fc1467f674a668717e54d2bd2c':
        raise SystemExit('Panda gripper mismatch: reinstall from deploy/prepare_sim.sh')
    if md.version('mujoco') != '3.3.1':
        raise SystemExit('MuJoCo 3.3.1 is required for the recorded states.')
    if a.assets:
        assets = casa/'models/assets'
        cfg = json.loads((ROOT/'examples/kitchen-four.json').read_text())
        missing = [str(assets/'objects'/o['asset_variant']) for o in cfg['episode']['objects'] if not (assets/'objects'/o['asset_variant']).is_file()]
        missing.extend(str(assets/n) for n in ('fixtures','textures','generative_textures') if not (assets/n).is_dir())
        if missing:
            raise SystemExit('Missing simulator assets (see deploy/README.md):\n' + '\n'.join(missing))
    if a.render:
        import mujoco
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 2"/><geom type="sphere" size=".15"/></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=64, width=64) as renderer:
            renderer.update_scene(data)
            image = renderer.render()
            if image.shape != (64, 64, 3) or not image.any():
                raise SystemExit('Offscreen render returned an empty image')
    print('OK: shared simulator' + (' + example assets' if a.assets else '') + (' + offscreen RGB' if a.render else ''))


if __name__ == '__main__':
    main()
