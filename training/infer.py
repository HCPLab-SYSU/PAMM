"""Run a prepared PAMM checkpoint on a single recorded observation."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "vendor/openpi/src"), str(ROOT / "vendor/openpi/packages/openpi-client/src"),
                str(ROOT / "real_robot/scripts")]

def load(robot, variant, checkpoint):
    from openpi.policies import policy_config
    from openpi.training import config
    if variant not in ("F","C","G","S") and not (robot == "franka" and variant == "MIX"):
        raise ValueError(f"Unknown {robot} policy {variant}")
    if robot == "g1d":
        from run_training import make_config
        settings = make_config(variant)
    elif variant == "MIX":
        sys.path.insert(0, str(ROOT / "simulation/tools"))
        from mixed_bc import config as mixed
        settings = mixed()
    else:
        settings = config.get_config(f"pi05_pamm_{variant}")
    return policy_config.create_trained_policy(settings, checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=("franka", "g1d"))
    parser.add_argument("variant", choices=("F","C","G","S","MIX"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observation", type=Path, help="NPZ with camera images, state, and prompt")
    args = parser.parse_args()
    with np.load(args.observation, allow_pickle=False) as data:
        sample = dict(data)
    sample["prompt"] = str(sample["prompt"].item())
    actions = np.asarray(load(args.robot,args.variant,args.checkpoint).infer(sample)["actions"])
    expected = (10,12) if args.robot == "franka" else (30,10)
    if actions.shape != expected or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite actions of shape {expected}, received {actions.shape}")
    print(f"{args.robot} {args.variant}: {actions.shape} finite actions")
