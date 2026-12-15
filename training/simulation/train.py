import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys


CODE_ROOT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PI05_RUN_ROOT", CODE_ROOT))
RUNTIME = Path(os.environ.get("PI05_OPENPI_ROOT", CODE_ROOT.parent / "vendor/openpi"))
sys.path[:0] = [str(CODE_ROOT.parent), str(CODE_ROOT / "tools"), str(RUNTIME / "src"), str(RUNTIME / "scripts"),
                str(RUNTIME / "packages/openpi-client/src")]
os.environ.setdefault("PI05_RUN_ROOT", str(ROOT))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def make_config(arguments):
    from openpi.training import config, optimizer, weight_loaders

    if arguments.preference == "MIX":
        import mixed_bc

        configuration = mixed_bc.config()
    else:
        configuration = config.get_config(f"pi05_pamm_{arguments.preference}")
    return dataclasses.replace(
        configuration,
        batch_size=arguments.batch,
        fsdp_devices=arguments.fsdp,
        seed=42,
        num_train_steps=arguments.steps,
        exp_name=arguments.exp or (
            f"bc_{arguments.preference}_scene_fixed_native_pi05_4gpu_b80_lr25_v1"
            if arguments.preference == "MIX"
            else f"bc_{arguments.preference}_native_pi05_4gpu_b80_lr25_v"
            + ("2" if arguments.preference == "F" else "1")
        ),
        checkpoint_base_dir=arguments.checkpoint_root,
        weight_loader=weight_loaders.CheckpointWeightLoader(arguments.initial_params),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30000, decay_lr=2.5e-6
        ),
        optimizer=optimizer.AdamW(b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10, clip_gradient_norm=1.0),
        ema_decay=0.999,
        resume=arguments.resume,
        overwrite=False,
        wandb_enabled=False,
        save_interval=arguments.save_interval,
        keep_period=5000,
    )


def main():
    parser = argparse.ArgumentParser(description="Train a π0.5 simulation policy by behavior cloning.")
    parser.add_argument("--preference", choices=("F", "C", "S", "G", "MIX"), required=True)
    parser.add_argument("--batch", type=int, default=80)
    parser.add_argument("--fsdp", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--exp")
    parser.add_argument("--checkpoint-root", default=str(Path(os.environ.get("PI05_STORAGE_ROOT", ROOT / "storage")) / "checkpoints"))
    parser.add_argument("--initial-params", default=os.environ.get("PI05_INITIAL_PARAMS", str(ROOT / "weights/pi05_base/params")))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    arguments = parser.parse_args()
    if min(arguments.batch, arguments.fsdp, arguments.steps, arguments.save_interval) < 1:
        parser.error("Batch size, device count, steps, and save interval must be positive")
    if arguments.batch % arguments.fsdp:
        parser.error("Global batch size must be divisible by FSDP devices")
    configuration = make_config(arguments)
    if arguments.prepare_only:
        print(json.dumps(dataclasses.asdict(configuration), indent=2, default=str))
        return
    if not arguments.resume and not Path(arguments.initial_params).is_dir():
        parser.error("Initial params directory is missing; download or supply the native pi05 base")
    if arguments.preference == "MIX":
        import mixed_bc
        from openpi.training import data_loader

        original = data_loader.create_torch_dataset
        data_loader.create_torch_dataset = lambda data, horizon, model: (
            mixed_bc.create_dataset(data, horizon)
            if data.repo_id == "pamm/franka_tidy_MIX" else original(data, horizon, model)
        )
    import train

    train.main(configuration)


if __name__ == "__main__":
    main()
