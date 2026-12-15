"""Prepare one published PAMM checkpoint for training or inference."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

REPOS = {"franka":"pamm-project/pamm-franka-simulation-pi0.5", "g1d":"pamm-project/pamm-g1d-realworld-pi0.5"}
REVISIONS = {"franka":"4d88ea0e3788a59189350130781f6d24d7cb17a8","g1d":"747576cd2e632cbac7d7722d99353b262638504c"}


def prepare(robot, variant, destination, source=None):
    if variant not in (("F","C","G","S","MIX") if robot=="franka" else ("F","C","G","S")):
        raise ValueError(f"Invalid {robot} policy {variant}")
    if source is None:
        from huggingface_hub import snapshot_download
        source = Path(snapshot_download(REPOS[robot], revision=REVISIONS[robot], allow_patterns=[variant+"/*"]))
    root = source.resolve() / variant
    statistics, = (root / "assets").rglob("norm_stats.json")
    params = root / "params"
    if not params.is_dir() or destination.exists():
        raise ValueError("Expected checkpoint parameters and a new destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=destination.parent))
    try:
        (stage / "params").symlink_to(params, target_is_directory=True)
        norm = stage / "assets/pamm" / (f"franka_tidy_{variant}" if robot=="franka" else f"g1d_{variant}") / statistics.name
        norm.parent.mkdir(parents=True)
        shutil.copyfile(statistics,norm)
        if hashlib.sha256(norm.read_bytes()).digest() != hashlib.sha256(statistics.read_bytes()).digest():
            raise IOError("Normalization statistics checksum mismatch")
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot",choices=REPOS)
    p.add_argument("variant",choices=("F","C","G","S","MIX"))
    p.add_argument("destination",type=Path)
    p.add_argument("--source",type=Path, help="Local copy of the model repository")
    a=p.parse_args()
    prepare(a.robot,a.variant,a.destination,a.source)
