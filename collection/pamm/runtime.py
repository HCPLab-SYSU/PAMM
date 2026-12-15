"""Repository paths and reproducibility metadata shared by supported entry points."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys

from collection import __file__ as collection_file

ROOT = Path(os.environ.get("PAMM_ROOT", Path(collection_file).parent)).expanduser().resolve()
COLLECTION_BEHAVIOR_DEFAULTS = {
    "PAMM_COLLISION_NAV": "1",
    "PAMM_PASSIVE_SUPPORT_POLICY": "bounded_support",
    "PAMM_GRASP_ATTACHMENT": "weld", "PAMM_NAV_LINE_TRACKING": "1",
}


def provenance():
    """Record the Git revision and hashes of collection inputs."""
    files = [*sorted((ROOT / "pamm").rglob("*.py")),
             *sorted((ROOT / "scripts").glob("*.py")),
             *sorted((ROOT / "configs").glob("*.json"))]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    from .job_lifecycle import process_identity
    from .settings import SETTINGS
    # Record the simulator settings, not unrelated credentials prefixed PAMM_ or DEMO_.
    record_env = set(SETTINGS) | {'CUDA_VISIBLE_DEVICES', 'MUJOCO_GL', 'MUJOCO_EGL_DEVICE_ID'}
    return {"root": str(ROOT), "host": platform.node(), "python": sys.executable,
            "worker": process_identity(),
            "python_version": platform.python_version(), "commit": commit,
            "files_sha256": hashes,
            "environment": {k: v for k, v in sorted(os.environ.items())
                            if k in record_env}}


def freeze_execution(request, evidence=None):
    from .collection_contract import manifest_digest
    evidence = evidence or provenance()
    frozen = dict(commit=evidence["commit"], files_sha256=manifest_digest(evidence["files_sha256"]))
    settings = dict(COLLECTION_BEHAVIOR_DEFAULTS)
    settings.update({k: v for k, v in evidence.get("environment", {}).items()
                     if k.startswith(("PAMM_", "DEMO_")) and k not in ("PAMM_ROOT", "PAMM_RUN_SIM_TESTS")})
    frozen["behavior_settings"] = settings
    if not frozen["commit"]:
        raise ValueError("Queued execution requires a git revision")
    result = dict(request)
    if "execution" in result and result["execution"] != frozen:
        raise ValueError("Queued request belongs to a different code/configuration snapshot")
    result["execution"] = frozen
    return result


def validate_execution(request, evidence=None):
    if request.get("phase") not in ("diagnostic", "screening", "augmentation"):
        raise ValueError("This worker cannot launch formal smoke or full collection")
    if "execution" not in request:
        raise ValueError("Queued request lacks frozen execution provenance")
    freeze_execution(request, evidence)
