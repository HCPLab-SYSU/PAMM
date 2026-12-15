from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS_DIR = REPO_ROOT / "configs" / "experiments"

KEYS = {
    "dataset": {"name", "split"},
    "environment": {"url"},
    "vla": {"url"},
    "planner": {"runtime", "model", "effort", "tools", "max_turns", "episode_timeout_s"},
    "harness": {"review_every"},
    "output": {"dir"},
    "task": {"instruction", "preference", "weights"},
    "action_review": {"enabled", "base_url", "model", "api_key_env", "proxy_url", "timeout_s", "max_delta", "max_rotation_delta", "require_review"},
    "evaluation": {"eval_root", "helper_root", "sim_python", "sim_env", "policy_env",
                   "checkpoint", "policy_config", "policy_python", "chunk", "gpu",
                   "catalog_selection", "metrics", "spl", "ne", "export", "spl_cache", "min_free_gpu_mib", "max_gpu_utilization", "catalogs", "seed", "video", "max_attempts", "excluded_gpus_file", "planner_proxy_url", "codex_bin"},
}

DOCS = "README.md"

TOP_LEVEL = set(KEYS) | {"name"}

class SettingsError(ValueError):
    pass

def _read(path: Path) -> dict:
    try:
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        raise SettingsError("config file not found: {}".format(path)) from None
    if not isinstance(data, dict):
        raise SettingsError("{} must contain a mapping".format(path))
    return data

def _validate(data: dict, source: Path) -> None:
    unknown = set(data) - TOP_LEVEL
    if unknown:
        raise SettingsError("{}: unknown section(s) {}".format(source, sorted(unknown)))
    for section, allowed in KEYS.items():
        value = data.get(section)
        if value is None:
            continue
        if not isinstance(value, dict):
            raise SettingsError("{}: '{}' must be a mapping".format(source, section))
        extra = set(value) - allowed
        if extra:
            raise SettingsError("{}: unknown {} key(s) {}; allowed: {} (see {})".format(
                source, section, sorted(extra), sorted(allowed), DOCS))


def load(config: str | Path) -> "Settings":
    source = Path(config).resolve()
    data = _read(source)
    site = os.environ.get("PAMM_SITE_CONFIG")
    if data.get("dataset", {}).get("name") == "pamm":
        if site:
            overlay = _read(Path(site).expanduser())
            _validate(overlay, Path(site))
            for section, values in overlay.items():
                if not isinstance(values, dict):
                    raise SettingsError(f"Expected a settings section: {section}")
                data.setdefault(section, {}).update(values)
        output = data.setdefault("output", {})
        output["dir"] = str((REPO_ROOT / output.get("dir", "outputs")).resolve())
        evaluation = data["evaluation"]
        for key in ("eval_root", "spl_cache"):
            if evaluation.get(key):
                evaluation[key] = str((REPO_ROOT / evaluation[key]).resolve())
        if evaluation.get("catalogs"):
            evaluation["catalogs"] = [str((REPO_ROOT / path).resolve()) for path in evaluation["catalogs"]]
        evaluation.setdefault("helper_root", str(REPO_ROOT / "pamm_harness/environment/support"))
        if evaluation.get("codex_bin") == "codex":
            evaluation["codex_bin"] = shutil.which("codex") or "codex"
    _validate(data, source)
    return Settings(source=source, data=data)

@dataclass
class Settings:
    source: Path
    data: dict

    def section(self, name: str) -> dict:
        return dict(self.data.get(name) or {})

    @property
    def name(self) -> str:
        if self.data.get("name"):
            return str(self.data["name"])
        try:
            rel = self.source.with_suffix("").relative_to(EXPERIMENTS_DIR)
        except ValueError:
            return self.source.stem
        return "_".join(rel.parts)

    def run_config(self):
        from .planner.config import RunConfig

        ds, env, vla = self.section("dataset"), self.section("environment"), self.section("vla")
        output = self.section("output")
        cfg = RunConfig(
            dataset=str(ds.get("name", "pamm")),
            split=str(ds.get("split", "test")),
            env_url=str(env.get("url", RunConfig.env_url)),
            vla_url=str(vla.get("url", RunConfig.vla_url)),
            run_name=self.name,
            output_root=str(output.get("dir", RunConfig.output_root)),
        )
        if cfg.dataset != "pamm":
            raise SettingsError("Expected a PAMM experiment profile")
        from .planner.pamm_config import configure
        return configure(self, cfg)
