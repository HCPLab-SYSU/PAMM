"""PAMM planner configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class RunConfig:
    dataset: str = "pamm"
    split: str = "test"
    run_name: str | None = None
    output_root: str = "outputs"
    env_url: str = "http://127.0.0.1:9200"
    vla_url: str = "http://127.0.0.1:8000"
    planner_runtime: str = "codex"
    model: str = "gpt-6-astra"
    effort: str | None = "high"
    max_turns: int = 1000
    episode_timeout: int = 21600
    condition: str = "pamm"
    tools: list = field(default_factory=list)
    review_every: int = 16
    task_instruction: str = ""
    preference_instruction: str = ""
    preference_weights: dict | None = None
    pamm: dict = field(default_factory=dict)
    action_review: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
