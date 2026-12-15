from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import RunConfig
from .pamm_config import TOOLS as PAMM_TOOLS
from .turns import PlannerTurnCounter

MCP_TOOLS_MODULE = "pamm_harness.planner.tools.pamm_tools"


def mcp_launch(env: dict[str, str]) -> dict[str, Any]:
    """Launch the PAMM MCP server over stdio."""
    env = {**env, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    spec = {"command": sys.executable, "args": ["-m", MCP_TOOLS_MODULE], "env": env}
    review = json.loads(env.get("PAMM_ACTION_REVIEW", "{}"))
    if review.get("enabled"):
        spec["env_vars"] = [review["api_key_env"]]
    return spec

class EventSink:
    """Record planner events and tool calls for one episode."""

    def __init__(self, traj_path: Path) -> None:
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = traj_path.open("w")
        self._t0 = time.time()
        self.tool_calls: dict[str, int] = {}
        self.planner_turns = PlannerTurnCounter()

    def emit(self, kind: str, payload: dict[str, Any]) -> None:
        self.planner_turns.observe(kind, payload)
        if kind == "tool_use":
            short = str(payload.get("name", "")).rsplit("__", 1)[-1]
            self.tool_calls[short] = self.tool_calls.get(short, 0) + 1
        self._fh.write(
            json.dumps({"t": round(time.time() - self._t0, 2), "kind": kind, **payload})
            + "\n"
        )
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

@dataclass
class EpisodeContext:
    briefing: str
    first_prompt: str
    model: str
    max_turns: int
    effort: str | None
    mcp_env: dict[str, str]
    workdir: Path
    timeout: int

@dataclass
class SessionOutcome:
    turns: int = 0
    cost_usd: float | None = None
    usage: dict = field(default_factory=dict)
    error: str | None = None
    subtype: str | None = None
    extra: dict = field(default_factory=dict)

RATE_LIMIT_MARKERS = (
    "rate limit",
    "rate_limit",
    "rate limited",
    "limit exceeded",
    "429",
    "overloaded",
    "too many requests",
    "temporarily limiting",
    "session limit",
    "usage limit",
    "hit your session",
)

USAGE_LIMIT_MARKERS = ("usage limit", "usage_limit", "session limit", "hit your session",
                       "hit your limit")

def is_rate_limited(text: str) -> bool:
    low = (text or "").lower()
    return any(marker in low for marker in RATE_LIMIT_MARKERS)

def is_usage_limited(text: str) -> bool:
    low = (text or "").lower()
    return any(marker in low for marker in USAGE_LIMIT_MARKERS)

def throttle_tag(text: str) -> str | None:
    """'usage_limited', 'rate_limited' or None for an error or reply text."""
    if is_usage_limited(text):
        return "usage_limited"
    if is_rate_limited(text):
        return "rate_limited"
    return None


def expected_tools(condition):
    if condition != 'pamm':
        raise ValueError(f'Unknown planner condition {condition}')
    return set(PAMM_TOOLS)

class PreflightError(RuntimeError):
    pass

def _probe_mcp_tools(cfg: RunConfig, timeout: float = 60.0) -> list[str]:
    """Query the tools registered by the MCP server."""
    import threading

    env = dict(os.environ)
    spec = mcp_launch(mcp_env_for(cfg, live_dir=None))
    env.update(spec["env"])
    proc = subprocess.Popen(
        [spec["command"], *spec["args"]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
    )

    stderr_chunks: list[str] = []

    def drain_stderr() -> None:
        for line in proc.stderr:  # type: ignore[union-attr]
            stderr_chunks.append(line)

    threading.Thread(target=drain_stderr, daemon=True).start()

    def send(msg: dict) -> None:
        proc.stdin.write(json.dumps(msg) + "\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]

    result: dict[str, Any] = {}

    def read_until_id(target: int) -> dict | None:
        while True:
            line = proc.stdout.readline()  # type: ignore[union-attr]
            if not line:
                return None
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("id") == target:
                return msg

    def handshake() -> None:
        send({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "preflight", "version": "1"},
            },
        })
        if read_until_id(1) is None:
            return
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        msg = read_until_id(2)
        if msg is not None:
            result["msg"] = msg

    worker = threading.Thread(target=handshake, daemon=True)
    worker.start()
    worker.join(timeout)

    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001 - teardown is best-effort
        proc.kill()

    msg = result.get("msg")
    if msg is None:
        raise PreflightError(
            "MCP tool server never answered tools/list within {}s. Run it directly to see "
            "why:\n  python -m {}\nstderr:\n{}".format(
                timeout, MCP_TOOLS_MODULE, "".join(stderr_chunks).strip()[-2000:]
            )
        )
    if "result" not in msg:
        raise PreflightError("MCP tool server tools/list returned an error: {}".format(msg))
    return [t["name"] for t in msg["result"].get("tools", [])]

def mcp_env_for(cfg: RunConfig, live_dir: Path | None, instruction: str | None = None) -> dict[str, str]:
    env = {
        "PAMM_CONDITION": cfg.condition,
        "PAMM_SERVER_URL": cfg.env_url,
        "PAMM_VLA_URL": cfg.vla_url,
        "PAMM_REVIEW_EVERY": str(cfg.review_every),
    }
    if instruction:
        env["PAMM_INSTRUCTION"] = str(instruction)
    if live_dir is not None:
        env["PAMM_LIVE_DIR"] = str(live_dir)
    return env
