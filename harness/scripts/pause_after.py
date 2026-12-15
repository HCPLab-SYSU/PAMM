"""Pause the serial evaluator after a completed episode; preserve its resume manifest."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from pamm_harness.planner.pamm_plan import read_plan, expected_episodes
import re
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--after", required=True, help="Episode directory, for example 13_harness")
parser.add_argument("--watch", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--pid", type=int, help=argparse.SUPPRESS)
parser.add_argument("--start-ticks", help=argparse.SUPPRESS)
parser.add_argument("--out", help="Evaluation output directory; defaults to the active driver output")
args = parser.parse_args()
if not re.fullmatch(r"\d{2}_(baseline|harness)", args.after):
    raise SystemExit("Use an episode directory such as 13_harness.")
record = json.loads((root/"services/evaluation.json").read_text())
out = Path(args.out or record.get("out", root/"outputs/formal_40")).resolve()
if out != Path(record.get("out", root/"outputs/formal_40")).resolve():
    raise SystemExit("Pause output differs from the active driver output.")
if args.after not in expected_episodes(read_plan(out)):
    raise SystemExit("Pause boundary is outside the evaluation plan.")
services = root / "services"
report = out / args.after / "report.json"

def identity(pid):
    proc = Path("/proc") / str(pid)
    try:
        command = (proc / "cmdline").read_bytes().decode().split("\0")
        fields = (proc / "stat").read_text().split()
        if fields[2] == "Z" or command[1:5] != ["-u", "-m", "pamm_harness.pamm", "eval"]:
            return None
        return fields[21] if (proc / "cwd").resolve() == root else None
    except (OSError, IndexError):
        return None

def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)

if not args.watch:
    if report.exists() and json.loads(report.read_text()).get("status") == "completed":
        raise SystemExit("Choose an unfinished episode as the pause boundary.")
    state = json.loads((services / "evaluation.json").read_text())
    ticks = identity(state["pid"])
    if ticks is None:
        raise SystemExit("The recorded evaluator is already stopped.")
    controller = services / "pause_controller.json"
    if controller.exists():
        previous = json.loads(controller.read_text())
        proc = Path("/proc") / str(previous["pid"])
        try:
            command = (proc / "cmdline").read_bytes().decode().split("\0")
            if str(Path(__file__).resolve()) in command and "--watch" in command:
                raise SystemExit("A pause controller is already running.")
        except OSError:
            pass
    with (services / "pause_after.log").open("a") as log:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
            "--watch", "--out", str(out), "--after", args.after, "--pid", str(state["pid"]), "--start-ticks", ticks],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    result = {"pid": process.pid, "driver_pid": state["pid"], "after": args.after,
              "started": time.time(), "status": "waiting_for_episode"}
    write(controller, result)
    print(json.dumps(result))
    raise SystemExit(0)

while True:
    if identity(args.pid) != args.start_ticks:
        raise SystemExit("Evaluator exited before the requested pause boundary.")
    if report.exists() and json.loads(report.read_text()).get("status") == "completed":
        break
    time.sleep(0.05)
os.kill(args.pid, signal.SIGTERM)
deadline = time.monotonic() + 120
while identity(args.pid) == args.start_ticks:
    if time.monotonic() >= deadline:
        raise SystemExit("Evaluator cleanup exceeded 120 seconds; inspect its process and log.")
    time.sleep(0.2)
with (root / "evaluation.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    completed = {p.parent.name: p for p in out.glob("*_*/report.json")
                 if json.loads(p.read_text()).get("status") == "completed"}
    expected = sorted(expected_episodes(read_plan(out)))
    manifest = json.loads((out / "manifest.json").read_text())
    result = {"status": "paused", "after": args.after, "paused_at": time.time(),
              "completed": len(completed), "next_episode": next((p for p in expected if p not in completed), None),
              "fingerprint": manifest["fingerprint"], "driver_pid": args.pid,
              "report_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in completed.items()},
              "resume_argv": [".venv/bin/python", "scripts/run_detached.py", *record.get("args", [])]}
    write(services / "pause_state.json", result)
    controller = services / "pause_controller.json"
    metadata = json.loads(controller.read_text())
    if metadata["pid"] == os.getpid():
        metadata.update(status="paused", finished_at=result["paused_at"])
        write(controller, metadata)
    print(json.dumps(result), flush=True)
