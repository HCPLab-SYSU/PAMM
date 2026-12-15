"""Manage a Codex session and its MCP subprocesses."""
import argparse
import json
from pathlib import Path
import traceback
from .config import RunConfig
from .pamm_runner import _run_harness_in_process, dump
from .tools.pamm_client import EnvironmentClient

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',required=True)
    args=parser.parse_args()
    spec=json.loads(Path(args.spec).read_text())
    directory=Path(spec['directory'])
    try:
        config=RunConfig(**spec['config'])
        result={'metrics':_run_harness_in_process(config,EnvironmentClient(config.env_url),
                      spec['task'],spec['preference'],directory)}
    except Exception as exc:
        result={'error':str(exc),'traceback':traceback.format_exc()}
    dump(directory/'planner_result.json',result)

if __name__=='__main__': main()
