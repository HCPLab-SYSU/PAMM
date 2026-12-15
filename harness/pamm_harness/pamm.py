"""PAMM launch, validation, paired evaluation, summary and recorded-action replay."""
import argparse
import json
import signal
from pathlib import Path
from pamm_harness.settings import load
from pamm_harness.planner import pamm_runner as runner

def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt('Termination requested; closing owned episode services')
    signal.signal(signal.SIGTERM,terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('preflight','policy','eval','summarize','replay'))
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1] / 'configs/experiments/pamm.yaml'))
    parser.add_argument('--out')
    parser.add_argument('--condition',choices=('baseline','harness','both'),default='both')
    parser.add_argument('--indices',help='Comma-separated zero-based scene indices')
    parser.add_argument('--steps',type=int,help='Explicit smoke-test control budget')
    parser.add_argument('--attempt',help='Recorded attempt directory for replay')
    args = parser.parse_args()
    cfg = load(args.config).run_config()
    if args.out: cfg.output_root = str(Path(args.out).resolve())
    if args.command=='preflight': result = runner.preflight(cfg,with_planner=args.condition!='baseline')
    elif args.command=='policy': result = runner.preflight(cfg,with_policy=True,with_planner=False)
    elif args.command=='summarize': result = runner.summarize(cfg.output_root)
    elif args.command=='replay':
        from pamm_harness.environment.pamm_replay import replay
        result = replay(cfg,args.attempt,cfg.output_root)
    else:
        conditions = ('baseline','harness') if args.condition=='both' else (args.condition,)
        indices = [int(i) for i in args.indices.split(',')] if args.indices else None
        result = runner.run(cfg,conditions,indices,args.steps)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
