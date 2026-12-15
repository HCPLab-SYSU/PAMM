"""HTTP service for the PAMM π0.5 MIX policy."""
from __future__ import annotations
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import os
import dataclasses
import runpy
import time
import numpy as np
from pamm_harness.planner.tools.pamm_client import pack, unpack

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--mixed-source', default=os.environ.get('PAMM_PI05_CONFIG'))
    args = parser.parse_args()
    from openpi.training import config
    from openpi.policies import policy_config
    import jax
    if args.mixed_source:
        mixed = runpy.run_path(args.mixed_source)['config']()
    else:
        base = config.get_config('pi05_pamm_F')
        mixed = dataclasses.replace(base, name='pi05_pamm_MIX',
                                    data=dataclasses.replace(base.data, repo_id='pamm/franka_tidy_MIX'))
    config._CONFIGS_DICT[mixed.name] = mixed
    started = time.monotonic()
    policy = policy_config.create_trained_policy(mixed, args.checkpoint)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    audit = (out / 'policy_audit.jsonl').open('a', buffering=1)
    transform = policy._input_transform
    current = {}
    def audited_transform(observation):
        prompt = str(observation['prompt'])
        value = transform(observation)
        tokens = np.asarray(value['tokenized_prompt'])
        audit.write(json.dumps({'time': time.time(), **current,
                    'prompt': prompt, 'token_shape': list(tokens.shape),
                    'token_count': int(np.asarray(value['tokenized_prompt_mask']).sum()),
                    'token_sha256': hashlib.sha256(tokens.tobytes()).hexdigest()})+'\n')
        return value
    policy._input_transform = audited_transform
    metadata = dict(protocol='pamm-bc-policy/2', config=mixed.name, checkpoint=args.checkpoint,
                    state_dim=20, action_dim=12, cameras=2, horizon=mixed.model.action_horizon,
                    scene_seed_reset=True, load_seconds=time.monotonic()-started,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    normalization_sha256={str(p.relative_to(args.checkpoint)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(Path(args.checkpoint).glob('assets/**/norm_stats.json'))})
    class Handler(BaseHTTPRequestHandler):
        def send(self, data):
            self.send_response(200); self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            self.send(json.dumps(metadata).encode())
        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 8_000_000:
                    raise ValueError('Invalid packet size')
                body = self.rfile.read(length)
                if self.path == '/reset':
                    seed = json.loads(body)['seed']
                    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                        raise ValueError('Expected uint32 seed')
                    policy._rng = jax.random.key(seed)
                    current.update(seed=seed, call=0)
                    audit.write(json.dumps({'time':time.time(), 'reset_seed':seed})+'\n')
                    self.send(json.dumps({'seed':seed}).encode()); return
                obs = unpack(body); obs['prompt'] = str(obs['prompt'].item())
                current['call'] = current.get('call', 0)+1
                tick = time.monotonic()
                action = np.asarray(policy.infer(obs)['actions'], dtype=np.float32)
                if action.shape != (mixed.model.action_horizon,12) or not np.isfinite(action).all():
                    raise ValueError('Invalid policy action chunk')
                self.send(pack(actions=action, inference_seconds=time.monotonic()-tick))
            except Exception as exc:
                import traceback
                traceback.print_exc(); self.send_error(500, str(exc))
        def log_message(self, *args):
            pass
    print(json.dumps({'ready':True, **metadata}), flush=True)
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

if __name__ == '__main__':
    main()
