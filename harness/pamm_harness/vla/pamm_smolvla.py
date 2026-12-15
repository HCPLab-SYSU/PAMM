"""SmolVLA HTTP adapter for PAMM."""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import time

import numpy as np

from pamm_harness.planner.tools.pamm_client import pack, unpack


def make_batch(sample):
    import torch
    state = np.asarray(sample['observation/state'], dtype=np.float32)
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError('Expected finite 20D proprioception')
    batch = {'observation.state': torch.from_numpy(state.copy())[None],
             'task': [str(sample['prompt'].item())]}
    for camera, key in [('camera1', 'observation/image'), ('camera2', 'observation/wrist_image')]:
        value = sample[key]
        if value.shape != (224, 224, 3) or value.dtype != np.uint8:
            raise ValueError('Expected uint8 224x224 RGB')
        batch[f'observation.images.{camera}'] = torch.from_numpy(value.copy()).permute(2, 0, 1).float()[None] / 255
    return batch


def reset_policy(policy, seed):
    import torch
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('Expected uint32 seed')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    policy.reset()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    started = time.monotonic()
    checkpoint = Path(args.checkpoint)
    policy = SmolVLAPolicy.from_pretrained(checkpoint).float().to('cuda').eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=checkpoint)
    if policy.config.chunk_size != 10 or tuple(policy.config.output_features['action'].shape) != (12,):
        raise ValueError('Expected checkpoint with 10x12 action chunks')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audit = (out / 'policy_audit.jsonl').open('a', buffering=1)
    current = {}
    metadata = dict(protocol='pamm-bc-policy/2', config='smolvla', checkpoint=str(checkpoint),
                    state_dim=20, action_dim=12, cameras=2, horizon=10, scene_seed_reset=True,
                    bf16_autocast=True, load_seconds=time.monotonic()-started,
                    source_sha256=file_hash(__file__), checkpoint_sha256=file_hash(checkpoint/'model.safetensors'),
                    normalization_sha256={p.name: file_hash(p) for p in sorted(checkpoint.glob('policy_*'))},
                    camera_mapping={'camera1': 'front', 'camera2': 'wrist'},
                    tokenizer_max_length=policy.config.tokenizer_max_length)

    class Handler(BaseHTTPRequestHandler):
        def send(self, data):
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(json.dumps(metadata).encode())

        def do_POST(self):
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 8_000_000:
                    raise ValueError('Invalid packet size')
                content = self.rfile.read(size)
                if self.path == '/reset':
                    seed = json.loads(content)['seed']
                    reset_policy(policy, seed)
                    current.update(seed=seed, call=0)
                    audit.write(json.dumps({'time': time.time(), 'reset_seed': seed})+'\n')
                    self.send(json.dumps({'seed': seed}).encode())
                    return
                if 'seed' not in current:
                    raise RuntimeError('Reset the policy before inference')
                sample = unpack(content)
                tick = time.monotonic()
                batch = preprocessor(make_batch(sample))
                tokens = batch[OBS_LANGUAGE_TOKENS].detach().cpu().numpy()
                mask = batch[OBS_LANGUAGE_ATTENTION_MASK].detach().cpu().numpy()
                current['call'] += 1
                audit.write(json.dumps({'time': time.time(), **current,
                    'prompt': str(sample['prompt'].item()), 'token_shape': list(tokens.shape),
                    'token_count': int(mask.sum()),
                    'token_sha256': hashlib.sha256(tokens.tobytes()).hexdigest()})+'\n')
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    actions = postprocessor(policy.predict_action_chunk(batch))
                action = actions[0].float().cpu().numpy()
                if action.shape != (10, 12) or not np.isfinite(action).all():
                    raise ValueError(f'Invalid policy action chunk {action.shape}')
                self.send(pack(actions=action, inference_seconds=time.monotonic()-tick))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.send_error(500, str(exc))

        def log_message(self, *args):
            pass

    print(json.dumps({'ready': True, **metadata}), flush=True)
    HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
