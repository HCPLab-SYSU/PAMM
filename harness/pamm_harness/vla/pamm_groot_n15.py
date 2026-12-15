"""GR00T N1.5 MIX adapter with checkpoint-owned training metadata."""
from __future__ import annotations
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
from pamm_harness.planner.tools.pamm_client import pack, unpack




def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def raw_observation(sample):
    state = np.asarray(sample['observation/state'], dtype=np.float32)
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError('Expected finite 20D state')
    result = {'state.pamm_native': state[None],
              'annotation.human.task_description': np.array([str(sample['prompt'].item())])}
    for dst, src in [('front', 'image'), ('wrist', 'wrist_image')]:
        image = sample['observation/'+src]
        if image.shape != (224, 224, 3) or image.dtype != np.uint8:
            raise ValueError('Expected uint8 RGB 224x224')
        result['video.'+dst] = image[None]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    import torch
    from transformers import PreTrainedModel
    from gr00t.model.gr00t_n1 import GR00T_N1_5
    from gr00t.model.transforms import DefaultDataCollator
    from gr00t.data.schema import DatasetMetadata
    from pamm_harness.vla.pamm_n15 import PAMMConfig, decode_native

    started = time.monotonic()
    checkpoint = Path(args.checkpoint)
    run = checkpoint.parent
    protocol = json.loads((run/'protocol.json').read_text())
    if Path(protocol['source_data']).name != 'MIX' or protocol['horizon'] != 16:
        raise ValueError('Expected MIX training metadata and horizon 16')
    meta_path = run/'experiment_cfg/metadata.json'
    stats_path = run/'pamm-native-stats.json'
    dataset_metadata = DatasetMetadata.model_validate(json.loads(meta_path.read_text())['new_embodiment'])
    stats = json.loads(stats_path.read_text())
    transforms = PAMMConfig().transform()
    transforms.set_metadata(dataset_metadata)
    transforms.eval()
    policy, loading = PreTrainedModel.from_pretrained.__func__(
        GR00T_N1_5, str(checkpoint), local_model_path=str(checkpoint),
        torch_dtype=torch.float32, output_loading_info=True, local_files_only=True)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Checkpoint loading mismatch: {loading}')
    policy = policy.to('cuda').eval()
    collator = DefaultDataCollator()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audit = (out/'policy_audit.jsonl').open('a', buffering=1)
    current = {}
    metadata = dict(protocol='pamm-bc-policy/2', config='groot_n15_mix', checkpoint=str(checkpoint),
        model_version='GR00T-N1.5', state_dim=20, action_dim=12, cameras=2, horizon=16,
        scene_seed_reset=True, bf16_autocast=True, load_seconds=time.monotonic()-started,
        source_sha256=file_hash(__file__),
        checkpoint_sha256={p.name:file_hash(p) for p in sorted(checkpoint.glob('*.safetensors'))},
        normalization_sha256={str(p):file_hash(p) for p in (meta_path, stats_path)},
        normalization='checkpoint MIX continuous min_max; binary native +/-1',
        camera_mapping={'video.front':'observation/image','video.wrist':'observation/wrist_image'})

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
                body = self.rfile.read(size)
                if self.path == '/reset':
                    seed = json.loads(body)['seed']
                    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                        raise ValueError('Expected uint32 seed')
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    current.update(seed=seed, call=0)
                    audit.write(json.dumps(dict(time=time.time(), reset_seed=seed))+'\n')
                    self.send(json.dumps(dict(seed=seed)).encode())
                    return
                if 'seed' not in current:
                    raise RuntimeError('Reset before inference')
                sample = unpack(body)
                tick = time.monotonic()
                batch = collator([transforms(raw_observation(sample))])
                tokens = batch['eagle_input_ids'].detach().cpu().numpy()
                mask = batch['eagle_attention_mask'].detach().cpu().numpy()
                if tuple(batch['state'].shape) != (1, 1, 64) or int(batch['state_mask'].sum()) != 20:
                    raise ValueError('State transform differs from training contract')
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    pred = policy.get_action(batch)['action_pred'][0].float().cpu().numpy()
                action = decode_native(pred, stats)
                if action.shape != (16, 12) or not np.isfinite(action).all():
                    raise ValueError(f'Invalid action shape/value: {action.shape}')
                current['call'] += 1
                audit.write(json.dumps(dict(time=time.time(), **current,
                    prompt=str(sample['prompt'].item()), token_shape=list(tokens.shape),
                    token_count=int(mask.sum()), token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest()))+'\n')
                self.send(pack(actions=action, inference_seconds=time.monotonic()-tick))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.send_error(500, str(exc))

        def log_message(self, *args):
            pass

    (out/'groot_policy_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(dict(ready=True, **metadata)), flush=True)
    HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
