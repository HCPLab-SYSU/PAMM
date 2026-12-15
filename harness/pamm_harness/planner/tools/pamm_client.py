"""Serialized policy and observation clients."""
from __future__ import annotations

import io
import json
import threading
import urllib.request

import numpy as np


def request(url, payload=None, timeout=600):
    req = urllib.request.Request(url, data=payload, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def pack(**values):
    stream = io.BytesIO()
    np.savez(stream, **values)
    return stream.getvalue()


def unpack(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
        return {k: arrays[k].copy() for k in arrays.files}


class PolicyClient:
    def __init__(self, url, timeout=600):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.lock = threading.RLock()

    def metadata(self):
        data = json.loads(request(self.url, timeout=self.timeout))
        if (data.get("state_dim"), data.get("action_dim"), data.get("cameras")) != (20, 12, 2):
            raise ValueError("Policy contract requires state=20, action=12, cameras=2")
        if not isinstance(data.get("horizon"), int) or data["horizon"] < 1:
            raise ValueError("Invalid policy horizon")
        return data

    def reset(self, seed):
        with self.lock:
            result = json.loads(request(self.url + "/reset", json.dumps({"seed": seed}).encode(), self.timeout))
            if result.get("seed") != seed:
                raise RuntimeError("Policy seed reset was not acknowledged")
            return result

    def act(self, observation, instruction):
        with self.lock:
            sample = {"observation/image": observation["image"],
                      "observation/wrist_image": observation["wrist_image"],
                      "observation/state": observation["state"], "prompt": np.array(instruction)}
            for key in ("observation/image", "observation/wrist_image"):
                if sample[key].shape != (224, 224, 3) or sample[key].dtype != np.uint8:
                    raise ValueError("Expected uint8 224x224 RGB")
            if sample["observation/state"].shape != (20,):
                raise ValueError("Expected 20D proprioception")
            result = unpack(request(self.url, pack(**sample), self.timeout))
            actions = result["actions"]
            if actions.ndim != 2 or actions.shape[1] != 12 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("Policy must return finite Hx12 actions")
            return actions.astype(np.float32), float(result.get("inference_seconds", 0))


class EnvironmentClient:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.episode_id = None

    def health(self):
        return json.loads(request(self.url + "/health", timeout=30))

    def observe(self):
        result = unpack(request(self.url + "/observe", timeout=120))
        self.episode_id = str(result["episode_id"].item())
        return result

    def step(self, actions, version, command_id):
        return unpack(request(self.url + "/step", pack(actions=actions, version=np.array(version),
                                                        episode_id=np.array(self.episode_id),
                                                        command_id=np.array(command_id))))

    def terminate(self, reason):
        return json.loads(request(self.url + "/terminate", json.dumps({"reason": reason}).encode()))

    def finalize(self):
        return json.loads(request(self.url + "/finalize", b"{}", timeout=1800))
