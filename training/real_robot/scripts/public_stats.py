"""Calculate fixed-lift state and delta-action statistics from prepared G1D episodes."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def summarize(samples):
    values = np.concatenate(samples)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite training values")
    low, high = np.quantile(values, [0.01, 0.99], axis=0)
    minimum, maximum = values.min(axis=0), values.max(axis=0)
    varying = (high - low < 1e-6) & (maximum > minimum)
    return dict(mean=values.mean(axis=0, dtype=np.float64).tolist(),
                std=values.std(axis=0, dtype=np.float64).tolist(),
                q01=np.where(varying, minimum, low).tolist(),
                q99=np.where(varying, maximum, high).tolist())


def prepare(root, preference):
    data = root / "data" / preference
    index = json.loads((data / "public.json").read_text())
    states, actions = [], []
    for row in index["episodes"]:
        table = pq.read_table(data / row["table"])
        state = np.asarray(table["state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        if state.shape != (row["length"],11) or action.shape != (row["length"],10):
            raise ValueError("Expected native G1D observations and fixed-lift actions")
        action[:, :7] -= state[:, :7]
        states.append(state)
        actions.append(action)
    out = root / "assets" / f"pi05_real_fixedlift_{preference}" / "pamm" / f"g1d_{preference}" / "norm_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"norm_stats": {"state":summarize(states), "actions":summarize(actions)}}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("preference", choices=("F","C","G","S"))
    a = p.parse_args()
    prepare(Path(os.environ.get("REAL_ROBOT_PI05_ROOT", Path(__file__).resolve().parents[1])), a.preference)
