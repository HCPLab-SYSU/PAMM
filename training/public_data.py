"""Prepare numeric training tables and index the original LeRobot v3 camera streams."""
import argparse
import bisect
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq

from preference_labels import canonical_record

NAMES = dict(F="functional", C="categorical", G="greedy", S="safety")
CAMERAS = {"franka": ("image", "wrist_image"),
           "g1d": ("observation.images.color_0", "observation.images.color_2")}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_frame(path, seconds, fps):
    import av
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        video.seek(max(0, int(seconds / stream.time_base)), stream=stream)
        for frame in video.decode(stream):
            if frame.time is None:
                continue
            if abs(frame.time - seconds) <= 0.51 / fps:
                return frame.to_ndarray(format="rgb24")
            if frame.time > seconds + 0.51 / fps:
                break
    raise ValueError(f"Missing frame at {seconds:.3f}s in {path}")


class PublicWindows:
    def __init__(self, root, horizon, indices=None):
        self.root = Path(root)
        self.index = json.loads((self.root / "public.json").read_text())
        self.rows = self.index["episodes"]
        self.horizon = horizon
        self.indices = indices
        self.starts = np.cumsum([0] + [r["length"] if indices is not None else
                                      max(0, r["length"] - horizon + 1) for r in self.rows])

    def __len__(self):
        return len(self.indices) if self.indices is not None else int(self.starts[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = int(self.indices[index]) if self.indices is not None else index
        episode = bisect.bisect_right(self.starts, position) - 1
        row = self.rows[episode]
        start = position - int(self.starts[episode])
        if start + self.horizon > row["length"]:
            raise ValueError("Action window crosses the episode boundary")
        if getattr(self, "_episode", None) != episode:
            table = pq.read_table(self.root / row["table"])
            self._columns = {name: np.asarray(table[name].to_pylist()) for name in table.column_names}
            self._episode = episode
        cols = self._columns
        actions = cols["actions"][start:start + self.horizon].astype(np.float32)
        if "train_mask" in cols and not np.all(cols["train_mask"][start:start + self.horizon] == 1):
            raise ValueError("Masked action in training window")
        robot, fps = self.index["robot"], self.index["fps"]
        sample = dict(state=cols["state"][start].astype(np.float32), actions=actions, prompt=row["prompt"])
        if not np.isfinite(sample["state"]).all() or not np.isfinite(actions).all():
            raise ValueError("Nonfinite state or action in training window")
        keys = ("image", "wrist_image") if robot == "franka" else ("color_0", "color_2")
        for key, (path, offset) in zip(keys, row["videos"], strict=True):
            sample[key] = read_frame(Path(self.index["source"]) / path, offset + start / fps, fps)
        return sample


def prepare(source, dest, robot, preference, limit):
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or source.name != NAMES[preference]:
        raise ValueError("Select the matching LeRobot v3 preference directory")
    annotations, = (source / "meta").glob("*_episodes.jsonl")
    records = {r["episode_index"]: r for r in map(json.loads, annotations.read_text().splitlines())}
    rows = [r for p in sorted((source / "meta/episodes").glob("*/*.parquet"))
            for r in pq.read_table(p).to_pylist()]
    rows.sort(key=lambda r: r["episode_index"])
    if limit is not None:
        if limit < 1:
            raise ValueError("Episode count must be positive")
        rows = rows[:limit]
    if dest.exists() or not rows:
        raise ValueError("Expected a new output directory and at least one episode")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".preparing-"))
    try:
        (stage / "meta").mkdir()
        (stage / "data").mkdir()
        episodes, public, labels, tasks = [], [], [], {}
        for i, row in enumerate(rows):
            record = canonical_record(records[i])
            if i != row["episode_index"] or record["target_preference"] != preference:
                raise ValueError(f"Unexpected episode identity at {i}")
            if "preference" in record and record["preference"] != NAMES[preference]:
                raise ValueError(f"Unexpected preference name at {i}")
            path = info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
            fields = ["state","actions","train_mask"] if robot == "franka" else ["observation.state","action"]
            table = pq.read_table(source / path, filters=[("episode_index","=",i)], columns=["frame_index", *fields])
            if table["frame_index"].to_pylist() != list(range(row["length"])):
                raise ValueError(f"Frame index mismatch in episode {i}")
            table = table.select(fields)
            if robot == "g1d":
                table = table.rename_columns(["state","actions"])
            relative = f"data/episode_{i:06d}.parquet"
            pq.write_table(table, stage / relative)
            videos = []
            for key in CAMERAS[robot]:
                base = "videos/" + key
                video = info["video_path"].format(video_key=key, chunk_index=row[base+"/chunk_index"],
                                                  file_index=row[base+"/file_index"])
                if not (source / video).is_file():
                    raise FileNotFoundError(source / video)
                videos.append((video, row[base+"/from_timestamp"]))
            prompt, = row["tasks"]
            tasks.setdefault(prompt, len(tasks))
            entry = dict(episode_index=i, length=len(table), tasks=[prompt])
            episodes.append(entry)
            public.append(dict(**entry, table=relative, videos=videos, prompt=prompt))
            labels.append(record)
        for name, entries in [("episodes", episodes), ("pamm_episodes", labels),
                              ("tasks", [dict(task_index=i,task=p) for p,i in tasks.items()])]:
            (stage / "meta" / (name + ".jsonl")).write_text("".join(json.dumps(e)+"\n" for e in entries))
        write_json(stage / "meta/info.json", dict(total_frames=sum(r["length"] for r in rows), total_episodes=len(rows),
                   data_path="data/episode_{episode_index:06d}.parquet", chunks_size=1000, fps=info["fps"]))
        write_json(stage / "public.json", dict(episodes=public,source=str(source),fps=info["fps"],robot=robot))
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=CAMERAS)
    parser.add_argument("preference", choices=NAMES)
    parser.add_argument("source", type=Path, help="Downloaded preference directory")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    prepare(args.source.resolve(),args.destination.resolve(),args.robot,args.preference,args.episodes)
