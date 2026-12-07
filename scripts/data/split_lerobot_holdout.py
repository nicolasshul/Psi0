#!/usr/bin/env python
"""Split a LeRobot v2.x dataset into train and holdout copies.

Episodes are renumbered from 0 in each copy, and parquet episode_index/index
columns, meta/episodes.jsonl, meta/episodes_stats.jsonl and meta/info.json
are rewritten to match. Videos are symlinked by default (use --copy-videos to copy).
Dataset-level stats files (stats*.json) are NOT copied: recompute them on the
train split, then copy the train stats into the holdout split.

Example:
  python split_lerobot_holdout.py \
      --src  $PSI_HOME/data/sonic/lerobot/handshake-with-coinft-clean \
      --train-dst   $PSI_HOME/data/sonic/lerobot/handshake-train-clean \
      --holdout-dst $PSI_HOME/data/sonic/lerobot/handshake-holdout-clean \
      --num-holdout 4 --seed 0
  # or pick episodes yourself: --holdout-episodes 3 13 26 34
"""
import argparse
import json
import os
import random
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REGENERATED = {"info.json", "episodes.jsonl", "episodes_stats.jsonl"}


def load_jsonl(path):
    if not path.exists():
        return None
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def set_col(table, name, values):
    i = table.schema.get_field_index(name)
    if i < 0:
        return table
    field = table.schema.field(i)
    return table.set_column(i, field, pa.array(values, type=field.type))


def make_subset(src, dst, eps, info, copy_videos):
    chunks_size = info.get("chunks_size", 1000)
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]

    if dst.exists():
        raise SystemExit(f"{dst} already exists; remove it or pick another name")
    (dst / "meta").mkdir(parents=True)

    episodes = {e["episode_index"]: e for e in load_jsonl(src / "meta/episodes.jsonl")}
    ep_stats = load_jsonl(src / "meta/episodes_stats.jsonl")
    ep_stts = {e["episode_index"]: e for e in ep_stats} if ep_stats else None

    new_eps, new_stats, g = [], [], 0
    for new_i, old_i in enumerate(eps):
        oc, nc = old_i // chunks_size, new_i // chunks_size

        sp = src / info["data_path"].format(episode_chunk=oc, episode_index=old_i)
        dp = dst / info["data_path"].format(episode_chunk=nc, episode_index=new_i)
        dp.parent.mkdir(parents=True, exist_ok=True)
        t = pq.read_table(sp)
        n = t.num_rows
        t = set_col(t, "episode_index", [new_i] * n)
        t = set_col(t, "index", list(range(g, g + n)))
        pq.write_table(t, dp)
        g += n

        for vk in video_keys:
            fmt = dict(episode_chunk=oc, episode_index=old_i, video_key=vk)
            sv = src / info["video_path"].format(**fmt)
            dv = dst / info["video_path"].format(episode_chunk=nc, episode_index=new_i, video_key=vk)
            dv.parent.mkdir(parents=True, exist_ok=True)
            if copy_videos:
                shutil.copy2(sv, dv)
            else:
                os.symlink(sv.resolve(), dv)

        e = dict(episodes[old_i]); e["episode_index"] = new_i; new_eps.append(e)
        if ep_stats:
            s = dict(ep_stats[old_i]); s["episode_index"] = new_i; new_stats.append(s)

    write_jsonl(dst / "meta/episodes.jsonl", new_eps)
    if ep_stats:
        write_jsonl(dst / "meta/episodes_stats.jsonl", new_stats)

    # copy any other meta files (tasks.jsonl, modality.json, ...) except dataset-level stats
    for f in (src / "meta").iterdir():
        if f.is_file() and f.name not in REGENERATED and not f.name.startswith("stats"):
            shutil.copy2(f, dst / "meta" / f.name)

    new_info = dict(info)
    new_info["total_episodes"] = len(eps)
    new_info["total_frames"] = g
    new_info["total_videos"] = len(eps) * len(video_keys)
    new_info["total_chunks"] = (len(eps) - 1) // chunks_size + 1 if eps else 0
    new_info["splits"] = {"train": f"0:{len(eps)}"}
    with open(dst / "meta/info.json", "w") as f:
        json.dump(new_info, f, indent=4)

    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--train-dst", required=True, type=Path)
    ap.add_argument("--holdout-dst", required=True, type=Path)
    ap.add_argument("--num-holdout", type=int, default=4)
    ap.add_argument("--holdout-episodes", type=int, nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy-videos", action="store_true")
    a = ap.parse_args()

    info = json.load(open(a.src / "meta/info.json"))
    ver = str(info.get("codebase_version", ""))
    if not ver.startswith("v2"):
        raise SystemExit(f"Expected a LeRobot v2.x dataset, got codebase_version={ver!r}")

    all_eps = sorted(e["episode_index"] for e in load_jsonl(a.src / "meta/episodes.jsonl"))
    if a.holdout_episodes:
        hold = sorted(a.holdout_episodes)
        missing = set(hold) - set(all_eps)
        if missing:
            raise SystemExit(f"Unknown episode indices: {sorted(missing)}")
    else:
        hold = sorted(random.Random(a.seed).sample(all_eps, a.num_holdout))
    train = [e for e in all_eps if e not in set(hold)]

    tf = make_subset(a.src, a.train_dst, train, info, a.copy_videos)
    hf = make_subset(a.src, a.holdout_dst, hold, info, a.copy_videos)

    mapping = {"holdout_original_episodes": hold, "train_original_episodes": train}
    for d in (a.train_dst, a.holdout_dst):
        with open(d / "meta/split_source.json", "w") as f:
            json.dump({"source": str(a.src.resolve()), **mapping}, f, indent=2)

    print(f"Train:   {len(train)} episodes, {tf} frames -> {a.train_dst}")
    print(f"Holdout: {len(hold)} episodes, {hf} frames -> {a.holdout_dst}")
    print(f"Held-out original episode indices: {hold}")


if __name__ == "__main__":
    main()
