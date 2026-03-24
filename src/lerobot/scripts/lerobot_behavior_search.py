#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lerobot.analysis.episode_index import (
    build_episode_index,
    nearest_episodes,
    query_episode_index,
)
from lerobot.analysis.failure_miner import load_behavior_log


def _str2bool(v: str) -> bool:
    return v.lower() in {"1", "true", "yes", "y"}


def main():
    parser = argparse.ArgumentParser(description="Search and retrieve failure episodes from behavior logs.")
    parser.add_argument("--behavior-log", type=Path, required=True)
    parser.add_argument("--episode-index", type=Path, default=None)
    parser.add_argument("--cluster-assignments", type=Path, default=None)
    parser.add_argument("--cluster-metadata", type=Path, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--success", type=str, default=None, help="true/false")
    parser.add_argument("--cluster-id", type=int, default=None)
    parser.add_argument("--high-uncertainty", action="store_true")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dump-matching-episodes", type=Path, default=None)
    parser.add_argument("--similar-to-episode-id", type=int, default=None)
    parser.add_argument("--similar-k", type=int, default=5)
    args = parser.parse_args()

    index_path = args.episode_index or args.behavior_log.with_name(f"{args.behavior_log.stem}_episode_index.npz")
    if not index_path.exists():
        build_episode_index(
            behavior_log=args.behavior_log,
            out_path=index_path,
            assignments=args.cluster_assignments,
            cluster_metadata=args.cluster_metadata,
        )
    idx_raw = np.load(index_path, allow_pickle=True)
    index = {k: idx_raw[k] for k in idx_raw.files}

    success_filter = _str2bool(args.success) if args.success is not None else None
    rows = query_episode_index(
        index,
        task=args.task,
        success=success_filter,
        cluster_id=args.cluster_id,
        high_uncertainty=args.high_uncertainty,
        text=args.text,
    )
    if len(rows) == 0:
        print("No matching episodes found.")
    else:
        order = rows[np.argsort(-index["max_uncertainty"][rows])]
        order = order[: args.top_k]
        print(f"Top {len(order)} matching episodes:")
        for i in order:
            print(
                f"episode={int(index['episode_id'][i])} task={index['task_name'][i]} "
                f"success={bool(index['success'][i])} cluster={int(index['dominant_cluster_id'][i])} "
                f"max_u={float(index['max_uncertainty'][i]):.5f} min_r={float(index['min_reward'][i]):.4f} "
                f"label={index['text_label'][i]}"
            )

    if args.similar_to_episode_id is not None:
        near = nearest_episodes(index, args.similar_to_episode_id, k=args.similar_k)
        print(f"Nearest episodes to {args.similar_to_episode_id}:")
        for eid, sim in near:
            print(f"episode={eid} cosine_sim={sim:.4f}")

    if args.dump_matching_episodes is not None and len(rows) > 0:
        data = load_behavior_log(args.behavior_log)
        ep = np.asarray(data["episode_id"], dtype=np.int32)
        selected_ids = set(index["episode_id"][rows].astype(np.int32).tolist())
        m = np.asarray([int(e) in selected_ids for e in ep], dtype=np.bool_)
        out = {k: np.asarray(v)[m] for k, v in data.items()}
        args.dump_matching_episodes.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.dump_matching_episodes, **out)
        print(f"Saved matching episodes to {args.dump_matching_episodes}")


if __name__ == "__main__":
    main()
