#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lerobot.analysis.failure_miner import load_behavior_log


def _parse_cluster_ids(spec: str) -> set[int]:
    return {int(tok.strip()) for tok in spec.split(",") if tok.strip()}


def main():
    parser = argparse.ArgumentParser(description="Extract a cluster-conditioned training dataset from behavior logs.")
    parser.add_argument("--behavior-log", type=Path, required=True, help="Behavior log (.npz/.parquet).")
    parser.add_argument("--cluster-assignments", type=Path, required=True, help="failure_cluster_assignments.npz file.")
    parser.add_argument("--cluster-ids", type=str, required=True, help="Comma-separated cluster ids, e.g. 0,3,5.")
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/research/failure_mining/cluster_dataset.npz"), help="Output NPZ path."
    )
    args = parser.parse_args()

    selected_ids = _parse_cluster_ids(args.cluster_ids)
    assign = np.load(args.cluster_assignments)
    sample_indices = assign["sample_indices"].astype(np.int32)
    labels = assign["cluster_labels"].astype(np.int32)
    keep = np.array([l in selected_ids for l in labels], dtype=np.bool_)
    selected_indices = sample_indices[keep]

    data = load_behavior_log(args.behavior_log)
    obs = np.asarray(data["obs"], dtype=np.float32)[selected_indices]
    act = np.asarray(data["act"], dtype=np.float32)[selected_indices]
    stage = np.asarray(data.get("stage_id", np.zeros(len(data["obs"]), dtype=np.int32)), dtype=np.float32)[
        selected_indices
    ]
    stage = stage.reshape(-1, 1)
    selected_labels = labels[keep].reshape(-1, 1).astype(np.float32)
    weights = np.ones((len(selected_indices),), dtype=np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs=obs,
        stage=stage,
        act=act,
        cluster_id=selected_labels,
        sample_weight=weights,
        source_index=selected_indices.astype(np.int32),
    )
    print(
        f"Saved cluster dataset with {len(obs)} transitions from clusters {sorted(selected_ids)} "
        f"to {args.out}"
    )


if __name__ == "__main__":
    main()
