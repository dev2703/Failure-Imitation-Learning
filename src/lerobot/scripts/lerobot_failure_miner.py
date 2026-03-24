#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot.analysis.failure_miner import FailureMinerConfig, mine_failures


def main():
    parser = argparse.ArgumentParser(description="Cluster and summarize failure/near-miss behavior logs.")
    parser.add_argument("--log-path", type=Path, required=True, help="Behavior log (.npz or .parquet).")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs/research/failure_mining"), help="Output summary directory."
    )
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--max-obs-dims", type=int, default=32)
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--uncertainty-quantile", type=float, default=0.75)
    parser.add_argument("--reward-quantile", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=60)
    args = parser.parse_args()

    cfg = FailureMinerConfig(
        n_clusters=args.n_clusters,
        max_obs_dims=args.max_obs_dims,
        min_samples=args.min_samples,
        uncertainty_quantile=args.uncertainty_quantile,
        reward_quantile=args.reward_quantile,
        seed=args.seed,
        max_iter=args.max_iter,
    )
    summary = mine_failures(args.log_path, args.out_dir, cfg)
    print(
        f"Failure mining complete: {summary['n_failure_samples']} samples across "
        f"{summary['n_clusters']} clusters. Output: {args.out_dir}"
    )


if __name__ == "__main__":
    main()
