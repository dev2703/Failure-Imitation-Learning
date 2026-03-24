#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.analysis.failure_miner import load_behavior_log


def _pca_2d(x: np.ndarray) -> np.ndarray:
    if x.shape[1] <= 2:
        return x[:, :2]
    x_centered = x - x.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(x_centered, full_matrices=False)
    comp = vh[:2].T
    return x_centered @ comp


def _plot_clusters(behavior_log: Path, cluster_assignments: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    data = load_behavior_log(behavior_log)
    obs = np.asarray(data["obs"], dtype=np.float32)
    assign = np.load(cluster_assignments)
    idx = assign["sample_indices"].astype(np.int32)
    labels = assign["cluster_labels"].astype(np.int32)
    points = _pca_2d(obs[idx, : min(obs.shape[1], 32)])
    plt.figure(figsize=(7, 5))
    for c in np.unique(labels):
        m = labels == c
        plt.scatter(points[m, 0], points[m, 1], s=8, alpha=0.7, label=f"cluster_{int(c)}")
    plt.legend(fontsize=7)
    plt.title("Failure Clusters (PCA 2D)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(out_dir / "failure_clusters_pca.png", dpi=150)
    plt.close()


def _plot_success_curve(eval_jsons: list[Path], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    success = []
    for i, p in enumerate(eval_jsons):
        payload = json.loads(p.read_text(encoding="utf-8"))
        metric = payload.get("after_metrics", payload.get("before_metrics", {})).get("overall_success_rate", 0.0)
        success.append((i, float(metric)))
    plt.figure(figsize=(6, 4))
    xs = [x for x, _ in success]
    ys = [y for _, y in success]
    plt.plot(xs, ys, marker="o")
    plt.title("Success over Flywheel Iterations")
    plt.xlabel("Iteration index")
    plt.ylabel("Overall success rate")
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "success_vs_iteration.png", dpi=150)
    plt.close()


def _plot_uncertainty_vs_error(behavior_log: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    data = load_behavior_log(behavior_log)
    u = np.asarray(data.get("uncertainty", np.zeros(len(data["reward"]))), dtype=np.float32)
    r = np.asarray(data.get("reward", np.zeros(len(u))), dtype=np.float32)
    # Reward-derived proxy: lower reward implies higher control error/risk.
    error_proxy = np.maximum(0.0, np.percentile(r, 90) - r)
    plt.figure(figsize=(6, 4))
    plt.scatter(u, error_proxy, s=6, alpha=0.35)
    plt.title("Uncertainty vs Error Proxy")
    plt.xlabel("Uncertainty")
    plt.ylabel("Error proxy (high when reward is low)")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_dir / "uncertainty_vs_error.png", dpi=150)
    plt.close()


def _load_cluster_step_map(cluster_assignments: Path, n_steps: int) -> np.ndarray:
    arr = np.full((n_steps,), -1, dtype=np.int32)
    raw = np.load(cluster_assignments)
    idx = raw["sample_indices"].astype(np.int32)
    lab = raw["cluster_labels"].astype(np.int32)
    mask = (idx >= 0) & (idx < n_steps)
    arr[idx[mask]] = lab[mask]
    return arr


def _plot_residual_activity_by_task_cluster(behavior_log: Path, cluster_assignments: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    data = load_behavior_log(behavior_log)
    task = np.asarray(data.get("task_name", np.asarray(["unknown"] * len(data["reward"]), dtype=object))).astype(str)
    residual_on = np.asarray(data.get("residual_on", np.zeros(len(task), dtype=np.bool_)), dtype=np.bool_)
    cluster = _load_cluster_step_map(cluster_assignments, len(task))
    tasks = sorted(np.unique(task).tolist())
    clusters = sorted([int(c) for c in np.unique(cluster) if c >= 0])
    labels = []
    vals = []
    for t in tasks:
        tm = task == t
        for c in clusters:
            m = tm & (cluster == c)
            if np.any(m):
                labels.append(f"{t}\nc{c}")
                vals.append(float(residual_on[m].mean()))
    if not vals:
        return
    plt.figure(figsize=(max(8, 0.5 * len(vals)), 4))
    plt.bar(np.arange(len(vals)), vals)
    plt.xticks(np.arange(len(vals)), labels, rotation=70, fontsize=8)
    plt.ylabel("Residual active ratio")
    plt.title("Residual Activation by Task/Cluster")
    plt.tight_layout()
    plt.savefig(out_dir / "residual_activity_by_task_cluster.png", dpi=150)
    plt.close()


def _plot_uncertainty_gate_correlation(behavior_log: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    data = load_behavior_log(behavior_log)
    u = np.asarray(data.get("uncertainty", np.zeros(len(data["reward"]))), dtype=np.float32)
    gu = np.asarray(data.get("gate_uncertainty", np.zeros(len(data["reward"]))), dtype=np.float32)
    if len(u) == 0:
        return
    corr = float(np.corrcoef(u, gu)[0, 1]) if len(u) > 1 else 0.0
    plt.figure(figsize=(6, 4))
    plt.scatter(u, gu, s=6, alpha=0.35)
    plt.title(f"Uncertainty vs Gate Activation (corr={corr:.3f})")
    plt.xlabel("Uncertainty")
    plt.ylabel("g_u")
    plt.tight_layout()
    plt.savefig(out_dir / "uncertainty_gate_correlation.png", dpi=150)
    plt.close()


def _plot_residual_magnitude_distribution(behavior_log: Path, cluster_assignments: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    data = load_behavior_log(behavior_log)
    residual = np.asarray(data.get("residual_action", np.empty((0, 0), dtype=np.float32)), dtype=np.float32)
    if residual.size == 0:
        return
    mag = np.linalg.norm(residual, axis=1)
    cluster = _load_cluster_step_map(cluster_assignments, len(mag))
    clusters = sorted([int(c) for c in np.unique(cluster) if c >= 0])
    if not clusters:
        return
    plt.figure(figsize=(7, 4))
    for c in clusters[:8]:
        vals = mag[cluster == c]
        if len(vals) > 0:
            plt.hist(vals, bins=30, alpha=0.35, label=f"cluster_{c}", density=True)
    plt.title("Residual Magnitude Distribution by Cluster")
    plt.xlabel("||residual_action||")
    plt.ylabel("Density")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "residual_magnitude_by_cluster.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate flywheel analysis plots.")
    parser.add_argument("--behavior-log", type=Path, required=True)
    parser.add_argument("--cluster-assignments", type=Path, required=True)
    parser.add_argument("--eval-jsons", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/research/failure_mining/plots"))
    args = parser.parse_args()

    try:
        import matplotlib.pyplot  # noqa: F401
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for lerobot-behavior-plots. Install with "
            "`python -m pip install matplotlib` (or `pip install -e '.[matplotlib-dep]'`)."
        ) from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _plot_clusters(args.behavior_log, args.cluster_assignments, args.out_dir)
    _plot_success_curve(args.eval_jsons, args.out_dir)
    _plot_uncertainty_vs_error(args.behavior_log, args.out_dir)
    _plot_residual_activity_by_task_cluster(args.behavior_log, args.cluster_assignments, args.out_dir)
    _plot_uncertainty_gate_correlation(args.behavior_log, args.out_dir)
    _plot_residual_magnitude_distribution(args.behavior_log, args.cluster_assignments, args.out_dir)
    print(f"Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
