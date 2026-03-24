#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from shutil import which
from pathlib import Path

import numpy as np

from lerobot.analysis.failure_miner import load_behavior_log


def _resolve_exec(name: str) -> str:
    workspace_local = Path.cwd() / ".venv" / "bin" / name
    if workspace_local.exists():
        return str(workspace_local)
    hit = which(name)
    if hit:
        return hit
    local = Path(sys.executable).resolve().parent / name
    if local.exists():
        return str(local)
    return name


def _run_command(cmd: list[str], cwd: Path) -> str:
    resolved = [cmd[0], *cmd[1:]]
    resolved[0] = _resolve_exec(resolved[0])
    proc = subprocess.run(resolved, cwd=cwd, check=False, capture_output=True, text=True)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(resolved)}):\n{output}")
    return output


def _parse_metrics(output: str, suite: str) -> dict[str, float]:
    if suite == "mujoco_benchmark":
        metrics = {}
        for key in ["push_success_rate", "drawer_success_rate", "sequential_success_rate"]:
            m = re.search(rf"{key}=([0-9]*\.?[0-9]+)", output)
            metrics[key] = float(m.group(1)) if m else 0.0
        metrics["overall_success_rate"] = (
            metrics["push_success_rate"] + metrics["drawer_success_rate"] + metrics["sequential_success_rate"]
        ) / 3.0
        for extra_key in ["recovery_rate", "robustness_score"]:
            m = re.search(rf"{extra_key}=([0-9]*\.?[0-9]+)", output)
            metrics[extra_key] = float(m.group(1)) if m else 0.0
        return metrics
    m = re.search(r"success_rate=([0-9]*\.?[0-9]+)", output)
    return {"overall_success_rate": float(m.group(1)) if m else 0.0}


def _build_eval_cmd(
    policy_path: Path,
    suite: str,
    episodes: int,
    action_noise_std: float,
    sensor_noise_std: float,
    state_randomization_level: str,
    object_offset_scale: float,
    base_degrade_scale: float,
    mid_episode_disturbance_prob: float = 0.0,
    mid_episode_disturbance_mag: float = 0.3,
) -> list[str]:
    if suite == "mujoco_benchmark":
        cmd = [
            "lerobot-benchmark-bcrac-mujoco",
            "--policy-path",
            str(policy_path),
            "--episodes",
            str(episodes),
            "--max-steps",
            "250",
        ]
        if action_noise_std > 0.0:
            cmd.extend(["--action-noise-std", str(action_noise_std)])
        if sensor_noise_std > 0.0:
            cmd.extend(["--sensor-noise-std", str(sensor_noise_std)])
        if state_randomization_level != "none":
            cmd.extend(["--state-randomization-level", state_randomization_level])
        if object_offset_scale != 0.0:
            cmd.extend(["--object-offset-scale", str(object_offset_scale)])
        if base_degrade_scale > 0.0:
            cmd.extend(["--base-degrade-scale", str(base_degrade_scale)])
        if mid_episode_disturbance_prob > 0.0:
            cmd.extend(["--mid-episode-disturbance-prob", str(mid_episode_disturbance_prob)])
            cmd.extend(["--mid-episode-disturbance-mag", str(mid_episode_disturbance_mag)])
        return cmd
    cmd = [
        "lerobot-eval-bcrac",
        "--policy-path",
        str(policy_path),
        "--episodes",
        str(episodes),
    ]
    if action_noise_std > 0.0:
        cmd.extend(["--action-noise-std", str(action_noise_std)])
    return cmd


def _parse_cluster_ids(spec: str | None) -> set[int]:
    if spec is None:
        return set()
    return {int(x.strip()) for x in spec.split(",") if x.strip()}


def _resolve_cluster_metadata_path(assignments_path: Path, explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        return explicit_path
    return assignments_path.parent / "cluster_metadata.json"


def _normalize(v: np.ndarray) -> np.ndarray:
    if len(v) == 0:
        return v
    lo = float(v.min())
    hi = float(v.max())
    if hi - lo < 1e-8:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def _select_hardest_clusters(cluster_metadata_path: Path, k: int) -> set[int]:
    if not cluster_metadata_path.exists():
        raise FileNotFoundError(f"Cluster metadata not found at {cluster_metadata_path}")
    payload = json.loads(cluster_metadata_path.read_text(encoding="utf-8"))
    clusters = payload.get("clusters", [])
    if not clusters:
        return set()
    ids = np.asarray([int(c["cluster_id"]) for c in clusters], dtype=np.int32)
    reward = np.asarray([float(c.get("mean_reward", 0.0)) for c in clusters], dtype=np.float32)
    dist = np.asarray([float(c.get("mean_terminal_distance", 0.0)) for c in clusters], dtype=np.float32)
    unc = np.asarray([float(c.get("mean_uncertainty", 0.0)) for c in clusters], dtype=np.float32)
    # Higher score => harder cluster.
    score = 0.5 * (1.0 - _normalize(reward)) + 0.3 * _normalize(dist) + 0.2 * _normalize(unc)
    order = np.argsort(-score)
    keep = order[: max(1, min(int(k), len(order)))]
    return {int(ids[i]) for i in keep}


def _resolve_cluster_source_log(
    assignments_path: Path,
    provided_source_log: Path | None,
) -> Path:
    if provided_source_log is not None:
        return provided_source_log
    summary_path = assignments_path.parent / "failure_cluster_summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        lp = payload.get("log_path")
        if lp:
            return Path(lp)
    raise FileNotFoundError(
        "Could not infer cluster source behavior log. Pass --cluster-source-log explicitly."
    )


def _cluster_episode_sets(
    source_behavior_log: Path,
    assignments_path: Path,
    cluster_ids: set[int],
) -> dict[int, np.ndarray]:
    source = load_behavior_log(source_behavior_log)
    source_episode_id = np.asarray(source["episode_id"], dtype=np.int32)
    assign = np.load(assignments_path)
    sample_indices = assign["sample_indices"].astype(np.int32)
    cluster_labels = assign["cluster_labels"].astype(np.int32)
    n_source = len(source_episode_id)
    in_range = (sample_indices >= 0) & (sample_indices < n_source)
    sample_indices = sample_indices[in_range]
    cluster_labels = cluster_labels[in_range]

    out: dict[int, np.ndarray] = {}
    for cluster_id in sorted(cluster_ids):
        idx = sample_indices[cluster_labels == cluster_id]
        out[cluster_id] = np.unique(source_episode_id[idx])
    return out


def _episode_success_by_cluster(
    behavior_log: Path,
    cluster_episode_sets: dict[int, np.ndarray],
    assignments_path: Path,
) -> dict[str, float]:
    data = load_behavior_log(behavior_log)
    episode_id = np.asarray(data["episode_id"], dtype=np.int32)
    success = np.asarray(data.get("success", np.zeros(len(episode_id), dtype=np.bool_)), dtype=np.bool_)
    task_name = np.asarray(data.get("task_name", np.asarray(["unknown"] * len(episode_id), dtype=object))).astype(str)

    out: dict[str, float] = {}
    _ = assignments_path  # retained for backward API clarity.
    for cluster_id, cluster_eps in sorted(cluster_episode_sets.items(), key=lambda x: x[0]):
        if len(cluster_eps) == 0:
            continue
        # Episode success = success on any terminal step within episode.
        ep_success = []
        matched_eps: list[int] = []
        for ep in cluster_eps:
            mask = episode_id == ep
            if not np.any(mask):
                continue
            matched_eps.append(int(ep))
            ep_success.append(bool(success[mask].max()))
        if not matched_eps:
            out[f"cluster_{cluster_id}"] = 0.0
            continue
        matched_eps_arr = np.asarray(matched_eps, dtype=np.int32)
        for task in np.unique(task_name[np.isin(episode_id, matched_eps_arr)]):
            task_mask = np.isin(episode_id, matched_eps_arr) & (task_name == task)
            task_eps = np.unique(episode_id[task_mask])
            if len(task_eps) == 0:
                continue
            vals = []
            for ep in task_eps:
                vals.append(bool(success[episode_id == ep].max()))
            out[f"{task}_cluster_{cluster_id}"] = float(np.mean(vals))
        out[f"cluster_{cluster_id}"] = float(np.mean(ep_success))
    return out


def main():
    parser = argparse.ArgumentParser(description="Before/after evaluation harness for BCRAC flywheel finetuning.")
    parser.add_argument("--before-policy", type=Path, required=True)
    parser.add_argument("--after-policy", type=Path, required=True)
    parser.add_argument("--suite", choices=["mujoco_benchmark", "pour_proxy"], default="mujoco_benchmark")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--action-noise-std", type=float, default=0.0)
    parser.add_argument("--sensor-noise-std", type=float, default=0.0)
    parser.add_argument("--state-randomization-level", choices=["none", "medium", "aggressive"], default="none")
    parser.add_argument("--object-offset-scale", type=float, default=0.0)
    parser.add_argument("--base-degrade-scale", type=float, default=0.0)
    parser.add_argument("--mid-episode-disturbance-prob", type=float, default=0.0)
    parser.add_argument("--mid-episode-disturbance-mag", type=float, default=0.3)
    parser.add_argument("--cluster-ids", type=str, default=None)
    parser.add_argument("--cluster-assignments", type=Path, default=None)
    parser.add_argument("--cluster-metadata", type=Path, default=None)
    parser.add_argument("--cluster-selection", choices=["explicit", "hardest"], default="explicit")
    parser.add_argument("--hardest-k-clusters", type=int, default=2)
    parser.add_argument("--cluster-source-log", type=Path, default=None)
    parser.add_argument("--behavior-log", type=Path, default=None)
    parser.add_argument("--before-behavior-log", type=Path, default=None)
    parser.add_argument("--after-behavior-log", type=Path, default=None)
    parser.add_argument("--run-finetune-cmd", type=str, default=None)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/research/failure_mining/flywheel_eval_comparison.json")
    )
    args = parser.parse_args()

    cwd = Path.cwd()
    explicit_cluster_ids = _parse_cluster_ids(args.cluster_ids)
    cluster_ids: set[int] = set(explicit_cluster_ids)
    if args.cluster_selection == "hardest":
        if args.cluster_assignments is None:
            raise ValueError("--cluster-assignments is required when --cluster-selection=hardest")
        meta_path = _resolve_cluster_metadata_path(args.cluster_assignments, args.cluster_metadata)
        cluster_ids = _select_hardest_clusters(meta_path, args.hardest_k_clusters)
    needs_behavior_logs = bool(cluster_ids and args.cluster_assignments is not None)
    if args.behavior_log is not None:
        before_behavior_log = args.before_behavior_log or args.behavior_log.with_name(
            f"{args.behavior_log.stem}_before{args.behavior_log.suffix}"
        )
        after_behavior_log = args.after_behavior_log or args.behavior_log.with_name(
            f"{args.behavior_log.stem}_after{args.behavior_log.suffix}"
        )
    else:
        before_behavior_log = args.before_behavior_log
        after_behavior_log = args.after_behavior_log
    tmp_dir = None
    if needs_behavior_logs and (before_behavior_log is None or after_behavior_log is None):
        tmp_dir = Path(tempfile.mkdtemp(prefix="flywheel_eval_logs_"))
        before_behavior_log = tmp_dir / "before_behavior.npz"
        after_behavior_log = tmp_dir / "after_behavior.npz"

    before_cmd = _build_eval_cmd(
        args.before_policy,
        args.suite,
        args.episodes,
        args.action_noise_std,
        args.sensor_noise_std,
        args.state_randomization_level,
        args.object_offset_scale,
        args.base_degrade_scale,
        args.mid_episode_disturbance_prob,
        args.mid_episode_disturbance_mag,
    )
    if before_behavior_log is not None:
        before_cmd.extend(["--behavior-log", str(before_behavior_log)])
    print(f"Running pre-finetune eval: {' '.join(before_cmd)}")
    before_out = _run_command(before_cmd, cwd)
    before_metrics = _parse_metrics(before_out, args.suite)

    if args.run_finetune_cmd is not None:
        finetune_cmd = shlex.split(args.run_finetune_cmd)
        print(f"Running finetune command: {' '.join(finetune_cmd)}")
        _run_command(finetune_cmd, cwd)

    after_cmd = _build_eval_cmd(
        args.after_policy,
        args.suite,
        args.episodes,
        args.action_noise_std,
        args.sensor_noise_std,
        args.state_randomization_level,
        args.object_offset_scale,
        args.base_degrade_scale,
        args.mid_episode_disturbance_prob,
        args.mid_episode_disturbance_mag,
    )
    if after_behavior_log is not None:
        after_cmd.extend(["--behavior-log", str(after_behavior_log)])
    print(f"Running post-finetune eval: {' '.join(after_cmd)}")
    after_out = _run_command(after_cmd, cwd)
    after_metrics = _parse_metrics(after_out, args.suite)

    delta = {k: float(after_metrics.get(k, 0.0) - before_metrics.get(k, 0.0)) for k in after_metrics.keys()}
    cluster_pre: dict[str, float] = {}
    cluster_post: dict[str, float] = {}
    cluster_delta: dict[str, float] = {}
    if needs_behavior_logs and before_behavior_log is not None and after_behavior_log is not None:
        cluster_source_log = _resolve_cluster_source_log(args.cluster_assignments, args.cluster_source_log)
        cluster_episode_sets = _cluster_episode_sets(cluster_source_log, args.cluster_assignments, cluster_ids)
        cluster_pre = _episode_success_by_cluster(before_behavior_log, cluster_episode_sets, args.cluster_assignments)
        cluster_post = _episode_success_by_cluster(after_behavior_log, cluster_episode_sets, args.cluster_assignments)
        all_keys = sorted(set(cluster_pre.keys()) | set(cluster_post.keys()))
        cluster_delta = {k: float(cluster_post.get(k, 0.0) - cluster_pre.get(k, 0.0)) for k in all_keys}

    result = {
        "suite": args.suite,
        "episodes": args.episodes,
        "before_policy": str(args.before_policy),
        "after_policy": str(args.after_policy),
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "delta": delta,
        "before_raw_output": before_out,
        "after_raw_output": after_out,
        "cluster_ids": sorted(cluster_ids),
        "cluster_selection": args.cluster_selection,
        "hardest_k_clusters": int(args.hardest_k_clusters),
        "explicit_cluster_ids": sorted(explicit_cluster_ids),
        "stress_profile": {
            "state_randomization_level": args.state_randomization_level,
            "object_offset_scale": float(args.object_offset_scale),
            "action_noise_std": float(args.action_noise_std),
            "sensor_noise_std": float(args.sensor_noise_std),
            "base_degrade_scale": float(args.base_degrade_scale),
        },
        "cluster_pre_metrics": cluster_pre,
        "cluster_post_metrics": cluster_post,
        "cluster_delta": cluster_delta,
        "before_behavior_log": str(before_behavior_log) if before_behavior_log is not None else None,
        "after_behavior_log": str(after_behavior_log) if after_behavior_log is not None else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved before/after comparison to {args.output}")
    print(f"Delta overall_success_rate={delta.get('overall_success_rate', 0.0):+.4f}")


if __name__ == "__main__":
    main()
