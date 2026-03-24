#!/usr/bin/env python
"""
Data-efficiency sweep: train the full BCRAC model on varying amounts of demo data
(50, 100, 200 episodes) and evaluate each, producing a comparison table + JSON.

Shows that the method can win with less data.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from shutil import which

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.bcrac.configuration_bcrac import BCRACConfig
from lerobot.policies.bcrac.modeling_bcrac import BCRACPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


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


def _collect_demos(episodes_per_task: int, max_steps: int, camera_name: str, out_path: Path) -> Path:
    cmd = [
        _resolve_exec("lerobot-collect-bcrac-mujoco-demos"),
        "--episodes-per-task", str(episodes_per_task),
        "--max-steps", str(max_steps),
        "--camera-name", camera_name,
        "--out", str(out_path),
    ]
    print(f"[data-efficiency] collecting {episodes_per_task} demos/task -> {out_path}")
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Demo collection failed:\n{proc.stdout}\n{proc.stderr}")
    return out_path


def _train(data_path: Path, output_dir: Path, steps: int, batch_size: int, lr: float, device: str) -> Path:
    raw = np.load(data_path)
    obs = raw["obs"].astype(np.float32)
    stage = raw["stage"].astype(np.float32) if "stage" in raw else None
    act = raw["act"].astype(np.float32)
    obs_t = torch.from_numpy(obs)
    act_t = torch.from_numpy(act)
    stats = {
        OBS_STATE: {"min": obs_t.min(0).values, "max": obs_t.max(0).values},
        ACTION: {"min": act_t.min(0).values, "max": act_t.max(0).values},
    }
    if stage is not None:
        stage_t = torch.from_numpy(stage)
        stats[OBS_ENV_STATE] = {"min": stage_t.min(0).values, "max": stage_t.max(0).values}

    cfg = BCRACConfig(
        device=device,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(obs.shape[1],))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(act.shape[1],))},
    )
    if stage is not None:
        cfg.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(stage.shape[1],))

    policy = BCRACPolicy(cfg)
    policy.to(device)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    if stage is not None:
        ds = TensorDataset(torch.from_numpy(obs), torch.from_numpy(stage), torch.from_numpy(act))
    else:
        ds = TensorDataset(torch.from_numpy(obs), torch.from_numpy(act))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    iterator = iter(loader)

    for step in range(steps):
        try:
            batch_items = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_items = next(iterator)
        if stage is not None:
            b_obs, b_stage, b_act = batch_items
        else:
            b_obs, b_act = batch_items
            b_stage = None
        batch = {OBS_STATE: b_obs.to(device), ACTION: b_act.to(device)}
        if b_stage is not None:
            batch[OBS_ENV_STATE] = b_stage.to(device)
        loss, _ = policy.forward(batch, reduction="mean")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            print(f"  step={step:05d} loss={loss.item():.6f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(output_dir)
    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    pre.save_pretrained(output_dir)
    post.save_pretrained(output_dir)
    return output_dir


def _eval(policy_path: Path, episodes: int) -> dict[str, float]:
    cmd = [
        _resolve_exec("lerobot-benchmark-bcrac-mujoco"),
        "--policy-path", str(policy_path),
        "--episodes", str(episodes),
        "--max-steps", "250",
        "--mid-episode-disturbance-prob", "0.1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    metrics: dict[str, float] = {}
    for key in ["push_success_rate", "drawer_success_rate", "sequential_success_rate",
                "recovery_rate", "robustness_score"]:
        m = re.search(rf"{key}=([0-9]*\.?[0-9]+)", output)
        metrics[key] = float(m.group(1)) if m else 0.0
    metrics["overall_success_rate"] = (
        metrics.get("push_success_rate", 0.0)
        + metrics.get("drawer_success_rate", 0.0)
        + metrics.get("sequential_success_rate", 0.0)
    ) / 3.0
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Data-efficiency sweep for BCRAC.")
    parser.add_argument("--workdir", type=Path, default=Path("outputs/research/data_efficiency"))
    parser.add_argument("--demo-counts", type=str, default="50,100,200",
                        help="Comma-separated demo counts per task")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--camera-name", type=str, default="corner2")
    parser.add_argument("--max-steps", type=int, default=250)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    counts = [int(x.strip()) for x in args.demo_counts.split(",")]
    results: dict[str, dict[str, float]] = {}

    for n_demos in counts:
        label = f"{n_demos}_demos"
        print(f"\n{'='*60}")
        print(f"  Data-efficiency: {n_demos} demos/task")
        print(f"{'='*60}")

        demo_path = args.workdir / f"demos_{n_demos}.npz"
        _collect_demos(n_demos, args.max_steps, args.camera_name, demo_path)

        policy_dir = args.workdir / f"policy_{n_demos}"
        _train(demo_path, policy_dir, args.steps, args.batch_size, args.lr, args.device)

        metrics = _eval(policy_dir, args.eval_episodes)
        results[label] = metrics
        print(f"  {label}: success={metrics['overall_success_rate']:.3f} "
              f"robustness={metrics['robustness_score']:.3f} "
              f"recovery={metrics['recovery_rate']:.3f}")

    print(f"\n\n{'='*60}")
    print("  DATA EFFICIENCY RESULTS")
    print(f"{'='*60}\n")
    header = "| Demos/task | Success | Robustness | Recovery Rate |"
    sep =    "|------------|---------|------------|---------------|"
    rows = [header, sep]
    for label, m in results.items():
        s = f"{m.get('overall_success_rate', 0.0):.1%}"
        r = f"{m.get('robustness_score', 0.0):.1%}"
        rec = f"{m.get('recovery_rate', 0.0):.1%}"
        rows.append(f"| {label:<10} | {s:>7} | {r:>10} | {rec:>13} |")
    table = "\n".join(rows)
    print(table)

    out_json = args.workdir / "data_efficiency_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md = args.workdir / "data_efficiency_table.md"
    out_md.write_text(f"# Data Efficiency Results\n\n{table}\n", encoding="utf-8")
    print(f"\nSaved to {out_json} and {out_md}")


if __name__ == "__main__":
    main()
