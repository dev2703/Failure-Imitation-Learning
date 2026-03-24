#!/usr/bin/env python
"""
Ablation study: trains & evaluates five BCRAC variants, producing a comparison table.

| Method       | Success | Robustness | Recovery Rate |
|--------------|---------|------------|---------------|
| BC           |   X     |     X      |       X       |
| PostBC       |   X     |     X      |       X       |
| + Recovery   |   X     |     X      |       X       |
| + Residual   |   X     |     X      |       X       |
| Full model   |   X     |     X      |       X       |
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


VARIANT_DEFS: dict[str, dict] = {
    "BC": {
        "use_stage_gating": False,
        "use_hierarchical_residual": False,
        "use_uncertainty_gate": False,
        "enable_mc_dropout": False,
        "use_switch_point_learning": False,
        "use_temporal_ensemble": False,
        "alpha": 0.0,
    },
    "PostBC": {
        "use_stage_gating": False,
        "use_hierarchical_residual": False,
        "use_uncertainty_gate": False,
        "enable_mc_dropout": False,
        "use_switch_point_learning": False,
        "use_temporal_ensemble": False,
        "alpha": 0.35,
    },
    "+Recovery": {
        "use_stage_gating": False,
        "use_hierarchical_residual": False,
        "use_uncertainty_gate": False,
        "enable_mc_dropout": False,
        "use_switch_point_learning": True,
        "use_temporal_ensemble": False,
        "alpha": 0.35,
    },
    "+Residual": {
        "use_stage_gating": True,
        "use_hierarchical_residual": True,
        "use_uncertainty_gate": True,
        "enable_mc_dropout": True,
        "use_switch_point_learning": False,
        "use_temporal_ensemble": False,
        "alpha": 0.35,
    },
    "Full": {
        "use_stage_gating": True,
        "use_hierarchical_residual": True,
        "use_uncertainty_gate": True,
        "enable_mc_dropout": True,
        "use_switch_point_learning": True,
        "use_temporal_ensemble": False,
        "alpha": 0.35,
    },
}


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


def _train_variant(
    variant_name: str,
    overrides: dict,
    data_path: Path,
    output_dir: Path,
    steps: int,
    batch_size: int,
    lr: float,
    device: str,
) -> Path:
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

    cfg_kwargs: dict = {
        "device": device,
        "input_features": {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(obs.shape[1],))},
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(act.shape[1],))},
    }
    if stage is not None:
        cfg_kwargs["input_features"][OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(stage.shape[1],))
    cfg_kwargs.update(overrides)

    mc_passes = cfg_kwargs.get("mc_dropout_passes", 5)
    if not cfg_kwargs.get("enable_mc_dropout", True):
        cfg_kwargs["mc_dropout_passes"] = 2
    else:
        cfg_kwargs["mc_dropout_passes"] = max(2, mc_passes)

    if not cfg_kwargs.get("use_hierarchical_residual", True):
        cfg_kwargs["num_residual_controllers"] = 1

    cfg = BCRACConfig(**cfg_kwargs)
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
        loss, logs = policy.forward(batch, reduction="mean")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            print(f"  [{variant_name}] step={step:05d} loss={loss.item():.6f}")

    policy_dir = output_dir / variant_name.replace("+", "plus_").replace(" ", "_")
    policy_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(policy_dir)
    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    pre.save_pretrained(policy_dir)
    post.save_pretrained(policy_dir)
    return policy_dir


def _eval_variant(
    policy_path: Path,
    episodes: int,
    mid_episode_disturbance_prob: float,
    mid_episode_disturbance_mag: float,
    action_noise_std: float,
    state_randomization_level: str,
) -> dict[str, float]:
    cmd = [
        _resolve_exec("lerobot-benchmark-bcrac-mujoco"),
        "--policy-path", str(policy_path),
        "--episodes", str(episodes),
        "--max-steps", "250",
        "--mid-episode-disturbance-prob", str(mid_episode_disturbance_prob),
        "--mid-episode-disturbance-mag", str(mid_episode_disturbance_mag),
    ]
    if action_noise_std > 0.0:
        cmd.extend(["--action-noise-std", str(action_noise_std)])
    if state_randomization_level != "none":
        cmd.extend(["--state-randomization-level", state_randomization_level])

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


def _format_table(results: dict[str, dict[str, float]]) -> str:
    header = "| Method       | Success | Robustness | Recovery Rate |"
    sep =    "|--------------|---------|------------|---------------|"
    rows = [header, sep]
    for name, m in results.items():
        s = f"{m.get('overall_success_rate', 0.0):.1%}"
        r = f"{m.get('robustness_score', 0.0):.1%}"
        rec = f"{m.get('recovery_rate', 0.0):.1%}"
        rows.append(f"| {name:<12} | {s:>7} | {r:>10} | {rec:>13} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="BCRAC ablation study: train & eval five model variants.")
    parser.add_argument("--data", type=Path, required=True, help="Path to .npz demo data")
    parser.add_argument("--workdir", type=Path, default=Path("outputs/research/ablation_study"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--action-noise-std", type=float, default=0.05)
    parser.add_argument("--mid-episode-disturbance-prob", type=float, default=0.15)
    parser.add_argument("--mid-episode-disturbance-mag", type=float, default=0.3)
    parser.add_argument("--state-randomization-level", choices=["none", "medium", "aggressive"], default="medium")
    parser.add_argument("--variants", type=str, default=None,
                        help="Comma-separated variant names to run (default: all)")
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    variants = list(VARIANT_DEFS.keys())
    if args.variants:
        variants = [v.strip() for v in args.variants.split(",")]

    results: dict[str, dict[str, float]] = {}
    for variant_name in variants:
        if variant_name not in VARIANT_DEFS:
            print(f"Unknown variant {variant_name}, skipping.")
            continue
        print(f"\n{'='*60}")
        print(f"  Training variant: {variant_name}")
        print(f"{'='*60}")
        overrides = VARIANT_DEFS[variant_name]
        policy_dir = _train_variant(
            variant_name, overrides, args.data, args.workdir,
            args.steps, args.batch_size, args.lr, args.device,
        )
        print(f"  Evaluating variant: {variant_name}")
        metrics = _eval_variant(
            policy_dir,
            args.eval_episodes,
            args.mid_episode_disturbance_prob,
            args.mid_episode_disturbance_mag,
            args.action_noise_std,
            args.state_randomization_level,
        )
        results[variant_name] = metrics
        print(f"  {variant_name}: success={metrics['overall_success_rate']:.3f} "
              f"robustness={metrics['robustness_score']:.3f} "
              f"recovery={metrics['recovery_rate']:.3f}")

    print(f"\n\n{'='*60}")
    print("  ABLATION RESULTS")
    print(f"{'='*60}\n")
    table = _format_table(results)
    print(table)

    out_json = args.workdir / "ablation_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md = args.workdir / "ablation_table.md"
    out_md.write_text(f"# Ablation Study Results\n\n{table}\n", encoding="utf-8")
    print(f"\nSaved results to {out_json} and {out_md}")


if __name__ == "__main__":
    main()
