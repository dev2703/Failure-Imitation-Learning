#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.bcrac.configuration_bcrac import BCRACConfig
from lerobot.policies.bcrac.modeling_bcrac import BCRACPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    raw = np.load(path)
    obs = raw["obs"].astype(np.float32)
    stage = raw["stage"].astype(np.float32) if "stage" in raw else None
    act = raw["act"].astype(np.float32)
    return obs, stage, act


def _repeat(arr: np.ndarray | None, n: int) -> np.ndarray | None:
    if arr is None:
        return None
    return np.repeat(arr, n, axis=0)


def _make_weight(n: int, value: float) -> np.ndarray:
    return np.full((n,), float(value), dtype=np.float32)


def _stats(obs: np.ndarray, stage: np.ndarray | None, act: np.ndarray) -> dict[str, dict[str, torch.Tensor]]:
    stats = {
        OBS_STATE: {
            "min": torch.from_numpy(obs).min(0).values,
            "max": torch.from_numpy(obs).max(0).values,
        },
        ACTION: {
            "min": torch.from_numpy(act).min(0).values,
            "max": torch.from_numpy(act).max(0).values,
        },
    }
    if stage is not None:
        stage_t = torch.from_numpy(stage)
        stats[OBS_ENV_STATE] = {"min": stage_t.min(0).values, "max": stage_t.max(0).values}
    return stats


def main():
    parser = argparse.ArgumentParser(description="Post-BC recovery correction fine-tune for BCRAC.")
    parser.add_argument("--base-data", type=Path, required=True)
    parser.add_argument("--failure-data", type=Path, required=True)
    parser.add_argument("--init-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/research/pour_proxy_policy_recovery"))
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--failure-upweight", type=int, default=4)
    parser.add_argument("--cluster-data", type=Path, default=None)
    parser.add_argument("--cluster-upweight", type=float, default=6.0)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--metadata-out", type=Path, default=None)
    parser.add_argument("--nominal-val-split", type=float, default=0.1)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--nominal-drop-tolerance", type=float, default=0.1)
    parser.add_argument("--lr-backoff-factor", type=float, default=0.5)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_obs, base_stage, base_act = _load_npz(args.base_data)
    fail_obs, fail_stage, fail_act = _load_npz(args.failure_data)
    if fail_obs.shape[0] == 0:
        raise ValueError("Failure dataset is empty. Run eval with --save-failure-data on failing episodes first.")

    rep = max(1, int(args.failure_upweight))
    fail_obs = np.repeat(fail_obs, rep, axis=0)
    fail_stage = _repeat(fail_stage, rep)
    fail_act = np.repeat(fail_act, rep, axis=0)
    base_w = _make_weight(len(base_obs), 1.0)
    fail_w = _make_weight(len(fail_obs), 1.0)

    obs_parts = [base_obs, fail_obs]
    act_parts = [base_act, fail_act]
    weight_parts = [base_w, fail_w]
    stage_parts: list[np.ndarray] = []
    has_stage = base_stage is not None and fail_stage is not None
    if has_stage:
        stage_parts = [base_stage, fail_stage]  # type: ignore[list-item]
    cluster_count = 0
    if args.cluster_data is not None and args.cluster_data.exists():
        cluster_raw = np.load(args.cluster_data)
        cluster_obs = cluster_raw["obs"].astype(np.float32)
        cluster_stage = cluster_raw["stage"].astype(np.float32) if "stage" in cluster_raw else None
        cluster_act = cluster_raw["act"].astype(np.float32)
        if "sample_weight" in cluster_raw:
            cluster_w = cluster_raw["sample_weight"].astype(np.float32) * float(args.cluster_upweight)
        else:
            cluster_w = _make_weight(len(cluster_obs), args.cluster_upweight)
        obs_parts.append(cluster_obs)
        act_parts.append(cluster_act)
        weight_parts.append(cluster_w)
        cluster_count = len(cluster_obs)
        if has_stage and cluster_stage is not None:
            stage_parts.append(cluster_stage)
        elif has_stage and cluster_stage is None:
            raise ValueError("cluster-data must include `stage` when base/failure data include `stage`.")

    obs = np.concatenate(obs_parts, axis=0)
    act = np.concatenate(act_parts, axis=0)
    sample_weight = np.concatenate(weight_parts, axis=0)
    stage = np.concatenate(stage_parts, axis=0) if has_stage else None

    # Hold out nominal-only subset for backoff/early-stop guardrails.
    rng = np.random.default_rng(args.seed)
    base_n = len(base_obs)
    val_count = int(max(1, round(base_n * float(args.nominal_val_split))))
    val_idx = np.sort(rng.choice(base_n, size=val_count, replace=False))
    train_mask = np.ones((base_n,), dtype=np.bool_)
    train_mask[val_idx] = False
    base_train_obs = base_obs[train_mask]
    base_train_act = base_act[train_mask]
    base_train_stage = base_stage[train_mask] if base_stage is not None else None

    policy = BCRACPolicy.from_pretrained(args.init_policy)
    policy.to(args.device)
    policy.train()
    policy.config.device = args.device
    policy.config.use_joint_training = False
    policy.config.freeze_base_for_rac = True
    policy.config.rac_hard_weight = 5.0
    policy.config.hard_quantile = 0.5

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    # Rebuild training arrays with nominal train split (exclude nominal val samples).
    obs_train_parts = [base_train_obs, fail_obs]
    act_train_parts = [base_train_act, fail_act]
    weight_train_parts = [base_w[train_mask], fail_w]
    stage_train_parts: list[np.ndarray] = []
    if has_stage and base_train_stage is not None and fail_stage is not None:
        stage_train_parts = [base_train_stage, fail_stage]
    if args.cluster_data is not None and args.cluster_data.exists():
        obs_train_parts.append(cluster_obs)
        act_train_parts.append(cluster_act)
        weight_train_parts.append(cluster_w)
        if has_stage and cluster_stage is not None:
            stage_train_parts.append(cluster_stage)

    obs_train = np.concatenate(obs_train_parts, axis=0)
    act_train = np.concatenate(act_train_parts, axis=0)
    sample_weight_train = np.concatenate(weight_train_parts, axis=0)
    stage_train = np.concatenate(stage_train_parts, axis=0) if has_stage else None

    if stage_train is not None:
        ds = TensorDataset(
            torch.from_numpy(obs_train),
            torch.from_numpy(stage_train),
            torch.from_numpy(act_train),
            torch.from_numpy(sample_weight_train),
        )
    else:
        ds = TensorDataset(torch.from_numpy(obs_train), torch.from_numpy(act_train), torch.from_numpy(sample_weight_train))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    it = iter(loader)

    val_batch = {
        OBS_STATE: torch.from_numpy(base_obs[val_idx]).to(args.device),
        ACTION: torch.from_numpy(base_act[val_idx]).to(args.device),
    }
    if base_stage is not None:
        val_batch[OBS_ENV_STATE] = torch.from_numpy(base_stage[val_idx]).to(args.device)

    def _nominal_val_loss() -> float:
        was_training = policy.training
        policy.eval()
        with torch.no_grad():
            loss_val, _ = policy.forward(val_batch, reduction="mean")
        if was_training:
            policy.train()
        return float(loss_val.item())

    best_nominal = _nominal_val_loss()
    bad_intervals = 0

    for step in range(args.steps):
        try:
            batch_items = next(it)
        except StopIteration:
            it = iter(loader)
            batch_items = next(it)

        if stage is not None:
            b_obs, b_stage, b_act, b_weight = batch_items
        else:
            b_obs, b_act, b_weight = batch_items
            b_stage = None

        batch = {OBS_STATE: b_obs.to(args.device), ACTION: b_act.to(args.device)}
        if b_stage is not None:
            batch[OBS_ENV_STATE] = b_stage.to(args.device)

        per_sample, logs = policy.forward(batch, reduction="none")
        w = b_weight.to(args.device)
        loss = (per_sample * w).sum() / torch.clamp(w.sum(), min=1e-6)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(f"step={step:05d} loss={loss.item():.6f} bc={logs['bc_mse']:.6f} rac={logs['rac_mse']:.6f}")
        if (step + 1) % max(1, args.validate_every) == 0:
            nominal = _nominal_val_loss()
            if nominal < best_nominal:
                best_nominal = nominal
                bad_intervals = 0
            elif nominal > best_nominal * (1.0 + float(args.nominal_drop_tolerance)):
                bad_intervals += 1
                for g in optimizer.param_groups:
                    g["lr"] = float(g["lr"]) * float(args.lr_backoff_factor)
                print(
                    f"[guardrail] nominal_val={nominal:.6f} worsened beyond tolerance; "
                    f"backing off lr to {optimizer.param_groups[0]['lr']:.6e} (bad={bad_intervals})"
                )
                if bad_intervals >= int(args.early_stop_patience):
                    print("[guardrail] early stop triggered due to nominal degradation.")
                    break

    args.output.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.output)

    cfg = BCRACConfig(
        device=args.device,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(obs.shape[1],))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(act.shape[1],))},
    )
    if stage is not None:
        cfg.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(stage.shape[1],))

    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=_stats(obs_train, stage_train, act_train))
    pre.save_pretrained(args.output)
    post.save_pretrained(args.output)
    print(f"Saved recovery-tuned policy to {args.output}")
    metadata_path = args.metadata_out if args.metadata_out is not None else args.output / "recovery_metadata.json"
    metadata = {
        "base_data": str(args.base_data),
        "failure_data": str(args.failure_data),
        "cluster_data": str(args.cluster_data) if args.cluster_data is not None else None,
        "cluster_samples": cluster_count,
        "failure_upweight": int(args.failure_upweight),
        "cluster_upweight": float(args.cluster_upweight),
        "total_samples": int(len(obs)),
        "train_samples": int(len(obs_train)),
        "nominal_val_samples": int(val_count),
        "best_nominal_val_loss": float(best_nominal),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "validate_every": int(args.validate_every),
        "nominal_drop_tolerance": float(args.nominal_drop_tolerance),
        "lr_backoff_factor": float(args.lr_backoff_factor),
        "early_stop_patience": int(args.early_stop_patience),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved recovery metadata to {metadata_path}")


if __name__ == "__main__":
    main()
