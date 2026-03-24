#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.bcrac.configuration_bcrac import BCRACConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import get_device_from_parameters
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


def _compute_minmax_stats(
    obs: np.ndarray, stage: np.ndarray | None, act: np.ndarray
) -> dict[str, dict[str, torch.Tensor]]:
    obs_t = torch.from_numpy(obs)
    stage_t = torch.from_numpy(stage) if stage is not None else None
    act_t = torch.from_numpy(act)
    stats = {
        OBS_STATE: {"min": obs_t.min(0).values, "max": obs_t.max(0).values},
        ACTION: {"min": act_t.min(0).values, "max": act_t.max(0).values},
    }
    if stage_t is not None:
        stats[OBS_ENV_STATE] = {"min": stage_t.min(0).values, "max": stage_t.max(0).values}
    return stats


def main():
    parser = argparse.ArgumentParser(description="Train BCRAC policy on pour_proxy demos.")
    parser.add_argument("--data", type=Path, default=Path("outputs/research/pour_proxy_demos.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/train/pour_proxy_bcrac"))
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--hard-quantile", type=float, default=0.7)
    parser.add_argument("--use-joint-training", action="store_true")
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    raw = np.load(args.data)
    obs = raw["obs"].astype(np.float32)
    stage = raw["stage"].astype(np.float32) if "stage" in raw else None
    act = raw["act"].astype(np.float32)
    stats = _compute_minmax_stats(obs, stage, act)

    cfg = BCRACConfig(
        device=args.device,
        alpha=args.alpha,
        hard_quantile=args.hard_quantile,
        use_joint_training=args.use_joint_training,
        input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(obs.shape[1],))},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(act.shape[1],))},
    )
    if stage is not None:
        cfg.input_features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(stage.shape[1],))
    from lerobot.policies.bcrac.modeling_bcrac import BCRACPolicy

    policy = BCRACPolicy(cfg)
    policy.to(cfg.device)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    if stage is not None:
        ds = TensorDataset(torch.from_numpy(obs), torch.from_numpy(stage), torch.from_numpy(act))
    else:
        ds = TensorDataset(torch.from_numpy(obs), torch.from_numpy(act))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    iterator = iter(loader)

    for step in range(args.steps):
        try:
            batch_items = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_items = next(iterator)

        if stage is not None:
            batch_obs, batch_stage, batch_act = batch_items
        else:
            batch_obs, batch_act = batch_items
            batch_stage = None

        device = get_device_from_parameters(policy)
        batch = {
            OBS_STATE: batch_obs.to(device),
            ACTION: batch_act.to(device),
        }
        if batch_stage is not None:
            batch[OBS_ENV_STATE] = batch_stage.to(device)
        loss, logs = policy.forward(batch, reduction="mean")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(f"step={step:05d} loss={loss.item():.6f} bc={logs['bc_mse']:.6f} rac={logs['rac_mse']:.6f}")

    args.output.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.output)
    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    pre.save_pretrained(args.output)
    post.save_pretrained(args.output)
    print(f"Saved trained bcrac policy to {args.output}")


if __name__ == "__main__":
    main()
