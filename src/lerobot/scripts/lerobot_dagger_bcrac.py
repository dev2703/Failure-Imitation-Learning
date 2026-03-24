#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

from lerobot.envs.pour_proxy import PourProxyEnv
from lerobot.policies.bcrac.configuration_bcrac import BCRACConfig
from lerobot.policies.bcrac.modeling_bcrac import BCRACPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


def _compute_beta(round_id: int, total_rounds: int) -> float:
    if total_rounds <= 1:
        return 0.0
    frac = round_id / float(total_rounds - 1)
    return max(0.0, 1.0 - frac)


def _as_dataset(obs, stage, act):
    return TensorDataset(
        torch.from_numpy(np.asarray(obs, dtype=np.float32)),
        torch.from_numpy(np.asarray(stage, dtype=np.float32)),
        torch.from_numpy(np.asarray(act, dtype=np.float32)),
    )


def _stats(obs: np.ndarray, stage: np.ndarray, act: np.ndarray) -> dict[str, dict[str, torch.Tensor]]:
    obs_t = torch.from_numpy(obs)
    stage_t = torch.from_numpy(stage)
    act_t = torch.from_numpy(act)
    return {
        OBS_STATE: {"min": obs_t.min(0).values, "max": obs_t.max(0).values},
        OBS_ENV_STATE: {"min": stage_t.min(0).values, "max": stage_t.max(0).values},
        ACTION: {"min": act_t.min(0).values, "max": act_t.max(0).values},
    }


def main():
    parser = argparse.ArgumentParser(description="DAgger training loop for BCRAC on pour_proxy.")
    parser.add_argument("--output", type=Path, default=Path("outputs/train/pour_proxy_bcrac_dagger"))
    parser.add_argument("--seed-demos", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--episodes-per-round", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--train-steps-per-round", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--hard-quantile", type=float, default=0.7)
    args = parser.parse_args()

    env = PourProxyEnv()
    obs_buf: list[np.ndarray] = []
    stage_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []

    # --- Initial expert dataset (offline phase) ---
    for _ in trange(args.seed_demos, desc="Seed expert demos"):
        obs, _ = env.reset()
        for _ in range(args.max_steps):
            raw_obs = env._last_raw_obs  # noqa: SLF001 - expert query is intentional
            expert_action = env.expert_policy.get_action(raw_obs).astype(np.float32)
            next_obs, _, done, _, _ = env.step(expert_action)

            obs_buf.append(obs["agent_pos"].astype(np.float32))
            stage_buf.append(obs["stage_id"].astype(np.float32))
            act_buf.append(expert_action)
            obs = next_obs
            if done:
                break

    cfg = BCRACConfig(
        device=args.device,
        alpha=args.alpha,
        hard_quantile=args.hard_quantile,
        use_stage_gating=True,
        use_hierarchical_residual=True,
        use_uncertainty_gate=True,
        use_switch_point_learning=True,
    )
    # Fill feature specs directly (avoids importing PolicyFeature + FeatureType here).
    from lerobot.configs.types import FeatureType, PolicyFeature

    state_dim = int(obs_buf[0].shape[0])
    cfg.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(1,)),
    }
    cfg.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,))}
    policy = BCRACPolicy(cfg).to(cfg.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    # --- DAgger rounds: train -> rollout -> relabel expert ---
    for round_id in range(args.rounds):
        policy.train()
        ds = _as_dataset(obs_buf, stage_buf, act_buf)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
        dl_it = iter(dl)

        for step in range(args.train_steps_per_round):
            try:
                b_obs, b_stage, b_act = next(dl_it)
            except StopIteration:
                dl_it = iter(dl)
                b_obs, b_stage, b_act = next(dl_it)
            batch = {
                OBS_STATE: b_obs.to(cfg.device),
                OBS_ENV_STATE: b_stage.to(cfg.device),
                ACTION: b_act.to(cfg.device),
            }
            loss, _ = policy.forward(batch, reduction="mean")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 300 == 0:
                print(f"round={round_id} step={step} loss={loss.item():.6f}")

        # Rollout with mixed expert/policy actions; relabel visited states with expert action.
        beta = _compute_beta(round_id, args.rounds)
        policy.eval()
        for _ in trange(args.episodes_per_round, desc=f"DAgger rollout round {round_id}"):
            obs, _ = env.reset()
            for _ in range(args.max_steps):
                state = torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0).to(cfg.device)
                stage = torch.from_numpy(obs["stage_id"]).float().unsqueeze(0).to(cfg.device)
                with torch.no_grad():
                    _, _, policy_action, uncertainty, _ = policy._predict_base_and_residual(  # noqa: SLF001
                        {OBS_STATE: state, OBS_ENV_STATE: stage}
                    )
                policy_action_np = policy_action.squeeze(0).cpu().numpy().astype(np.float32)
                unc = float(uncertainty.squeeze(0).item())
                unc_gate = 1.0 if unc >= cfg.uncertainty_threshold else 0.0

                raw_obs = env._last_raw_obs  # noqa: SLF001
                expert_action = env.expert_policy.get_action(raw_obs).astype(np.float32)

                # Offline-to-online correction scheduling:
                # - beta decays across rounds
                # - high uncertainty keeps higher probability of using expert.
                expert_prob = min(1.0, beta + 0.5 * unc_gate)
                if np.random.rand() < expert_prob:
                    exec_action = expert_action
                else:
                    exec_action = policy_action_np

                next_obs, _, done, _, _ = env.step(exec_action)

                # DAgger relabel: store expert labels on visited states.
                obs_buf.append(obs["agent_pos"].astype(np.float32))
                stage_buf.append(obs["stage_id"].astype(np.float32))
                act_buf.append(expert_action)
                obs = next_obs
                if done:
                    break

        print(
            f"round={round_id} beta={beta:.3f} dataset_size={len(obs_buf)} uncertainty_threshold={cfg.uncertainty_threshold}"
        )

    env.close()
    policy.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(args.output)
    stats = _stats(np.asarray(obs_buf), np.asarray(stage_buf), np.asarray(act_buf))
    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    pre.save_pretrained(args.output)
    post.save_pretrained(args.output)
    np.savez_compressed(
        args.output / "dagger_dataset.npz",
        obs=np.asarray(obs_buf, dtype=np.float32),
        stage=np.asarray(stage_buf, dtype=np.float32),
        act=np.asarray(act_buf, dtype=np.float32),
    )
    print(f"Saved DAgger-trained policy to {args.output}")


if __name__ == "__main__":
    main()
