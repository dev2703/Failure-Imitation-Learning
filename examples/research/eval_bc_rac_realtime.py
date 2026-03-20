#!/usr/bin/env python
"""Evaluate BC + RAC policy with realtime rendering."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from pour_proxy_env import PourProxyEnv
from train_base_bc_and_rac import MLPPolicy


def load_policy(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    bc = MLPPolicy(in_dim=ckpt["obs_dim"], out_dim=ckpt["act_dim"]).to(device)
    rac = MLPPolicy(in_dim=ckpt["obs_dim"], out_dim=ckpt["act_dim"]).to(device)
    bc.load_state_dict(ckpt["bc_state_dict"])
    rac.load_state_dict(ckpt["rac_state_dict"])
    bc.eval()
    rac.eval()
    return bc, rac, float(ckpt["alpha"])


def run(model_path: Path, episodes: int, alpha_override: float | None, realtime: bool):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bc, rac, alpha = load_policy(model_path, device)
    if alpha_override is not None:
        alpha = alpha_override

    env = PourProxyEnv()
    success = 0

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            state = torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0).to(device)
            with torch.no_grad():
                action = torch.clamp(bc(state) + alpha * rac(state), -1.0, 1.0)
            act_np = action.squeeze(0).cpu().numpy().astype(np.float32)
            obs, reward, done, _, info = env.step(act_np)
            ep_reward += reward

            if realtime:
                frame = env.render()
                cv2.imshow("Pour Proxy (BC + RAC)", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    done = True

        success += int(info.get("is_success", False))
        print(f"episode={ep} reward={ep_reward:.2f} success={info.get('is_success', False)}")

    env.close()
    cv2.destroyAllWindows()
    print(f"success_rate={success / max(1, episodes):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/research/pour_proxy_policy/bc_rac_policy.pt"),
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    run(args.model, args.episodes, args.alpha, args.realtime)


if __name__ == "__main__":
    main()
