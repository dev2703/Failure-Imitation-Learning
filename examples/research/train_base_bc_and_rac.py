#!/usr/bin/env python
"""Train base BC policy and residual recovery/correction policy in tandem.

Phase 1: Train base BC policy pi_bc(s) on expert demos.
Phase 2: Freeze (or lightly finetune) pi_bc and train residual pi_rac(s),
         with action a = clip(pi_bc(s) + alpha * pi_rac(s), -1, 1).

RAC loss is weighted toward "hard" samples where BC error is high.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MLPPolicy(nn.Module):
    def __init__(self, in_dim: int = 4, out_dim: int = 4, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainResult:
    bc_final_loss: float
    rac_final_loss: float


def make_loader(obs: np.ndarray, act: np.ndarray, batch_size: int) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(obs), torch.from_numpy(act))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)


def train(
    data_path: Path,
    out_dir: Path,
    bc_steps: int = 3000,
    rac_steps: int = 2000,
    batch_size: int = 256,
    lr: float = 1e-3,
    alpha: float = 0.35,
    hard_quantile: float = 0.7,
) -> TrainResult:
    raw = np.load(data_path)
    obs = raw["obs"].astype(np.float32)
    act = raw["act"].astype(np.float32)

    loader = make_loader(obs, act, batch_size)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    bc = MLPPolicy().to(device)
    rac = MLPPolicy().to(device)
    opt_bc = torch.optim.Adam(bc.parameters(), lr=lr)
    opt_rac = torch.optim.Adam(rac.parameters(), lr=lr)
    mse = nn.MSELoss(reduction="none")

    # -------- Phase 1: Base BC --------
    bc.train()
    it = iter(loader)
    bc_final = 0.0
    for step in range(bc_steps):
        try:
            o, a = next(it)
        except StopIteration:
            it = iter(loader)
            o, a = next(it)
        o, a = o.to(device), a.to(device)
        pred = bc(o)
        loss = mse(pred, a).mean()
        opt_bc.zero_grad()
        loss.backward()
        opt_bc.step()
        bc_final = float(loss.item())
        if step % 250 == 0:
            print(f"[BC] step={step:05d} loss={bc_final:.6f}")

    # -------- Phase 2: RAC residual --------
    # Freeze BC by default to isolate correction behavior.
    for p in bc.parameters():
        p.requires_grad = False
    bc.eval()
    rac.train()

    it = iter(loader)
    rac_final = 0.0
    for step in range(rac_steps):
        try:
            o, a = next(it)
        except StopIteration:
            it = iter(loader)
            o, a = next(it)
        o, a = o.to(device), a.to(device)

        with torch.no_grad():
            bc_a = bc(o)
            bc_err = mse(bc_a, a).mean(dim=1)

        threshold = torch.quantile(bc_err.detach(), hard_quantile)
        hard_mask = (bc_err >= threshold).float().unsqueeze(1)

        residual = rac(o)
        final = torch.clamp(bc_a + alpha * residual, -1.0, 1.0)
        per_dim = mse(final, a)
        weighted = per_dim * (1.0 + 2.0 * hard_mask)
        loss = weighted.mean()

        opt_rac.zero_grad()
        loss.backward()
        opt_rac.step()
        rac_final = float(loss.item())
        if step % 250 == 0:
            print(f"[RAC] step={step:05d} loss={rac_final:.6f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "bc_state_dict": bc.state_dict(),
            "rac_state_dict": rac.state_dict(),
            "alpha": alpha,
            "obs_dim": 4,
            "act_dim": 4,
        },
        out_dir / "bc_rac_policy.pt",
    )
    print(f"Saved policy checkpoint to: {out_dir / 'bc_rac_policy.pt'}")
    return TrainResult(bc_final_loss=bc_final, rac_final_loss=rac_final)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("outputs/research/pour_proxy_demos.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/research/pour_proxy_policy"))
    parser.add_argument("--bc-steps", type=int, default=3000)
    parser.add_argument("--rac-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--hard-quantile", type=float, default=0.7)
    args = parser.parse_args()
    result = train(
        data_path=args.data,
        out_dir=args.out_dir,
        bc_steps=args.bc_steps,
        rac_steps=args.rac_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        alpha=args.alpha,
        hard_quantile=args.hard_quantile,
    )
    print(result)


if __name__ == "__main__":
    main()
