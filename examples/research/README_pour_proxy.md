# Base-case pick-and-pour proxy (BC + RAC)

This workflow gives you a practical baseline for custom policy experimentation:

1. Build a two-stage MuJoCo manipulation proxy task:
   - `coffee-pull-v3` (pick/pull mug)
   - `coffee-push-v3` (move mug to machine, pour proxy)
2. Collect expert demonstrations.
3. Train base behavior cloning (BC).
4. Train a post-BC residual recovery-and-correction (RAC) policy in tandem.
5. Evaluate with realtime rendering.

## Install

From repo root:

```bash
python -m venv .venv
./.venv/bin/python -m pip install -U pip
./.venv/bin/python -m pip install -e ".[metaworld]"
./.venv/bin/python -m pip install mujoco opencv-python
```

## 1) Collect demonstrations

```bash
./.venv/bin/python examples/research/collect_pour_proxy_demos.py \
  --episodes 200 \
  --max-steps 500 \
  --out outputs/research/pour_proxy_demos.npz
```

## 2) Train base BC + RAC

```bash
./.venv/bin/python examples/research/train_base_bc_and_rac.py \
  --data outputs/research/pour_proxy_demos.npz \
  --out-dir outputs/research/pour_proxy_policy \
  --bc-steps 4000 \
  --rac-steps 3000 \
  --batch-size 256 \
  --lr 1e-3 \
  --alpha 0.35 \
  --hard-quantile 0.7
```

## 3) Realtime rollout

```bash
./.venv/bin/python examples/research/eval_bc_rac_realtime.py \
  --model outputs/research/pour_proxy_policy/bc_rac_policy.pt \
  --episodes 10 \
  --realtime
```

Press `q` in the render window to stop.

## Notes

- This is a *base-case* proxy for pick-and-pour behavior, not fluid simulation yet.
- For true liquid dynamics, migrate to a custom MuJoCo XML + particle/fluid approximation.
- The RAC stage emphasizes high-error samples and learns residual corrections over BC.
