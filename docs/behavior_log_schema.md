# Behavior Log Schema

`behavior_log.npz` stores per-step rollout diagnostics for flywheel analysis.

## Core fields

- `obs`: state observation at step `t`, shape `(N, D_obs)`
- `act`: backward-compatible alias of `final_action`
- `base_action`: base-policy output before residual correction, `(N, D_act)`
- `residual_action`: residual correction term, `(N, D_act)`
- `final_action`: action sent to env after safety filter, `(N, D_act)`
- `reward`: scalar reward, `(N,)`
- `done`: episode termination flag at step, `(N,)`
- `stage_id`: stage identifier, `(N,)`
- `episode_id`: rollout episode id, `(N,)`
- `task_name`: task label (push/drawer/sequential/pour), `(N,)`
- `step_idx`: step index within episode, `(N,)`

## Policy diagnostics

- `uncertainty`: MC-dropout uncertainty estimate
- `gate_uncertainty`: uncertainty gate value `g_u`
- `gate_switch`: switch-point gate value `g_sw`
- `residual_on`: boolean indicating residual gate active

## Safety diagnostics

- `action_clipped`: whether action was modified by safety filter
- `clip_count`: number of clipping reasons applied on this step

## Failure metadata

- `success`: success status at step
- `failure_reason`: string failure hint (if available)
- `cluster_id`: optional post-hoc cluster id (`-1` means unassigned)

## Parquet mode

If saved as parquet:

- tabular fields are written to `<name>.parquet`
- high-dimensional arrays are written to sidecar `<name>.arrays.npz`
