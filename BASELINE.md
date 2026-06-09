# G1 V9-LD-StandBase baseline · Python deploy chain

> **V10 active baseline follow-up (2026-06-09):** The active unified dual-chain
> baseline is `v10-standbase-2026-06-09`; `v9-ld-standbase-2026-06-05` is the rollback
> baseline. Active `policy/g1/policy.pt` is V10 sha256 `8a37a1a2...`; V9 rollback is
> `policy/g1/policy_v9_ld_standbase_frozen_20260608.pt` sha256 `6e194635...`.
> Active `configs/g1.yaml` uses `history_length: 5`, producing a 480D per-term
> FEATURE-MAJOR observation. This documentation update was committed after the freeze;
> the published V10 tag remains immutable. V9-specific statements below apply only
> when replaying the rollback baseline.

This repo is the **Python LeggedDeploy** part of a 3-repo G1 baseline pinned at tag
`v9-ld-standbase-2026-06-05`. It hosts the V9 active TorchScript policy, the deploy
runtime, and the V8 frozen backup for rollback.

## Companion repos (all pinned at the same tag)

| Repo | Role | URL |
|---|---|---|
| g1-baseline-mujoco | MuJoCo sim2sim runtime (假硬件) | git@github.com:sortbot/g1-baseline-mujoco.git |
| g1-baseline-deploy-python | Python deploy + V9 policy.pt (this repo) | git@github.com:sortbot/g1-baseline-deploy-python.git |
| g1-baseline-train | IsaacLab training task + V9 artifacts | git@github.com:sortbot/g1-baseline-train.git |

## What's V9-baseline-critical in this repo

| Path | Why it matters |
|---|---|
| `policy/g1/policy.pt` | **Active V9 policy**, TorchScript, sha256 `6e1946359f9fa3cba5d08de2cf9c8b693eec14fdd1262e1e933ad03927f62e2f`. 96D → 29D. |
| `policy/g1/policy_v9_ld_standbase_candidate.pt` | Identical copy of active policy.pt with explicit name (for audit trail). |
| `policy/g1/policy_v8_frozen_before_v9_20260605_194310.pt` | V8 rollback backup, sha256 `0296ee49866505619ca20f564d2c89bce9f26a08f9a54acf68b584dd511c8f5c`. |
| `configs/g1.yaml` | G1 deploy config: `num_obs=96`, `num_actions=29`, `action_scale=0.25`, `history_length=1`, `default_joint_pos=[...]` (stand init). |
| `deploy.py` | Main runtime — observation assembly (96D), action scaling, history buffer, PD control, DDS publish. |
| `convert_policy.py`, `convert_policy_v2.py` | Utility scripts used during V4-V8 iteration (kept for reference). |

## Single-shot setup + run

```bash
# Pre-flight
ls /dev/input/js0 && echo "[OK] joystick ready"
sha256sum policy/g1/policy.pt  # should be 6e194635...

# Terminal A — MuJoCo runtime (from g1-baseline-mujoco at same tag)
cd /path/to/g1-baseline-mujoco/simulate
./build/unitree_mujoco config.yaml

# Terminal B — Python deploy (this repo)
conda activate leggedlab_deploy
python deploy.py --net lo --config_path configs/g1.yaml
```

## 单次试验流程 (V9 验证或回归测试)

| 步 | 操作 | 终端/位置 | 期望 |
|---|---|---|---|
| 1 | 手柄按 **start** | Terminal B 已启 | 机器人到 default pose |
| 2 | MuJoCo 窗口按 **8** 慢放弹性带 | Terminal A 窗口 | 脚接近地面 |
| 3 | 脚刚触地稳住 | — | 不要急着 release |
| 4 | 手柄按 **A** | — | V9 接管 |
| 5 | MuJoCo 窗口按 **9** soft release | Terminal A 窗口 | 弹性带彻底解除 |
| 6 | 命令零（不动摇杆） | — | 观察 20 秒 |
| 7 | 手柄按 **select** | — | damping，程序退出 |

## Rollback to V8

```bash
cp policy/g1/policy_v8_frozen_before_v9_20260605_194310.pt policy/g1/policy.pt
sha256sum policy/g1/policy.pt   # 应回到 0296ee49...
```

## Verified

2026-06-05: G1 stands + walks in MuJoCo sim2sim under V9 policy via this Python
LeggedDeploy chain. User confirmed by direct observation.

## Critical rules

- **NEVER run alongside C++ `g1_ctrl`** — they both write to the DDS motor-cmd topic;
  the resulting race conditions will destroy the robot.
- `configs/g1.yaml` `num_obs=96` MUST match policy input dim (TorchScript jit dim check
  available via the policy_v9_ld_standbase_candidate.pt SHA).
- `policy/g1/archive/` (separate commit) holds historical V4-V8 policy.pt snapshots —
  do **not** point `configs/g1.yaml` at archived ones without re-verifying obs dim.

## Training-side counterpart

The exact `velocity_env_cfg_v9_ld.py` + PPO config + final `model_49999.pt` checkpoint
that produced this `policy.pt` live in `g1-baseline-train/baseline_artifacts/v9_ld_standbase/`.
