# Historical V4-V8 policy.pt archive

These are policy snapshots from earlier baseline iterations (V4 - V8),
kept for audit, rollback comparison, and SHA256 cross-checking.

**Do not point `configs/g1.yaml` at these without re-verifying obs/action
dimensions — older versions may not be 96D LeggedDeploy-compatible.**

Use SHA256 to identify a file's actual identity (filenames are not reliable;
`policy_v7_backup.pt` was once overwritten with V8 content during prior work).

The current active baseline (V9-LD-StandBase) lives at
`policy/g1/policy.pt` (sha256 6e194635...).

`training_env_yamls_v6_v7_v8/` is the env.yaml snapshots from those training runs.
