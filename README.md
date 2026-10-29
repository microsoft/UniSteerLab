# UniSteerLab

A research framework for reinforcement learning with vision-language-action
(VLA) models, including UniSteer and noise-space learning methods.

This source snapshot is based on RoboRL `dev` at
`74eb0ec440bad85e6cf0e770c70289782d4d42e9`. It contains the real-robot
training and inference implementations available in that branch. It does
not include model weights, datasets, internal job submissions, experiment
logs, or source-repository Git history. Standalone LIBERO/RoboTwin
integration is not included in this snapshot.

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

`pyproject.toml` and `uv.lock` describe the active OpenPI environment.
`requirements.txt` is the upstream legacy environment, not an equivalent
installation path. GPU training, hardware drivers, model access, and
platform-specific dependencies must be configured separately.

## Configure your environment

The files in `config/` and `scripts/` are research examples. Before running:

1. Replace `/path/to/` locations with your own dataset, checkpoint, and
   output paths. Some launch scripts require these through environment
   variables and fail explicitly if they are missing.
2. Obtain compatible base models and datasets under their own licenses.
3. Configure your hardware, observations, normalization statistics, and
   task instructions.
4. If using W&B, authenticate with `wandb login` or set `WANDB_API_KEY`
   in the runtime environment. No API key belongs in YAML or Git.
5. Cloud upload examples use `https://storage.example.invalid/checkpoints`.
   Set the relevant storage variables to your own endpoint, or use local
   transfer. Never place SAS tokens in scripts or configuration files.

See the method-specific instructions:

- [Action AWR](docs/ACTION_AWR_REAL_ROBOT.md)
- [NSL-PPO](docs/NSL_PPO_REAL_ROBOT.md)
- [NSL-SAC](docs/NSL_SAC_REAL_ROBOT.md)

For example, after preparing a compatible configuration and checkpoint:

```bash
uv run python -m src.tool.inference_server \
  --config config/online_unisteer_openpi_pi05_sparse_template.yaml \
  --checkpoint /path/to/your/policy.pt
```

This is not a turnkey hardware configuration. Validate your configuration
before connecting a robot.

## Checkpoint reload security

Inference binds to `127.0.0.1` by default. Keep all research services on
trusted, access-controlled networks; the remaining training, action, and
rollout interfaces are not a general authenticated public API.

To enable `/load_checkpoint` and `/load_dsrl_actor_checkpoint`, set the
same strong `INFERENCE_ADMIN_TOKEN` on inference and training processes.
These endpoints require `Authorization: Bearer <token>`; they return 503
when no token is configured and 401 for a missing or incorrect token.
SFT, DSRL/NSL, and AWR reload clients send this header automatically.
Keep tokens out of commands committed to Git. Use a protected transport
such as an SSH tunnel or authenticated TLS proxy for cross-machine use.

Local checkpoint loading remains available. Remote downloads require an
explicit HTTPS container/directory allowlist, for example:

```bash
export INFERENCE_CHECKPOINT_URL_PREFIXES="https://YOUR_ACCOUNT.blob.core.windows.net/YOUR_CONTAINER/checkpoints"
```

Set `INFER_SAS_TOKEN` in the environment only if the approved storage
requires it. Signed URLs are redacted from transfer logs and are not
returned in checkpoint failure responses.

Inference loads actor and base-policy checkpoints with PyTorch's
`weights_only=True`. Do not bypass this restriction for a legacy
checkpoint: use a compatible tensor/primitive checkpoint produced by a
trusted training process. DSRL/NSL reloads export an actor-only checkpoint,
excluding replay buffers and optimizer state; full trainer checkpoints
remain separate for local training resume. AWR already exports actor-only
checkpoints. Restricted loading reduces arbitrary-pickle execution risk,
but does not make untrusted weights safe or eliminate resource exhaustion.

## Physical safety

Only run physical experiments in a controlled environment with a competent
operator, enabled hardware protections, and immediate emergency-stop
access. Model-controlled exploration is not unattended operation. Task
resets, success judgments, and abnormal stopping may require a human.
Freezing a VLA does not guarantee safe motions.

## Release status

Keep the Microsoft repository private until RC&ET approval. The repository
must still undergo GitHub CodeQL, dependency and credential scanning, and
the release's licensing review. This local cleanup does not establish
compliance approval or revoke any credential previously committed upstream.

Third-party models, libraries, and data retain their own licenses.

## Validation

```bash
uv run pytest -q tests/test_checkpoint_security.py tests/test_restricted_checkpoints.py
uv run pytest -q tests/test_dsrl_fixed_point_inverse.py
```

The security regression tests exercise the production reload handlers without
constructing a GPU model, and verify restricted PyTorch checkpoint loading.
The fixed-point inverse test additionally imports the full LeRobot model stack.
