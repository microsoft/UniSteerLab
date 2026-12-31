# UniSteerLab

A research framework for reinforcement learning with vision-language-action
(VLA) models, including UniSteer and noise-space learning methods.

See [Noise Space Learning (NSL)](NSL/README.md) for standalone LIBERO-10,
RoboTwin and real-robot training. NSL has separate Python environments and
is covered by its own [Apache-2.0 license](NSL/LICENSE) and
[third-party notices](NSL/THIRD_PARTY_NOTICES.md).

The original real-robot snapshot is based on RoboRL `dev` at
`74eb0ec440bad85e6cf0e770c70289782d4d42e9`. It contains the real-robot
training and inference implementations available in that branch. It does
not include model weights, datasets, internal job submissions, experiment
logs, or source-repository Git history.

## Setup for the original real-robot snapshot

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

`pyproject.toml` and `uv.lock` describe the supported OpenPI environment.
The obsolete TensorFlow/RLDS `requirements.txt` installation path has been
removed: its pinned dlimp/TensorFlow stack cannot resolve with security-patched
protobuf. That unsupported snapshot remains available in Git history; it is
not an alternative installation path.

The locked environment uses PyTorch 2.13, torchvision 0.28, Pillow 13, and a
fixed LeRobot revision compatible with these security updates. The Linux
PyTorch wheels use CUDA 13.0; check NVIDIA driver compatibility before
deployment. GPU training, hardware drivers, model access, and platform-specific
dependencies must be configured separately.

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

To enable checkpoint load/save management endpoints on all inference and
DSRL/NSL, AWR, and HIL-SERL training services, set the
same strong `INFERENCE_ADMIN_TOKEN` on inference and training processes.
These endpoints require `Authorization: Bearer <token>`; they return 503
when no token is configured and 401 for a missing or incorrect token.
SFT, DSRL/NSL, AWR, and HIL-SERL reload clients send this header automatically.
Keep tokens out of commands committed to Git. Use a protected transport
such as an SSH tunnel or authenticated TLS proxy for cross-machine use.

HTTP local checkpoint reads must be inside `CHECKPOINT_READ_ROOTS`
(absolute directories separated by the platform path separator, `:` on Linux).
Training services also allow reads from their configured `checkpoint_dir`.
Include the inference machine's SCP destination and any base-model checkpoint
directories when configuring these roots. For example:

```bash
export CHECKPOINT_READ_ROOTS="/path/to/checkpoints:/path/to/base-models"
```

HTTP save paths must stay inside the training service's `checkpoint_dir`;
extra read roots do not grant write access. Relative paths use the training
service's checkpoint directory, or the first read root on inference.
HTTP paths do not expand `~`. Checkpoint tags must be 1-128 ASCII letters, digits,
underscores, hyphens or dots, starting with a letter or digit. Traversal and
symlink escapes are rejected, including saves triggered by rollout callbacks.
Explicit command-line/startup checkpoint paths remain deployment-controlled.
Remote downloads require an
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
remain separate. All five RL trainers use restricted loading for full resume,
with NumPy replay arrays/scalars and deques encoded as tensor/primitive-safe
records. Optimizers, replay cursors, counters, and each trainer's existing RNG
state are preserved. Plain tensor/primitive legacy checkpoints still load;
legacy checkpoints containing pickled NumPy objects are rejected and must be
re-exported in a trusted, isolated environment using
`src.utils.checkpoint.save_checkpoint_state`. There is no unsafe-pickle
fallback in the services. AWR already exports actor-only checkpoints.
Restricted loading reduces arbitrary-pickle execution risk,
but does not make untrusted weights safe or eliminate resource exhaustion.

## Rollout and media read boundaries

Set `ROLLOUT_READ_ROOTS` on **each** inference, training (including AWR), and
reward-server process that consumes local rollout/media paths:

```bash
export ROLLOUT_READ_ROOTS="/absolute/path/to/rollouts:/absolute/path/to/reward-media"
```

Use the platform path separator (`:` on Linux). These roots are independent
of `CHECKPOINT_READ_ROOTS` and checkpoint bearer-token authorization; neither
checkpoint settings nor an upload prefix grants rollout read access.
Include the inference machine's collection directories, the training
machine's SCP/shared-storage destinations, and any reward-server media
directories, using paths local to each process. Restart services after
updating their environment. Clients keep the existing JSON fields and lists.

`trajectory_dir`, every model/human trajectory-list entry (including
inference callback metadata), reward `frame_paths`, and `video_path` must
exist inside an allowed root. Relative inputs retain their process-working-
directory meaning and `~` expands to the service user's home. Directory
trees are checked before discovery, upload, reading, or callback scheduling;
escaping traversal, sibling-prefix matches, and escaping descendant symlinks
are rejected with HTTP 400, not silently skipped or replaced with another
input source. Explicit invalid media paths are rejected even alongside
inline frames. Inline-only reward requests do not require local read roots.
Remote inference completion URLs must match the configured upload-prefix
mapping and map to an existing, locally visible directory inside
`ROLLOUT_READ_ROOTS`; arbitrary URLs no longer fall back to callbacks.

Keep allowed directories writable only by trusted rollout producers.
The guards do not provide filesystem isolation against concurrent mutation
by an untrusted local writer, nor do they authenticate rollout endpoints.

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

Check the NSL source distribution without installing training dependencies:

```bash
python3.12 -m unittest discover -s NSL/tests
```

Run each NSL learner's tests separately as described in its guide. For the
original real-robot snapshot, run:

```bash
uv run pytest -q tests/test_checkpoint_security.py tests/test_restricted_checkpoints.py tests/test_training_checkpoint_security.py
uv run pytest -q tests/test_rollout_security.py
uv run pytest -q tests/test_dsrl_fixed_point_inverse.py
```

The security regression tests exercise the production reload handlers without
constructing a GPU model, and verify restricted PyTorch checkpoint loading.
The fixed-point inverse test additionally imports the full LeRobot model stack.
