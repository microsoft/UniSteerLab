"""NSL training over completed robot episodes, independent of robot control."""

from pathlib import Path
import json
import tempfile
import uuid

import numpy as np
import torch

from nsl_robot.contracts import NoiseDataSpec
from nsl_robot.dataset.rollouts import controller_episodes, directories, success as _success
from nsl_robot.initialization import initialize_actor
from nsl_robot.rl.observations import batch_dsrl_observations_to_torch
from nsl_robot.tool.ppo_rollout import observation_digest
from nsl_robot.trainer.AWRTrainer import AWRTrainer
from nsl_robot.trainer.PPOTrainer import PPOTrainer
from nsl_robot.trainer.SACTrainer import SACTrainer


def make_trainer(cfg, resume=None):
    """Create the actor and learner. Resume only from a trusted full checkpoint."""
    torch.manual_seed(cfg.seed)
    name = cfg.dsrl.trainer
    if name == "nsl_awr":
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "actor.pt"
            initialize_actor(cfg, path)
            trainer = AWRTrainer(cfg, actor_checkpoint_path=path, seed=cfg.seed)
    elif name == "nsl_ppo":
        trainer = PPOTrainer(cfg)
    elif name == "nsl_sac":
        trainer = SACTrainer(cfg)
    else:
        raise ValueError(f"Unsupported trainer {name}")
    if resume is not None:
        trainer.load_checkpoint(resume)
    return trainer


def _spec(trainer):
    return NoiseDataSpec(trainer.state_dim, trainer.noise_action_dim, trainer.pixel_shape)


@torch.no_grad()
def collect_decision(trainer, observation, *, deterministic=False):
    """Sample once per chunk. Send this exact noise to the frozen decoder."""
    obs = _spec(trainer).observation(observation)
    # The first SAC collection uses the frozen generator's Gaussian prior.
    if isinstance(trainer, SACTrainer) and trainer.update_step == 0:
        prior = torch.randn(trainer.noise_action_dim, device=trainer.device)
        return dict(
            observation={k: v.copy() for k, v in obs.items()},
            noise_action=_spec(trainer).noise(prior),
        )
    inputs = batch_dsrl_observations_to_torch({k: v[None] for k, v in obs.items()}, trainer.device)
    training = trainer.actor.training
    trainer.actor.eval()
    try:
        noise, log_prob, _ = trainer.actor.sample(inputs, deterministic=deterministic)
    finally:
        trainer.actor.train(training)
    noise = _spec(trainer).noise(noise[0])
    record = dict(observation={k: v.copy() for k, v in obs.items()}, noise_action=noise)
    if isinstance(trainer, PPOTrainer) and not deterministic:
        record["ppo"] = dict(
            policy_id=trainer.policy_id,
            actor_update_step=trainer.update_step,
            deterministic=False,
            sampling_temperature=1.0,
            old_logprob=log_prob.item() * noise.size,
            observation_sha256=observation_digest(obs),
        )
    return record


@torch.no_grad()
def predict_chunk(agent, trainer, **inputs):
    """Return physical action predictions and the matching record. Does not send commands."""
    obs = agent.build_dsrl_observation(**inputs)
    record = collect_decision(trainer, obs)
    actions, _ = agent.inference_from_noise(noise_action=record["noise_action"], **inputs)
    return actions, record


def save_episode(path, decisions, *, success):
    """Store only executed decisions from one complete model trajectory."""
    if not decisions or type(success) is not bool:
        raise ValueError("Expected decisions and a boolean outcome")
    with Path(path).open("xb") as stream:
        np.savez_compressed(
            stream,
            episode_id=uuid.uuid4().hex,
            success=success,
            pixels=np.stack([d["observation"]["pixels"] for d in decisions]),
            state=np.stack([d["observation"]["state"] for d in decisions]),
            noise=np.stack([d["noise_action"] for d in decisions]),
            receipts=json.dumps([d.get("ppo") for d in decisions]),
        )


def load_episodes(path, *, human_loader=None, image_size=(224, 224)):
    path = Path(path)
    if not path.is_dir():
        return [load_episode(path)]
    return [
        ep
        for folder in directories(path)
        for ep in controller_episodes(folder, human_loader, image_size=image_size)
    ]


def load_episode(path):
    path = Path(path)
    if path.is_dir():
        episodes = controller_episodes(path, single=True)
        if len(episodes) != 1:
            raise ValueError("Use load_episodes for mixed or human trajectories")
        return episodes[0]
    with np.load(path, allow_pickle=False) as data:
        success = data["success"].item()
        if type(success) is not bool:
            raise ValueError("Expected a boolean success label")
        steps = []
        for pixels, state, noise, receipt in zip(
            data["pixels"],
            data["state"],
            data["noise"],
            json.loads(data["receipts"].item()),
            strict=True,
        ):
            record = dict(observation=dict(pixels=pixels, state=state), noise_action=noise)
            if receipt is not None:
                record["ppo"] = receipt
            steps.append(record)
        return dict(episode_id=str(data["episode_id"].item()), steps=steps, success=success)


def read_human(cfg, directory, span=None):
    from nsl_robot.inverse.samples import read_demo

    directory = Path(directory)
    if span is None and not _success(json.loads((directory / "meta.json").read_text())):
        raise ValueError("Expected a successful non-reset demonstration")
    return read_demo(cfg, directory, span)


def human_episode(cfg, agent, trainer, directory, *, span=None):
    """Invert a full successful demonstration or one independent human takeover."""
    from nsl_robot.inverse.pipeline import invert_demo

    if not isinstance(trainer, AWRTrainer):
        raise ValueError("Human guidance requires AWR")
    return invert_demo(cfg, agent, trainer, read_human(cfg, directory, span))


def _validate_source(trainer, ep):
    source = ep.get("source", "model")
    if source == "model":
        return
    if source != "human" or not isinstance(trainer, AWRTrainer) or not ep["success"]:
        raise ValueError("Only AWR accepts successful human episodes")


def _validate(trainer, episodes):
    if not episodes or len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("Provide a nonempty round of distinct episodes")
    spec = _spec(trainer)
    for ep in episodes:
        if not ep["steps"] or type(ep["success"]) is not bool:
            raise ValueError("Empty or unlabeled episode")
        _validate_source(trainer, ep)
        for step in ep["steps"]:
            spec.observation(step["observation"])
            spec.noise(step["noise_action"])
            if isinstance(trainer, PPOTrainer) and not isinstance(step.get("ppo"), dict):
                raise ValueError("PPO requires receipts collected with the current checkpoint")


def _binary_episode(ep, discount):
    transitions = []
    for i, step in enumerate(ep["steps"]):
        last = i == len(ep["steps"]) - 1
        nxt = step if last else ep["steps"][i + 1]
        transitions.append(
            dict(
                step,
                next_observation=nxt["observation"],
                mask=float(not last),
                reward=float(last and ep["success"]),
                discount=discount,
            )
        )
    return dict(
        episode_id=ep["episode_id"], trajectory_success=ep["success"], transitions=transitions
    )


def update_round(trainer, round_id, episodes):
    """Update the learner from one collection round."""
    _validate(trainer, episodes)
    waiting = {"actor_updates": 0, "waiting_for_replay_or_budget": True}
    if isinstance(trainer, AWRTrainer):
        count = 0
        # Insert model episodes first to preserve the collection server's replay order.
        for ep in sorted(episodes, key=lambda item: item.get("source") == "human"):
            count += trainer.add_episode(
                observations=[s["observation"] for s in ep["steps"]],
                noise_actions=[s["noise_action"] for s in ep["steps"]],
                success=ep["success"],
                source=ep.get("source", "model"),
            )
        if not trainer.ready():
            return waiting
        actor, value = trainer.update_counts(count)
        return trainer.update(actor_updates=actor, additional_value_updates=value)
    batch = [_binary_episode(ep, trainer.cfg.discount) for ep in episodes]
    if isinstance(trainer, PPOTrainer):
        return trainer.train_round(round_id, batch)
    for item in batch:
        trainer.add_episode(item["transitions"], success=item["trajectory_success"])
    if trainer.ready() and trainer.pending_updates:
        return trainer.update(num_updates=trainer.pending_updates)
    return waiting
