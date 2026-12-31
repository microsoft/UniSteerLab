"""Batch AWR inversion across demonstrations while preserving episode boundaries."""

from itertools import batched

from nsl_robot.inverse.config import resolve_target_build_settings
from nsl_robot.inverse.samples import demo_views
from nsl_robot.inverse.targets import infer_actor_target_entries_from_tensor_views


def prepare_episodes(episodes, invert):
    """Preserve collection order within model and human replay groups."""
    demos = [ep for ep in episodes if "samples" in ep]
    if not demos:
        return episodes
    return [ep for ep in episodes if "samples" not in ep] + invert(demos)


def invert_demos(cfg, agent, trainer, demos):
    settings = resolve_target_build_settings(cfg)
    agent.policy.eval().requires_grad_(False)
    episodes = [
        {"episode_id": demo["episode_id"], "steps": [], "source": "human", "success": True}
        for demo in demos
    ]
    views = (
        (ep, view)
        for ep, demo in zip(episodes, demos, strict=True)
        for view in demo_views(cfg, demo)
    )
    for batch in batched(views, settings["sample_batch_size"]):
        owners, inputs = zip(*batch, strict=True)
        targets = infer_actor_target_entries_from_tensor_views(
            agent=agent, trainer=trainer, tensor_views=inputs, settings=settings
        )
        for owner, target in zip(owners, targets, strict=True):
            owner["steps"].append(target)
    if any(not ep["steps"] for ep in episodes):
        raise ValueError("No usable human decisions")
    return episodes


def invert_demo(cfg, agent, trainer, demo):
    return invert_demos(cfg, agent, trainer, [demo])[0]
