"""Initialize or update a real-robot NSL learner from a single collection round."""

import argparse
from functools import partial
import json
import os
import tempfile
from pathlib import Path

from nsl_robot.config import load_learner_config
from nsl_robot.inverse.pipeline import invert_demos, prepare_episodes
from nsl_robot.rounds import load_episodes, make_trainer, read_human, update_round


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=["awr", "ppo", "sac"])
    parser.add_argument(
        "--model", choices=["pi0", "pi05", "smolvla"], help="Frozen generator (default pi05)"
    )
    parser.add_argument("--config", type=Path, help="Override the matching YAML template")
    parser.add_argument("--device", default=None, help="Use cpu or cuda")
    parser.add_argument("--resume", type=Path, help="Trusted full learner checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New checkpoint file")
    parser.add_argument(
        "--init", action="store_true", help="Save the initial policy for collection"
    )
    parser.add_argument("--round-id", help="Unique ID of this collection round")
    parser.add_argument("--episodes", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--human", type=Path, nargs="+", default=[], help="Successful AWR demonstrations"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new output path to retain the previous round")
    if args.init:
        if any((args.resume, args.episodes, args.human, args.round_id)):
            parser.error("--init creates an empty learner")
    else:
        validate_update(parser, args)
    return args, load_config(parser, args)


def validate_update(parser, args):
    if not args.round_id or not (args.episodes or args.human):
        parser.error("Provide --round-id with --episodes and/or --human")
    if args.algorithm == "ppo" and not args.resume:
        parser.error("PPO requires the exact --resume checkpoint used for collection")
    if args.human and args.algorithm != "awr":
        parser.error("--human is available for NSL-AWR only")


def load_config(parser, args):
    try:
        return load_learner_config(
            args.algorithm, model=args.model, config=args.config, device=args.device
        )
    except ValueError as error:
        parser.error(str(error))


def main(argv=None):
    args, cfg = parse_args(argv)
    trainer = make_trainer(cfg, args.resume)
    metrics = {}
    if not args.init:

        def invert(demos):
            from nsl_robot.agent.inference_agent import InferenceAgent

            return invert_demos(cfg, InferenceAgent(cfg), trainer, demos)

        loader = partial(read_human, cfg) if args.algorithm == "awr" else None
        episodes = [
            ep
            for path in args.episodes
            for ep in load_episodes(path, human_loader=loader, image_size=trainer.pixel_shape[:2])
        ]
        episodes.extend(read_human(cfg, path) for path in args.human)
        episodes = prepare_episodes(episodes, invert)
        metrics = update_round(trainer, args.round_id, episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / "round.pt"
        trainer.save_checkpoint(path)
        os.link(path, args.output)
    print(
        json.dumps(
            {"checkpoint": str(args.output), "step": trainer.update_step, "metrics": metrics}
        )
    )


if __name__ == "__main__":
    main()
