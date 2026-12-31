"""Start one NSL training or inference service on the local loopback interface."""

import argparse
from pathlib import Path

from nsl_robot.config import load_learner_config
from nsl_robot.services import Infer, Train, server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    train = roles.add_parser("train")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--resume", type=Path, help="Trusted local learner checkpoint for a new run")
    infer = roles.add_parser("infer")
    infer.add_argument(
        "--root", type=Path, required=True, help="Local controller trajectory directory"
    )
    infer.add_argument("--train-port", type=int, default=8081)
    for sub, port in [(train, 8081), (infer, 8080)]:
        sub.add_argument("algorithm", choices=["awr", "ppo", "sac"])
        sub.add_argument("--port", type=int, default=port)
        sub.add_argument("--model", choices=["pi0", "pi05", "smolvla"])
        sub.add_argument("--config", type=Path)
        sub.add_argument("--device")
    args = parser.parse_args()
    cfg = load_learner_config(
        args.algorithm, model=args.model, config=args.config, device=args.device
    )
    if args.role == "train":
        service = Train(cfg, args.output, args.resume)
    else:
        args.root.mkdir(parents=True, exist_ok=True)
        service = Infer(cfg, args.root, args.train_port)
    with server(service, args.port) as http:
        print(f"{args.role} ready on localhost:{http.server_port}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
