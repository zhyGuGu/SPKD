import argparse
import os
from pathlib import Path

import torch

from .data import STREAMS, read, tasks
from .evaluate import evaluate
from .loss import OBJECTIVES
from .metrics import trace
from .model import AdapterModel
from .train import train


def cli():
    parser = argparse.ArgumentParser(description="Train or evaluate a LoRA adapter.")
    cmds = parser.add_subparsers(dest="command", required=True)
    fit, score = cmds.add_parser("train"), cmds.add_parser("evaluate")
    for sub in (fit, score):
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--prompts", type=Path)
        sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    fit.add_argument("--stream", choices=STREAMS, required=True)
    fit.add_argument("--order", choices=("A", "B"), default="A")
    fit.add_argument("--seed", type=int)
    fit.add_argument("--objective", choices=["seq", *OBJECTIVES], required=True)
    fit.add_argument("--k1", type=Path, help="First-task directory or a frozen first-task .pt adapter")
    fit.add_argument("--stop", type=int, default=0, help="Last task to fit, zero means the full stream")
    fit.add_argument("--freeze-a", action="store_true", help="Freeze A after the first task")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--stage", type=int)
    score.add_argument("--clinc-inv", choices=("all", "seen"), default="all",
                       help="CLINC150 validity inventory, independent of the evaluated tasks")
    score.add_argument("--batch-size", type=int, default=4)
    agg = cmds.add_parser("trace-metrics", help="Aggregate task scores from the TRACE evaluator")
    agg.add_argument("scores", type=Path)
    args = parser.parse_args()
    if args.command == "trace-metrics":
        print(trace(**read(args.scores)))
        return
    if args.command == "train":
        stream, order = args.stream, args.order
        seed = args.seed if args.seed is not None else (2027 if (stream, order) == ("trace", "B") else 53)
    else:
        spec = read(args.run / "run.json")
        stream, order, seed = spec["stream"], spec["order"], spec["seed"]
    if args.out.exists():
        parser.error("Choose a new output directory for each run")
    if args.device == "cuda" and (not os.getenv("CUDA_VISIBLE_DEVICES") or
                                  "," in os.environ["CUDA_VISIBLE_DEVICES"]):
        parser.error("Explicitly expose one available GPU")
    torch.random.default_generator.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed(seed)
    schedule = tasks(stream, order, args.prompts)
    model = AdapterModel.local(args.model, args.device)
    if args.command == "train":
        train(model, schedule, stream, order, args.data, args.out, seed, args.objective,
              args.freeze_a, args.k1, args.stop)
    else:
        evaluate(model, schedule, args.run, args.data, args.stage or len(schedule),
                 args.out, args.batch_size, args.clinc_inv)


if __name__ == "__main__":
    cli()
