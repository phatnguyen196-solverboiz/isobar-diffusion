import argparse
import json
import os
from pathlib import Path

import torch

from .data import REGIMES
from .diffusion import TIME_STEPS
from .experiment import evaluate, load, train


DEFAULT_CHECKPOINT = Path("runs/isobar.pt")


def saved_result(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def cpu_threads():
    return min(2, os.cpu_count() or 1)


def main():
    parser = argparse.ArgumentParser(description="Reconstruct synthetic sensor outages with conditional diffusion.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train the conditional denoiser on generated fields")
    training.add_argument("--steps", type=positive, default=420)
    training.add_argument("--batch-size", type=positive, default=32)
    training.add_argument("--seed", type=int, default=17)
    evaluation = commands.add_parser("evaluate", help="compare models on independently generated held-out fields")
    evaluation.add_argument("--cases", type=positive, default=32, help="fields per outage regime")
    evaluation.add_argument("--seed", type=int, default=731)
    sample = commands.add_parser("sample", help="render independent completions for one synthetic field")
    sample.add_argument("--regime", choices=REGIMES, default="block")
    sample.add_argument("--seed", type=int, default=912)
    calibrate = commands.add_parser("calibrate", help="test field-level interval calibration on independent data")
    calibrate.add_argument("--calibration-cases", type=positive, default=32)
    calibrate.add_argument("--calibration-seed", type=int, default=48_731)
    calibrate.add_argument("--cases", type=positive, default=32, help="test fields per outage regime")
    calibrate.add_argument("--seed", type=int, default=731, help="test seed")
    for command in (training, evaluation, sample, calibrate):
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
        command.add_argument("--threads", type=positive, default=cpu_threads())
    for command in (evaluation, sample, calibrate):
        command.add_argument("--draws", type=positive, default=16)
        command.add_argument("--sampling-steps", type=int, default=16, choices=range(2, TIME_STEPS + 1), metavar="2..64")
        command.add_argument("--json", type=Path, help="optional JSON export")
    for command in (evaluation, sample):
        command.add_argument("--html", type=Path, help="optional self-contained report")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "train":
        stats = train(args.steps, args.batch_size, args.seed, args.checkpoint)
        print(f"Saved {stats['parameters']:,} EMA weights to {args.checkpoint} in {stats['train_seconds']:.1f}s")
        return
    if args.draws < 2:
        parser.error("evaluation needs at least two posterior draws")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found at {args.checkpoint}. Run `python -m isobar train` first.")
    if args.command == "calibrate":
        if args.calibration_cases < 4 or args.calibration_seed == args.seed:
            parser.error("calibration needs at least four fields and a seed distinct from the test seed")
        from .calibration import benchmark

        model, stats = load(args.checkpoint)
        if stats["seed"] in (args.seed, args.calibration_seed):
            parser.error("calibration and test seeds must differ from the training seed")
        result = benchmark(model, stats, args.calibration_cases, args.cases, args.draws,
                           args.sampling_steps, args.calibration_seed, args.seed)
        if args.json:
            saved_result(args.json, json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(f"Saved results to {args.json}")
        return
    model, stats = load(args.checkpoint)
    count, regimes = (args.cases, REGIMES) if args.command == "evaluate" else (1, (args.regime,))
    result = evaluate(model, stats, count, args.draws, args.sampling_steps, args.seed, regimes)
    if args.json:
        export = {key: value for key, value in result.items() if key != "examples" or args.command == "sample"}
        saved_result(args.json, json.dumps(export, indent=2, allow_nan=False) + "\n")
        print(f"Saved results to {args.json}")
    if args.html:
        from .report import render

        saved_result(args.html, render(result))
        print(f"Saved report to {args.html}")


if __name__ == "__main__":
    main()
