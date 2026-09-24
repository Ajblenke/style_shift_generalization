"""Command line entry point: uv run hw1 {train,sweep,collect,probe,confusion} --help."""

import argparse
from pathlib import Path

from hw1.config import DOMAINS, METHODS, add_config_args, config_from_args


def main() -> None:
    parser = argparse.ArgumentParser(prog="hw1", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train and evaluate one run")
    add_config_args(train)

    sweep = commands.add_parser(
        "sweep", help="run methods x targets x seeds, skipping finished runs"
    )
    add_config_args(sweep)
    sweep.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    sweep.add_argument("--targets", nargs="+", choices=DOMAINS, default=DOMAINS)
    sweep.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    for name, help_text in [
        ("collect", "gather finished runs into results/runs.csv and summary.csv"),
        ("probe", "domain probe (A distance) and t-SNE for finished runs"),
        ("confusion", "predicted vs true class counts on ID and OOD test"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--runs-dir", type=Path, default=Path("runs"))
        sub.add_argument("--results-dir", type=Path, default=Path("results"))

    args = parser.parse_args()
    # Imported per command so --help and collect stay fast without loading torch.
    if args.command == "train":
        from hw1.train import run

        print(run(config_from_args(args)))
    elif args.command == "sweep":
        from hw1.sweep import sweep as run_sweep

        run_sweep(config_from_args(args), args.methods, args.targets, args.seeds)
    elif args.command == "collect":
        from hw1.collect import collect

        print(collect(args.runs_dir, args.results_dir).to_string(index=False))
    elif args.command == "probe":
        from hw1.probe import probe_all

        print(probe_all(args.runs_dir, args.results_dir).to_string(index=False))
    elif args.command == "confusion":
        from hw1.confusion import confusion_all

        confusion_all(args.runs_dir, args.results_dir)
