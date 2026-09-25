"""Gather every finished run into results/runs.csv, summary.csv, and history.csv.

summary.csv has the mean and standard deviation over seeds for each method and
held out domain. history.csv stacks the per epoch logs, so the analysis notebook
reads only results/ and never needs the uncommitted runs/ folder. Usage:
    uv run styleshift collect
"""

import json
from pathlib import Path

import pandas as pd

METRICS = ["id_acc", "ood_acc", "gap", "val_acc", "best_epoch"]


def load_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(runs_dir.glob("*/*/seed*/metrics.json")):
        m = json.loads(path.read_text())
        by_domain = m.pop("id_acc_by_domain")
        rows.append({**m, **{f"id_acc_{d}": acc for d, acc in by_domain.items()}})
    return pd.DataFrame(rows)


def load_histories(runs_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(runs_dir.glob("*/*/seed*/metrics.json")):
        m = json.loads(path.read_text())
        history = pd.read_csv(path.with_name("history.csv"))
        frames.append(
            history.assign(method=m["method"], target=m["target"], seed=m["seed"])
        )
    return pd.concat(frames, ignore_index=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    summary = runs.groupby(["method", "target"])[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = runs.groupby(["method", "target"]).size()
    return summary.reset_index()


def collect(runs_dir: Path, results_dir: Path) -> pd.DataFrame:
    runs = load_runs(runs_dir)
    if runs.empty:
        raise SystemExit(f"No finished runs under {runs_dir}")
    results_dir.mkdir(parents=True, exist_ok=True)
    runs.sort_values(["method", "target", "seed"]).to_csv(
        results_dir / "runs.csv", index=False
    )
    load_histories(runs_dir).to_csv(results_dir / "history.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(results_dir / "summary.csv", index=False)
    return summary
