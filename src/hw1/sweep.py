"""Run every method x held out domain x seed, skipping runs that already finished.

A run counts as finished when its metrics.json exists, so an interrupted sweep
resumes where it stopped. Usage:
    uv run hw1 sweep
    uv run hw1 sweep --methods erm --targets sketch --seeds 0 1 2
"""

from dataclasses import replace

from hw1.config import TrainConfig
from hw1.train import run


def sweep(
    base: TrainConfig, methods: list[str], targets: list[str], seeds: list[int]
) -> None:
    configs = [
        replace(base, method=m, target=t, seed=s)
        for m in methods
        for t in targets
        for s in seeds
    ]
    pending = [c for c in configs if not (c.run_dir / "metrics.json").exists()]
    print(f"{len(configs) - len(pending)} of {len(configs)} runs already done")
    for i, cfg in enumerate(pending, 1):
        print(f"=== run {i}/{len(pending)}: {cfg.run_dir}", flush=True)
        run(cfg)
