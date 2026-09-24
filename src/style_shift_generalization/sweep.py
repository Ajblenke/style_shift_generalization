"""Run every method x held out domain x seed, skipping runs that already finished.

A run counts as finished when its metrics.json exists, so an interrupted sweep
resumes where it stopped. Usage:
    uv run styleshift sweep
    uv run styleshift sweep --methods erm --targets sketch --seeds 0 1 2
"""

from dataclasses import replace

from style_shift_generalization.config import TrainConfig
from style_shift_generalization.train import run


def sweep(
    base: TrainConfig, methods: list[str], targets: list[str], seeds: list[int]
) -> None:
    # Seed outermost: a sweep cut short still leaves complete, paired method comparisons.
    configs = [
        replace(base, method=m, target=t, seed=s)
        for s in seeds
        for t in targets
        for m in methods
    ]
    pending = [c for c in configs if not (c.run_dir / "metrics.json").exists()]
    print(f"{len(configs) - len(pending)} of {len(configs)} runs already done")
    for i, cfg in enumerate(pending, 1):
        print(f"=== run {i}/{len(pending)}: {cfg.run_dir}", flush=True)
        run(cfg)
