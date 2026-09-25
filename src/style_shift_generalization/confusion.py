"""Count which class each finished run predicts for every ID and OOD test image.

Reloads each run's best val checkpoint and writes results/confusion.csv, one row
per method, target, seed, split (id_test or ood_test), true class, and predicted
class, zeros included, so the notebook can build a confusion matrix for any run
without the uncommitted runs/ folder. Usage:
    uv run styleshift confusion
"""

from itertools import product
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from style_shift_generalization.config import CLASSES, TrainConfig
from style_shift_generalization.data import PacsDataset, eval_transform, split_rows
from style_shift_generalization.probe import load_network

SPLITS = ["id_test", "ood_test"]


@torch.no_grad()
def predict(
    network: torch.nn.Module,
    rows: pd.DataFrame,
    cfg: TrainConfig,
    device: torch.device,
) -> torch.Tensor:
    network.to(device).eval()
    loader = DataLoader(
        PacsDataset(rows, cfg.data_dir, eval_transform()),
        batch_size=128,
        num_workers=cfg.num_workers,
    )
    return torch.cat([network(x.to(device)).argmax(1).cpu() for x, _, _ in loader])


def confusion_one(cfg: TrainConfig, device: torch.device) -> list[dict[str, object]]:
    network = load_network(cfg)
    splits = split_rows(cfg.split_file, cfg.target)
    records = []
    for split in SPLITS:
        rows = splits[split]
        true = torch.tensor([CLASSES.index(c) for c in rows["class"]])
        pred = predict(network, rows, cfg, device)
        counts = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
        counts.index_put_((true, pred), torch.ones_like(true), accumulate=True)
        for t, p in product(range(len(CLASSES)), repeat=2):
            records.append(
                {
                    "method": cfg.method,
                    "target": cfg.target,
                    "seed": cfg.seed,
                    "split": split,
                    "true": CLASSES[t],
                    "pred": CLASSES[p],
                    "count": counts[t, p].item(),
                }
            )
        accuracy = (true == pred).float().mean().item()
        print(f"{cfg.method} {cfg.target} seed{cfg.seed} {split}: acc {accuracy:.4f}")
    return records


def confusion_all(runs_dir: Path, results_dir: Path) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = [
        TrainConfig.load(path)
        for path in sorted(runs_dir.glob("*/*/seed*/config.json"))
        if path.with_name("metrics.json").exists()
    ]
    if not configs:
        raise SystemExit(f"No finished runs under {runs_dir}")
    confusion = pd.DataFrame(
        [record for cfg in configs for record in confusion_one(cfg, device)]
    )
    confusion.to_csv(results_dir / "confusion.csv", index=False)
    return confusion
