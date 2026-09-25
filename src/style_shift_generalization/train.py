"""Train one method with one held out domain and one seed, then evaluate ID and OOD.

Writes to runs/<method>/<target>/seed<k>/:
  config.json   the resolved settings
  history.csv   per epoch loss and val, ID, and OOD accuracy
  model.pt      weights from the epoch with the best source val accuracy
  metrics.json  results at that epoch; written last, so its presence marks a finished run

Usage:
    uv run styleshift train --method erm --target sketch --seed 0
"""

import copy
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from style_shift_generalization.config import DOMAINS, TrainConfig
from style_shift_generalization.data import build_loaders
from style_shift_generalization.methods import Algorithm, build_algorithm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Left on for speed, so a seed reproduces a run statistically, not bit for bit.
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def evaluate(algorithm: Algorithm, loader: DataLoader, device: torch.device) -> dict:
    """Overall accuracy plus accuracy per domain present in the loader."""
    algorithm.eval()
    correct, domains = [], []
    for x, y, d in loader:
        preds = algorithm.predict(x.to(device, non_blocking=True)).argmax(1).cpu()
        correct.append(preds == y)
        domains.append(d)
    correct, domains = torch.cat(correct), torch.cat(domains)
    by_domain = {
        DOMAINS[i]: correct[domains == i].float().mean().item()
        for i in domains.unique().tolist()
    }
    return {"acc": correct.float().mean().item(), "by_domain": by_domain}


def train_epoch(
    algorithm: Algorithm, loader: DataLoader, device: torch.device
) -> float:
    algorithm.train()
    losses = []
    for x, y, d in loader:
        x, y, d = (t.to(device, non_blocking=True) for t in (x, y, d))
        losses.append(algorithm.update(x, y, d)["loss"])
    return float(np.mean(losses))


def run(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.run_dir / "config.json")

    loaders = build_loaders(cfg)
    algorithm = build_algorithm(cfg).to(device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        algorithm.optimizer, T_max=cfg.epochs
    )

    history, best, best_state = [], None, None
    start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        loss = train_epoch(algorithm, loaders["train"], device)
        scheduler.step()
        val = evaluate(algorithm, loaders["val"], device)
        id_test = evaluate(algorithm, loaders["id_test"], device)
        # Logged for the learning curves only; never used to choose the epoch.
        ood = evaluate(algorithm, loaders["ood_test"], device)
        row = {
            "epoch": epoch,
            "loss": loss,
            "val_acc": val["acc"],
            "id_acc": id_test["acc"],
            "ood_acc": ood["acc"],
        }
        history.append(row)
        print(
            f"[{cfg.method} {cfg.target} s{cfg.seed}] epoch {epoch}/{cfg.epochs} "
            f"loss {loss:.3f} val {val['acc']:.3f} id {id_test['acc']:.3f} "
            f"ood {ood['acc']:.3f}",
            flush=True,
        )
        if best is None or val["acc"] > best["val_acc"]:
            best = {**row, "id_acc_by_domain": id_test["by_domain"]}
            best_state = copy.deepcopy(algorithm.network.state_dict())

    metrics = {
        "method": cfg.method,
        "target": cfg.target,
        "seed": cfg.seed,
        "best_epoch": best["epoch"],
        "val_acc": best["val_acc"],
        "id_acc": best["id_acc"],
        "ood_acc": best["ood_acc"],
        "gap": best["id_acc"] - best["ood_acc"],
        "id_acc_by_domain": best["id_acc_by_domain"],
        "final_ood_acc": history[-1]["ood_acc"],
        "train_seconds": round(time.perf_counter() - start, 1),
    }
    pd.DataFrame(history).to_csv(cfg.run_dir / "history.csv", index=False)
    torch.save(best_state, cfg.run_dir / "model.pt")
    (cfg.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
