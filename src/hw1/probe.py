"""Measure how much domain information each trained model's features keep.

For every finished run, extract the frozen 512 dimensional features of the source
ID test images and an equal number of held out domain images, then train a linear
classifier to tell them apart. Its cross validated error eps gives the proxy
A distance d_A = 2(1 - 2 eps) (Ben-David et al., 2010): near 0 means the domains
look alike to the model, near 2 means they are fully separable.

Writes results/probe.csv, and results/tsne/<method>_<target>_seed0.csv with 2D
t-SNE coordinates for the notebook to plot. Usage:
    uv run hw1 probe
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from hw1.config import TrainConfig
from hw1.data import PacsDataset, eval_transform, split_rows
from hw1.methods import build_algorithm

TSNE_SEED = 0


def probe_rows(cfg: TrainConfig) -> pd.DataFrame:
    rows = split_rows(cfg.split_file, cfg.target)
    source = rows["id_test"]
    # Equal counts keep chance level at 50%, which the A distance formula assumes.
    target = rows["ood_test"].sample(n=len(source), random_state=cfg.seed)
    return pd.concat([source, target], ignore_index=True)


@torch.no_grad()
def extract(cfg: TrainConfig, rows: pd.DataFrame, device: torch.device) -> np.ndarray:
    algorithm = build_algorithm(cfg)
    algorithm.network.load_state_dict(
        torch.load(cfg.run_dir / "model.pt", map_location="cpu")
    )
    algorithm.to(device).eval()
    loader = DataLoader(
        PacsDataset(rows, cfg.data_dir, eval_transform()),
        batch_size=128,
        num_workers=cfg.num_workers,
    )
    return torch.cat(
        [algorithm.features(x.to(device)).cpu() for x, _, _ in loader]
    ).numpy()


def a_distance(features: np.ndarray, is_target: np.ndarray) -> float:
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    accuracy = cross_val_score(clf, features, is_target, cv=5).mean()
    return 2 * (1 - 2 * (1 - accuracy))


def tsne_frame(
    features: np.ndarray, rows: pd.DataFrame, cfg: TrainConfig
) -> pd.DataFrame:
    xy = TSNE(n_components=2, random_state=TSNE_SEED, init="pca").fit_transform(
        features
    )
    return pd.DataFrame(
        {
            "x": xy[:, 0],
            "y": xy[:, 1],
            "domain": rows["domain"],
            "class": rows["class"],
            "is_target": rows["domain"] == cfg.target,
        }
    )


def probe_all(runs_dir: Path, results_dir: Path) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tsne_dir = results_dir / "tsne"
    tsne_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for config_path in sorted(runs_dir.glob("*/*/seed*/config.json")):
        cfg = TrainConfig.load(config_path)
        if not (cfg.run_dir / "metrics.json").exists():
            continue
        rows = probe_rows(cfg)
        features = extract(cfg, rows, device)
        is_target = (rows["domain"] == cfg.target).to_numpy()
        d_a = a_distance(features, is_target)
        records.append(
            {
                "method": cfg.method,
                "target": cfg.target,
                "seed": cfg.seed,
                "a_distance": d_a,
            }
        )
        print(f"{cfg.method} {cfg.target} seed{cfg.seed}: d_A = {d_a:.3f}", flush=True)
        if cfg.seed == TSNE_SEED:
            tsne_frame(features, rows, cfg).to_csv(
                tsne_dir / f"{cfg.method}_{cfg.target}_seed{cfg.seed}.csv", index=False
            )
    probe = pd.DataFrame(records)
    probe.to_csv(results_dir / "probe.csv", index=False)
    return probe
