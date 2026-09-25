"""Measure where in the network each trained model keeps domain information.

For every finished run, take the source ID test images and an equal number of
held out domain images. After each ResNet stage (layers 1 to 4), summarize every
channel by its mean and standard deviation, which is the "style" MixStyle mixes,
and train a linear classifier to tell source from held out images. Its cross
validated error eps gives the proxy A distance d_A = 2(1 - 2 eps) (Ben-David et
al., 2010): near 0 means the domains look alike at that layer, near 2 means they
are fully separable.

The ImageNet weights before any fine tuning are probed too, as method "imagenet",
so the effect of training on PACS can be read against where it started.

Writes results/probe.csv (one row per method, target, seed, and layer), and
results/tsne/<method>_<target>_seed0.csv with 2D t-SNE coordinates of the final
features for the notebook to plot. Usage:
    uv run styleshift probe
"""

from dataclasses import replace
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

from style_shift_generalization.config import CLASSES, TrainConfig
from style_shift_generalization.data import PacsDataset, eval_transform, split_rows
from style_shift_generalization.models import ResNet18

TSNE_SEED = 0
REFERENCE = "imagenet"


def probe_rows(cfg: TrainConfig) -> pd.DataFrame:
    rows = split_rows(cfg.split_file, cfg.target)
    source = rows["id_test"]
    # Equal counts keep chance level at 50%, which the A distance formula assumes.
    target = rows["ood_test"].sample(n=len(source), random_state=cfg.seed)
    return pd.concat([source, target], ignore_index=True)


def load_network(cfg: TrainConfig) -> ResNet18:
    # MixStyle is inactive at inference and has no weights, so every method loads
    # into the same plain network.
    network = ResNet18(len(CLASSES))
    network.load_state_dict(torch.load(cfg.run_dir / "model.pt", map_location="cpu"))
    return network


@torch.no_grad()
def extract(
    network: ResNet18, rows: pd.DataFrame, cfg: TrainConfig, device: torch.device
) -> tuple[list[np.ndarray], np.ndarray]:
    """Style statistics per stage, and the final pooled features, for every row."""
    network.to(device).eval()
    loader = DataLoader(
        PacsDataset(rows, cfg.data_dir, eval_transform()),
        batch_size=128,
        num_workers=cfg.num_workers,
    )
    styles, features = [], []
    for x, _, _ in loader:
        x = x.to(device)
        styles.append([s.cpu() for s in network.layer_styles(x)])
        features.append(network.features(x).cpu())
    per_layer = [torch.cat(layer).numpy() for layer in zip(*styles)]
    return per_layer, torch.cat(features).numpy()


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


def probe_one(
    cfg: TrainConfig,
    network: ResNet18,
    method: str,
    device: torch.device,
    tsne_dir: Path,
) -> list[dict[str, object]]:
    rows = probe_rows(cfg)
    styles, features = extract(network, rows, cfg, device)
    is_target = (rows["domain"] == cfg.target).to_numpy()
    records = []
    for layer, layer_styles in enumerate(styles, 1):
        d_a = a_distance(layer_styles, is_target)
        records.append(
            {
                "method": method,
                "target": cfg.target,
                "seed": cfg.seed,
                "layer": layer,
                "a_distance": d_a,
            }
        )
    summary = " ".join(f"L{r['layer']} {r['a_distance']:.3f}" for r in records)
    print(f"{method} {cfg.target} seed{cfg.seed}: d_A {summary}", flush=True)
    if cfg.seed == TSNE_SEED:
        tsne_frame(features, rows, cfg).to_csv(
            tsne_dir / f"{method}_{cfg.target}_seed{cfg.seed}.csv", index=False
        )
    return records


def probe_all(runs_dir: Path, results_dir: Path) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tsne_dir = results_dir / "tsne"
    tsne_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        TrainConfig.load(path)
        for path in sorted(runs_dir.glob("*/*/seed*/config.json"))
        if path.with_name("metrics.json").exists()
    ]
    if not configs:
        raise SystemExit(f"No finished runs under {runs_dir}")
    records = []
    for target in sorted({cfg.target for cfg in configs}):
        cfg = replace(configs[0], target=target, seed=TSNE_SEED)
        records += probe_one(cfg, ResNet18(len(CLASSES)), REFERENCE, device, tsne_dir)
    for cfg in configs:
        records += probe_one(cfg, load_network(cfg), cfg.method, device, tsne_dir)
    probe = pd.DataFrame(records)
    probe.to_csv(results_dir / "probe.csv", index=False)
    return probe
