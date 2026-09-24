"""PACS datasets and loaders for leave one domain out training.

Rows come from splits/pacs.csv. For a held out target domain:
train, val, and id_test are those splits of the three source domains, and
ood_test is every image of the target domain.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from style_shift_generalization.config import CLASSES, DOMAINS, TrainConfig

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SIZE = 224


def train_transform() -> T.Compose:
    # Dassl's "random_translation": half the time, upscale by 1.125 and crop back.
    translate = T.Compose([T.Resize((round(SIZE * 1.125),) * 2), T.RandomCrop(SIZE)])
    return T.Compose(
        [
            T.RandomChoice([T.Resize((SIZE, SIZE)), translate]),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform() -> T.Compose:
    return T.Compose(
        [T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )


class PacsDataset(Dataset):
    """Yields (image, class index, domain index) so domain aware methods need no changes."""

    def __init__(self, rows: pd.DataFrame, data_dir: Path, transform: T.Compose):
        self.paths = [data_dir / p for p in rows["path"]]
        self.labels = [CLASSES.index(c) for c in rows["class"]]
        self.domains = [DOMAINS.index(d) for d in rows["domain"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        # Sketches are grayscale PNGs; the ImageNet backbone expects three channels.
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), self.labels[i], self.domains[i]


def split_rows(split_file: Path, target: str) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(split_file)
    source = df[df["domain"] != target]
    return {
        "train": source[source["split"] == "train"],
        "val": source[source["split"] == "val"],
        "id_test": source[source["split"] == "test"],
        "ood_test": df[df["domain"] == target],
    }


def build_loaders(cfg: TrainConfig) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(cfg.seed)
    loaders = {}
    for name, rows in split_rows(cfg.split_file, cfg.target).items():
        is_train = name == "train"
        dataset = PacsDataset(
            rows, cfg.data_dir, train_transform() if is_train else eval_transform()
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=cfg.batch_size if is_train else 128,
            shuffle=is_train,
            # A ragged last batch of one or two images gives MixStyle nothing to mix.
            drop_last=is_train,
            num_workers=cfg.num_workers,
            pin_memory=True,
            persistent_workers=cfg.num_workers > 0,
            generator=generator,
        )
    return loaders
