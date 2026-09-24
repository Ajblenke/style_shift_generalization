"""Run configuration: one dataclass holds every setting a training run uses.

The defaults are the MixStyle paper's PACS recipe (Zhou et al., ICLR 2021, via the
Dassl configs), used for every method so the comparison is fair.
"""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
METHODS = ["erm", "mixstyle"]


@dataclass
class TrainConfig:
    method: str = "erm"
    target: str = "sketch"
    seed: int = 0
    epochs: int = 50
    batch_size: int = 64
    lr: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 5e-4
    mixstyle_p: float = 0.5
    mixstyle_alpha: float = 0.1
    num_workers: int = 8
    data_dir: Path = Path("data/pacs")
    split_file: Path = Path("splits/pacs.csv")
    runs_dir: Path = Path("runs")

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.target not in DOMAINS:
            raise ValueError(f"target must be one of {DOMAINS}, got {self.target!r}")
        for f in fields(self):
            if f.type is Path:
                setattr(self, f.name, Path(getattr(self, f.name)))

    @property
    def sources(self) -> list[str]:
        return [d for d in DOMAINS if d != self.target]

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.method / self.target / f"seed{self.seed}"

    def save(self, path: Path) -> None:
        data = {
            k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()
        }
        path.write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "TrainConfig":
        return cls(**json.loads(path.read_text()))


def add_config_args(parser) -> None:
    """Expose every TrainConfig field as a --flag with the dataclass default."""
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        kwargs = {"type": f.type, "default": f.default}
        if f.name == "method":
            kwargs["choices"] = METHODS
        if f.name == "target":
            kwargs["choices"] = DOMAINS
        parser.add_argument(flag, **kwargs)


def config_from_args(args) -> TrainConfig:
    return TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
