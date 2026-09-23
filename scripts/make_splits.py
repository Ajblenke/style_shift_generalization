"""Assign every PACS image to train, val, or test and write splits/pacs.csv.

Each (domain, class) group is shuffled with a fixed seed and cut 70/10/20, so
every domain is stratified by class. Any domain can then be held out: its
images are all used as the OOD test, and the other three domains' train, val,
and test rows are the source training, model selection, and ID test sets.

The CSV is committed so every run uses the exact same split. It refuses to
overwrite an existing file unless --force is given.

Usage:
    uv run python scripts/make_splits.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
VAL_FRACTION = 0.1
TEST_FRACTION = 0.2


def split_group(paths: list[str], rng: np.random.Generator) -> list[str]:
    n = len(paths)
    n_test = round(n * TEST_FRACTION)
    n_val = round(n * VAL_FRACTION)
    splits = np.array(["train"] * n, dtype=object)
    order = rng.permutation(n)
    splits[order[:n_test]] = "test"
    splits[order[n_test : n_test + n_val]] = "val"
    return splits.tolist()


def make_splits(pacs_dir: Path) -> pd.DataFrame:
    rows = [
        {
            # Relative POSIX paths keep the CSV portable across machines.
            "path": p.relative_to(pacs_dir).as_posix(),
            "domain": p.parts[-3],
            "class": p.parts[-2],
        }
        for p in pacs_dir.glob("*/*/*")
        if p.is_file()
    ]
    # Sorting first makes the result independent of filesystem listing order.
    df = pd.DataFrame(rows).sort_values("path", ignore_index=True)

    rng = np.random.default_rng(SEED)
    df["split"] = ""
    # Splitting each (domain, class) group separately keeps the 70/10/20 ratio
    # for every class, so rare classes like sketch house still reach val and test.
    for _, group in df.groupby(["domain", "class"], sort=True):
        df.loc[group.index, "split"] = split_group(group["path"].tolist(), rng)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pacs-dir", type=Path, default=Path("data/pacs"))
    parser.add_argument("--out", type=Path, default=Path("splits/pacs.csv"))
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing split file"
    )
    args = parser.parse_args()

    # A changed split would make earlier results incomparable with new ones.
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} already exists. Use --force to regenerate it.")

    df = make_splits(args.pacs_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["domain", "split"]).size().unstack())
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
