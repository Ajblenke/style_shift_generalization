"""Download PACS from Hugging Face and export it as an image folder tree.

The result is data/pacs/<domain>/<class>/<file>, the same layout as the original
PACS release, so torchvision's ImageFolder and our split CSV can both read it.
Image bytes are written unchanged (JPEG for most domains, PNG for sketch).

Usage:
    uv run python scripts/download_pacs.py
"""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO_ID = "flwrlabs/pacs"
# Pinned so an upstream edit to the dataset cannot silently change our data.
REVISION = "394113073258ead631f617d2e13bb377c0715c4b"
PARQUET_FILE = "data/train-00000-of-00001.parquet"

CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
# Image counts from the PACS paper (Li et al., ICCV 2017).
EXPECTED_COUNTS = {"art_painting": 2048, "cartoon": 2344, "photo": 1670, "sketch": 3929}


def download(raw_dir: Path) -> Path:
    return Path(
        hf_hub_download(
            REPO_ID,
            PARQUET_FILE,
            repo_type="dataset",
            revision=REVISION,
            local_dir=raw_dir,
        )
    )


def export(parquet_path: Path, out_dir: Path) -> dict[str, int]:
    table = pq.read_table(parquet_path)
    images = table.column("image").combine_chunks()
    image_bytes = images.field("bytes").to_pylist()
    names = images.field("path").to_pylist()
    domains = table.column("domain").to_pylist()
    labels = table.column("label").to_pylist()

    counts = dict.fromkeys(EXPECTED_COUNTS, 0)
    for data, name, domain, label in tqdm(
        zip(image_bytes, names, domains, labels, strict=True),
        total=len(names),
        desc="Exporting",
    ):
        target = out_dir / domain / CLASSES[label] / name
        # Skipping existing files makes reruns cheap and safe.
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        counts[domain] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    parquet_path = download(args.data_dir / "raw" / "pacs")
    counts = export(parquet_path, args.data_dir / "pacs")

    if counts != EXPECTED_COUNTS:
        raise SystemExit(
            f"Unexpected image counts: {counts}, expected {EXPECTED_COUNTS}"
        )
    # Catches stray or missing files left in the folder by an earlier run.
    on_disk = sum(1 for p in (args.data_dir / "pacs").rglob("*") if p.is_file())
    if on_disk != sum(EXPECTED_COUNTS.values()):
        raise SystemExit(
            f"Found {on_disk} files on disk, expected {sum(EXPECTED_COUNTS.values())}"
        )
    print(f"PACS ready in {args.data_dir / 'pacs'}: {counts}")


if __name__ == "__main__":
    main()
