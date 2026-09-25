from pathlib import Path

import pandas as pd
import pytest

from style_shift_generalization.config import DOMAINS
from style_shift_generalization.data import split_rows

SPLIT_FILE = Path(__file__).parents[1] / "splits" / "pacs.csv"


@pytest.mark.parametrize("target", DOMAINS)
def test_held_out_domain_only_in_ood_test(target):
    rows = split_rows(SPLIT_FILE, target)
    for name in ["train", "val", "id_test"]:
        assert set(rows[name]["domain"]) == set(DOMAINS) - {target}
    assert set(rows["ood_test"]["domain"]) == {target}


@pytest.mark.parametrize("target", DOMAINS)
def test_every_image_used_exactly_once(target):
    rows = split_rows(SPLIT_FILE, target)
    paths = pd.concat([r["path"] for r in rows.values()])
    assert paths.is_unique
    assert len(paths) == len(pd.read_csv(SPLIT_FILE))
