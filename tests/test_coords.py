"""Unit tests for coordinate helpers."""

from src.tables.coords import (
    extract_xyz_from_cells,
    normalize_text,
    slugify,
    split_xyz_triplet,
    to_float,
)


def test_unicode_minus():
    assert to_float("−44") == -44.0
    assert to_float("- 6") == -6.0


def test_float_with_sd_parentheses():
    assert to_float("-41 (4)") == -41.0
    assert to_float("-41(4)") == -41.0


def test_triplet_split():
    assert split_xyz_triplet("−8, 38, −16") == (-8.0, 38.0, -16.0)
    assert split_xyz_triplet("[-6, 14, -2]") == (-6.0, 14.0, -2.0)


def test_extract_separate_cols():
    cells = ["Dev > Sta", "region", "8", "struct", "-44", "10", "21"]
    assert extract_xyz_from_cells(cells, (4, 5, 6)) == (-44.0, 10.0, 21.0)


def test_nbsp_normalize():
    assert normalize_text("Dev\xa0>\xa0Sta") == "Dev > Sta"


def test_slugify():
    assert slugify("Dev > Sta") == "dev_sta"
    assert slugify("Controls > ASD__Dev > Sta".split("__")[0]) == "controls_asd"
