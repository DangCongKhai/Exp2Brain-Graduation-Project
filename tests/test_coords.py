"""Unit tests for coordinate helpers."""

from src.tables.coords import (
    extract_xyz_from_cells,
    find_comparison_column,
    find_xyz_column_groups,
    is_coord_header,
    normalize_text,
    score_xyz_groups,
    slugify,
    split_xyz_triplet,
    to_float,
)
from src.tables.classify import (
    extract_cell_map_label,
    looks_like_abbreviation_section,
    looks_like_map_label,
    looks_like_non_map_banner,
    looks_like_inner_section,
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


def test_comparison_column_rejects_main_contrasts_ba():
    headers = [
        "Brain Area",
        "Main Contrasts BA",
        "Main Contrasts Voxel",
        "Main Contrasts X",
        "Main Contrasts Y",
        "Main Contrasts Z",
    ]
    assert find_comparison_column(headers) is None
    assert find_comparison_column(["Functional comparison", "Region"]) == 0


def test_left_pad_only_when_continuation():
    from src.tables.coords import left_pad_short_row

    short_side = ["L", "5", "-32", "-1", "15", "3.68"]
    assert left_pad_short_row(short_side, 7) == ["", "L", "5", "-32", "-1", "15", "3.68"]
    region_row = ["Insula", "R", "5", "34", "26", "12"]
    assert left_pad_short_row(region_row, 7) == region_row


def test_is_coord_header_accepts_xyz_sequences():
    assert is_coord_header("Allocentric x, y, z (mm)")
    assert is_coord_header("x,y,z")
    assert is_coord_header("x y z")
    assert is_coord_header("xyz")
    assert is_coord_header("Talairach coordinates")
    assert not is_coord_header("Region")
    assert not is_coord_header("Right hand x")


def test_find_xyz_groups_combined_xyz_header_and_trailing_column():
    headers = [
        "Region",
        "Egocentric coordinates",
        "t",
        "Allocentric x, y, z (mm)",
    ]
    assert find_xyz_column_groups(headers) == [(1, 1, 1), (3, 3, 3)]


def test_find_xyz_groups_still_prefers_separate_xyz_columns():
    headers = ["Contrast", "x", "y", "z", "t"]
    assert find_xyz_column_groups(headers) == [(1, 2, 3)]


def test_score_keeps_two_real_coord_groups():
    headers = [
        "Right hand x",
        "Right hand y",
        "Right hand z",
        "stat",
        "Left hand x",
        "Left hand y",
        "Left hand z",
    ]
    ranked = score_xyz_groups(headers, [(0, 1, 2), (4, 5, 6)])
    assert ranked == [(0, 1, 2), (4, 5, 6)]


def test_score_prefers_talairach_over_misaligned_xyz():
    headers = [
        "Area x",
        "Left/Right y",
        "Cluster size z",
        "Talairach coordinates",
        "Talairach coordinates",
        "Talairach coordinates",
        "T value",
    ]
    ranked = score_xyz_groups(headers, [(0, 1, 2), (3, 4, 5)])
    assert ranked == [(3, 4, 5)]


def test_abbreviation_section_detection():
    assert looks_like_abbreviation_section("(SF-W>AF-W)")
    assert not looks_like_abbreviation_section("Won>Lost")
    assert not looks_like_abbreviation_section("Happiness > anger")
    assert not looks_like_abbreviation_section("(i) Earlier responses")


def test_inner_section_detection():
    assert looks_like_inner_section("Happiness > anger")
    assert looks_like_inner_section("(i) Earlier responses")
    assert not looks_like_inner_section("(SF-W>AF-W)")
    assert not looks_like_inner_section("Autistic traits (ASD group only)")


def test_map_label_includes_less_than():
    assert looks_like_map_label("SR < HC")
    assert looks_like_map_label("SR > HC")
    assert not looks_like_map_label("ANTERIOR DEFAULT MODE NETWORK (aDMN)")


def test_grouping_chrome_networks_participants_lobes():
    assert looks_like_non_map_banner("(A) ANTERIOR DEFAULT MODE NETWORK (aDMN)")
    assert looks_like_non_map_banner("PARTICIPANT 1")
    assert looks_like_non_map_banner("Frontal")
    assert not looks_like_non_map_banner("SR < HC")
    assert not looks_like_non_map_banner("Slow-4 regression PHQ-9")
    assert not looks_like_non_map_banner("Won>Lost")
    assert not looks_like_non_map_banner("(i) Earlier responses")


def test_extract_cell_map_label_splits_anatomy_suffix():
    assert (
        extract_cell_map_label("1-back Pre > Post Middle temporal gyrus")
        == "1-back Pre > Post"
    )
    assert extract_cell_map_label("CONV > WPHF") == "CONV > WPHF"
    assert extract_cell_map_label("Inferior parietal lobe") is None
    assert extract_cell_map_label("SR < HC") == "SR < HC"
