"""Unit tests for coordinate helpers."""

from src.tables.coords import (
    extract_xyz_from_cells,
    find_comparison_column,
    find_xyz_column_groups,
    is_coord_header,
    normalize_text,


    slugify,
    split_xyz_triplet,
    to_float,
)
from src.tables.classify import (
    looks_like_abbreviation_section,
    looks_like_map_label,
    looks_like_non_map_banner,
    looks_like_inner_section,
)
from src.tables.coords import (
    extract_xyz_candidates_from_header_cells,
    select_xyz_groups_from_candidates,
    xyz_group_hit_count,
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
    assert is_coord_header("Egocentric coordinates")
    assert is_coord_header("MNI coordinatesX Y Z")
    assert is_coord_header("MNI coordinatesXYZ")
    assert not is_coord_header("Region")
    assert not is_coord_header("Right hand x")
    assert not is_coord_header("Talairach coordinates (MNI) X")
    assert not is_coord_header("Talairach coordinates (MNI) Y")
    assert not is_coord_header("MNI coordinates of local maxima x")


def test_find_xyz_groups_combined_xyz_header_and_trailing_column():
    headers = [
        "Region",
        "Egocentric coordinates",
        "t",
        "Allocentric x, y, z (mm)",
    ]
    assert find_xyz_column_groups(headers) == [(1, 1, 1), (3, 3, 3)]


def test_find_xyz_groups_glued_mni_coordinates_xyz_are_combined():
    headers = [
        "Activation sites",
        "MNI coordinatesX Y Z",
        "MNI coordinatesX Y Z",
        "MNI coordinatesX Y Z",
    ]
    assert find_xyz_column_groups(headers) == [(1, 1, 1), (2, 2, 2), (3, 3, 3)]


def test_find_xyz_groups_colspan_xyz_header_is_split():
    """One thead cell colspan=3 labeled '… x, y, z' → split (i,i+1,i+2)."""
    headers = [
        "Brain region",
        "Brodmann area",
        "Volume (mm3)",
        "Peak T value",
        "Peak MNI coordinates: x, y, z",
        "Peak MNI coordinates: x, y, z",
        "Peak MNI coordinates: x, y, z",
    ]
    # Without colspan hints, identical full-XYZ labels look like 3 combined cols.
    assert find_xyz_column_groups(headers) == [(4, 4, 4), (5, 5, 5), (6, 6, 6)]
    assert find_xyz_column_groups(
        headers, colspan_xyz_groups=[(4, 5, 6)]
    ) == [(4, 5, 6)]


def test_extract_candidates_from_structured_cells_handles_axis_leaves():
    header_cells = [
        {"text": "Cluster", "col_index": 0, "col_span": 1, "row_span": 2, "row_index": 0},
        {"text": "MNI Coordinates", "col_index": 1, "col_span": 3, "row_span": 1, "row_index": 0},
        {"text": "X", "col_index": 1, "col_span": 1, "row_span": 1, "row_index": 1},
        {"text": "Y", "col_index": 2, "col_span": 1, "row_span": 1, "row_index": 1},
        {"text": "Z", "col_index": 3, "col_span": 1, "row_span": 1, "row_index": 1},
    ]
    candidates = extract_xyz_candidates_from_header_cells(header_cells, max_cols=4)
    assert (1, 2, 3) in candidates
    assert (1, 1, 1) in candidates


def test_select_xyz_groups_prefers_higher_hit_overlap_candidate():
    tbody_grid = [
        ["", "-16", "7", "-8"],
        ["", "52", "-2", "23"],
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=[(1, 1, 1), (1, 2, 3)],
    )
    assert groups == [(1, 2, 3)]


def test_select_xyz_groups_keeps_multiple_non_overlapping_valid_groups():
    tbody_grid = [
        ["", "-16", "7", "-8", "40", "-12", "18"],
        ["", "52", "-2", "23", "-30", "10", "26"],
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=[(1, 2, 3), (4, 5, 6)],
    )
    assert groups == [(1, 2, 3), (4, 5, 6)]


def test_select_xyz_groups_keeps_packed_triplet_when_split_has_no_hits():
    tbody_grid = [
        ["", "-16, 7, -8", "", ""],
        ["", "52, -2, 23", "", ""],
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=[(1, 2, 3), (1, 1, 1)],
    )
    assert groups == [(1, 1, 1)]


def test_select_xyz_groups_respects_min_hit_ratio():
    tbody_grid = [
        ["", "-16", "7", "-8"],
        ["row-2", "", "", ""],
        ["row-3", "", "", ""],
        ["row-4", "", "", ""],
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=[(1, 2, 3)],
        min_hit_ratio=0.5,
    )
    assert groups == []


def test_xyz_group_hit_count_counts_only_plausible_rows():
    tbody_grid = [
        ["", "-16", "7", "-8"],
        ["", "0", "0", "0"],
        ["", "200", "7", "-8"],
    ]
    assert xyz_group_hit_count(tbody_grid, (1, 2, 3)) == 1


def test_find_xyz_groups_parent_plus_axis_leaves_are_split():
    """Expanded thead: 'Talairach coordinates (MNI)' + leaf X/Y/Z."""
    headers = [
        "Brain regions",
        "Brodmann areas",
        "Talairach coordinates (MNI) X",
        "Talairach coordinates (MNI) Y",
        "Talairach coordinates (MNI) Z",
        "Cluster size (voxels)",
        "t statistic",
    ]
    assert find_xyz_column_groups(headers) == [(2, 3, 4)]


def test_find_xyz_groups_still_prefers_separate_xyz_columns():
    headers = ["Contrast", "x", "y", "z", "t"]
    assert find_xyz_column_groups(headers) == [(1, 2, 3)]


def test_find_xyz_groups_skips_anatomical_location_headers():
    """Anatomy 'location' columns must not steal the MNI x/y/z triplet window."""
    headers = [
        "Macroanatomical location",
        "Cytoarchitectonic location",
        "MNI coordinates of local maxima x",
        "MNI coordinates of local maxima y",
        "MNI coordinates of local maxima z",
        "z-score",
        "kE",
    ]
    assert find_xyz_column_groups(headers) == [(2, 3, 4)]


def test_find_xyz_groups_keeps_three_named_coordinate_columns():
    headers = [
        "Region",
        "Talairach coordinates",
        "Talairach coordinates",
        "Talairach coordinates",
        "Z",
    ]
    assert find_xyz_column_groups(headers) == [(1, 2, 3)]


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
    assert looks_like_map_label("AD vs CN")
    assert looks_like_map_label("Negative minus Neutral")
    assert looks_like_map_label("follicular>men")
    assert looks_like_map_label("G-CONTEXT minus GESTURE")
    assert looks_like_map_label("All-Rest")
    assert looks_like_map_label("Graphic-Rest")
    assert looks_like_map_label("1-back Pre > Post")
    assert looks_like_map_label("2-back Pre > Post")
    assert looks_like_map_label("Male (human partner > baseline)")
    assert looks_like_map_label("Male (person > computer)")
    assert looks_like_map_label("Female (person > computer)")
    assert looks_like_map_label("Male > female (person > computer)")
    assert looks_like_map_label("Main effect of ownership")
    assert looks_like_map_label("Main effect of BLOCK")
    assert looks_like_map_label("main effects of motion")
    assert looks_like_map_label(
        "A) Increased activation in PD compared to controls "
        "during encoding, recall and delayed recall"
    )
    assert looks_like_map_label("PD compared to controls")
    assert looks_like_map_label("patients compared with healthy controls")
    assert not looks_like_map_label("Sub-gyral")
    assert not looks_like_map_label("pre-SMA")
    assert not looks_like_map_label("ANTERIOR DEFAULT MODE NETWORK (aDMN)")
    assert not looks_like_map_label("<0.001")
    assert not looks_like_map_label("P<0.001")
    assert not looks_like_map_label("p < 0.05")
    assert not looks_like_map_label("<0,001")
    assert not looks_like_map_label(">7.80***")
    assert not looks_like_map_label("4.70***")
    assert not looks_like_map_label("0.000029")
    assert not looks_like_map_label("t(176) = 5.92, p < 0.0001")
    assert not looks_like_map_label("HS>0")
    assert not looks_like_map_label("cluster size > 43")
    assert not looks_like_map_label("CEN (cluster size > 43)")
    assert not looks_like_map_label("MIDLINE")
    assert not looks_like_map_label("Pallidum")
    assert not looks_like_map_label("Frontal_Inf_Tri_L")
    assert not looks_like_map_label("Successful memory formation")
    assert not looks_like_map_label("Main effect")
    assert not looks_like_map_label("main effects of")
    assert not looks_like_map_label("compared to controls")
    assert not looks_like_map_label("PD compared to")


def test_grouping_chrome_networks_participants_lobes():
    assert looks_like_non_map_banner("(A) ANTERIOR DEFAULT MODE NETWORK (aDMN)")
    assert looks_like_non_map_banner("PARTICIPANT 1")
    assert looks_like_non_map_banner("Frontal")
    assert looks_like_non_map_banner("MIDLINE")
    assert looks_like_non_map_banner("SENSORIMOTOR")
    assert looks_like_non_map_banner("Frontal_Inf_Tri_L")
    assert not looks_like_non_map_banner("SR < HC")
    assert not looks_like_non_map_banner("Slow-4 regression PHQ-9")
    assert not looks_like_non_map_banner("Won>Lost")
    assert not looks_like_non_map_banner("(i) Earlier responses")
