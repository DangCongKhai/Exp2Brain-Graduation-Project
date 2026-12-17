"""Unit tests for coordinate helpers."""

from src.tables.coords import (
    _axis_letter_from_header,
    extract_all_xyz_from_cells,
    extract_xyz_candidates_from_header_cells,
    extract_xyz_from_cells,
    find_comparison_column,
    find_xyz_column_groups,
    header_group_looks_like_label,
    is_coord_header,
    normalize_text,
    select_xyz_groups_from_candidates,
    slugify,
    split_all_xyz_triplets,
    split_xyz_triplet,
    to_float,
    xyz_group_hit_count,
    xyz_group_stem,
)
from src.schemas import TableMode
from src.tables.classify import (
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




def test_expand_tbody_grid_left_pads_omitted_contrast_before_region():
    """Short rows that start with L.STG/R.IFG omitted the contrast column, not Peak Z."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout, expand_tbody_grid
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Condition</th>
              <th>Cluster location</th>
              <th>Cluster size</th>
              <th colspan="3">Peak (MNI)</th>
              <th>Peak Z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>SO</td>
              <td>L.aSTG/aSTS</td>
              <td>142</td>
              <td>-51</td><td>-6</td><td>-15</td>
              <td>4.01</td>
            </tr>
            <tr>
              <td>R.aSTG/aSTS</td>
              <td>43</td>
              <td>48</td><td>-9</td><td>-12</td>
              <td>3.75</td>
            </tr>
          </tbody>
        </table>
        """
    )
    grid = expand_tbody_grid(table, n_cols=7)
    assert grid[0][3:6] == ["-51", "-6", "-15"]
    assert grid[1][0] == ""
    assert grid[1][1] == "R.aSTG/aSTS"
    assert grid[1][3:6] == ["48", "-9", "-12"]
    parsed = parse_table_element(table, table_id="t0005")
    coords = parsed.union_coords()
    assert (-51.0, -6.0, -15.0) in coords
    assert (48.0, -9.0, -12.0) in coords
    assert (-9.0, -12.0, 3.75) not in coords


def test_expand_tbody_grid_rowspan_does_not_shift_packed_xyz():
    """Hemisphere rowspan already fills the missing cell; do not left-pad again."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout, expand_tbody_grid
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Area</th>
              <th>Hem</th>
              <th>t value</th>
              <th>Coordinate (x, y, z mm)</th>
              <th>NOV</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td></td>
              <td rowspan="2">L</td>
              <td>6.06</td>
              <td>-66, -26, 6</td>
              <td>1131</td>
            </tr>
            <tr>
              <td></td>
              <td>5.99</td>
              <td>-56, -16, 2</td>
              <td></td>
            </tr>
            <tr>
              <td>STG</td>
              <td></td>
              <td>5.09</td>
              <td>46, -20, 2</td>
              <td>1120</td>
            </tr>
          </tbody>
        </table>
        """
    )
    grid = expand_tbody_grid(table, n_cols=5)
    assert grid[0][1] == "L"
    assert grid[0][3] == "-66, -26, 6"
    assert grid[1][1] == "L"
    assert grid[1][2] == "5.99"
    assert grid[1][3] == "-56, -16, 2"
    layout = analyze_table_layout(table)
    assert layout.xyz_groups == [(3, 3, 3)]
    parsed = parse_table_element(table, table_id="tab2")
    coords = parsed.union_coords()
    assert (-66.0, -26.0, 6.0) in coords
    assert (-56.0, -16.0, 2.0) in coords
    assert (46.0, -20.0, 2.0) in coords


def test_expand_tbody_grid_still_left_pads_omitted_region_without_rowspan():
    from lxml import etree

    from src.tables.classify import expand_tbody_grid

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Region</th><th>Side</th><th>n</th>
              <th>x</th><th>y</th><th>z</th><th>t</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>L</td><td>5</td><td>-32</td><td>-1</td><td>15</td><td>3.68</td>
            </tr>
          </tbody>
        </table>
        """
    )
    grid = expand_tbody_grid(table, n_cols=7)
    assert grid[0] == ["L", "5", "-32", "-1", "15", "3.68"]


def test_expand_tbody_grid_left_pads_td_count_mismatch_without_region_heuristic():
    """Fewer tds than the header width means omitted leading cells, even for FRU."""
    from lxml import etree

    from src.tables.classify import expand_tbody_grid

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th></th><th>Odor</th><th>T</th>
              <th>x</th><th>y</th><th>z</th><th>Side</th><th>Area</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1-sample t-tests</td><td>FLO</td><td>4.38</td>
              <td>-30</td><td>16</td><td>10</td><td>L</td><td>Insula</td>
            </tr>
            <tr>
              <td>4.33</td><td>40</td><td>8</td><td>-8</td>
              <td>R</td><td>Insula</td>
            </tr>
            <tr>
              <td>FRU</td><td>4.20</td><td>-24</td><td>34</td><td>-16</td>
              <td>L</td><td>OFC</td>
            </tr>
          </tbody>
        </table>
        """
    )
    grid = expand_tbody_grid(table, n_cols=8)
    assert grid[0][3:6] == ["-30", "16", "10"]
    assert grid[1][0] == ""
    assert grid[1][1] == ""
    assert grid[1][3:6] == ["40", "8", "-8"]
    assert grid[2][0] == ""
    assert grid[2][1] == "FRU"
    assert grid[2][3:6] == ["-24", "34", "-16"]


def test_expand_tbody_grid_does_not_pad_when_every_row_has_same_td_count():
    """Header leftovers (Size / (voxels)) must not invent a body column."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout, expand_tbody_grid
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Intrinsic connectivity network</th>
              <th>Anatomical location of cluster</th>
              <th>Peak t-statistic MNI coordinates (x,y,z)</th>
              <th>Size</th>
              <th>(voxels)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Executive control</td>
              <td>Left middle occipital gyrus</td>
              <td>-40, -86, 2</td>
              <td>223</td>
            </tr>
            <tr>
              <td></td>
              <td>Left cuneus</td>
              <td>-10, -70, 2</td>
              <td>124</td>
            </tr>
          </tbody>
        </table>
        """
    )
    grid = expand_tbody_grid(table, n_cols=5)
    assert grid[0] == [
        "Executive control",
        "Left middle occipital gyrus",
        "-40, -86, 2",
        "223",
    ]
    assert grid[1] == ["", "Left cuneus", "-10, -70, 2", "124"]
    layout = analyze_table_layout(table)
    assert layout.xyz_groups == [(2, 2, 2)]
    parsed = parse_table_element(table, table_id="T2")
    coords = parsed.union_coords()
    assert (-40.0, -86.0, 2.0) in coords
    assert (-10.0, -70.0, 2.0) in coords


def test_header_group_looks_like_label_patients_controls():
    assert header_group_looks_like_label("Patients (n=26)")
    assert header_group_looks_like_label("Controls (n=22)")
    assert not header_group_looks_like_label("MNI Coordinates")


def test_is_coord_header_accepts_xyz_sequences():
    assert is_coord_header("Allocentric x, y, z (mm)")
    assert is_coord_header("x,y,z")
    assert is_coord_header("x y z")
    assert is_coord_header("xyz")
    assert is_coord_header("Talairach coordinates")
    assert is_coord_header("Egocentric coordinates")
    assert is_coord_header("MNI coordinatesX Y Z")
    assert is_coord_header("MNI coordinatesXYZ")
    assert is_coord_header("MNI Coordinates x/y/z")
    assert is_coord_header("x/y/z")
    assert is_coord_header("x / y / z")
    assert is_coord_header("Peak (MNI)")
    assert is_coord_header("peak(mm)")
    assert is_coord_header("peak(MNI)")
    assert is_coord_header("maxima")
    assert is_coord_header("local maxima")
    assert not is_coord_header("Peak Z")
    assert not is_coord_header("Peak T value")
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


def test_axis_letter_from_header_accepts_axis_containing_leaves():
    assert _axis_letter_from_header("x") == "x"
    assert _axis_letter_from_header("Y") == "y"
    assert _axis_letter_from_header("x (mm)") == "x"
    assert _axis_letter_from_header("T-x (mm)") == "x"
    assert _axis_letter_from_header("T-y (mm)") == "y"
    assert _axis_letter_from_header("T-z (mm)") == "z"
    assert _axis_letter_from_header("coord x") == "x"
    assert _axis_letter_from_header("MNI coordinates of local maxima x") == "x"


def test_axis_letter_from_header_rejects_stats_and_combined_xyz():
    assert _axis_letter_from_header("Maximum z-score") is None
    assert _axis_letter_from_header("z-score") is None
    assert _axis_letter_from_header("Peak z") is None
    assert _axis_letter_from_header("t-value") is None
    assert _axis_letter_from_header("p-value") is None
    assert _axis_letter_from_header("x, y, z") is None
    assert _axis_letter_from_header("xyz") is None
    assert _axis_letter_from_header("Region") is None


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


def test_extract_candidates_accepts_tx_mm_axis_leaves():
    header_cells = [
        {"text": "Magn.", "col_index": 0, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "T-x (mm)", "col_index": 1, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "T-y (mm)", "col_index": 2, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "T-z (mm)", "col_index": 3, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "Hem.", "col_index": 4, "col_span": 1, "row_span": 1, "row_index": 0},
    ]
    candidates = extract_xyz_candidates_from_header_cells(header_cells, max_cols=8)
    assert candidates
    assert (1, 2, 3) in candidates


def test_extract_candidates_accepts_x_mm_axis_leaves():
    header_cells = [
        {"text": "Fattening Food > Object", "col_index": 0, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "No. of voxels", "col_index": 1, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "Maximum z-score", "col_index": 2, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "x (mm)", "col_index": 3, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "y (mm)", "col_index": 4, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "z (mm)", "col_index": 5, "col_span": 1, "row_span": 1, "row_index": 0},
    ]
    candidates = extract_xyz_candidates_from_header_cells(header_cells, max_cols=6)
    assert candidates
    assert (3, 4, 5) in candidates
    assert (2, 3, 4) not in candidates


def test_extract_candidates_wide_mni_span_seeds_packed_and_sliding():
    header_cells = [
        {"text": "", "col_index": 0, "col_span": 1, "row_span": 2, "row_index": 0},
        {"text": "Patients (n=26)", "col_index": 1, "col_span": 4, "row_span": 1, "row_index": 0},
        {"text": "Controls (n=22)", "col_index": 5, "col_span": 4, "row_span": 1, "row_index": 0},
        {"text": "MNI Coordinates", "col_index": 1, "col_span": 4, "row_span": 1, "row_index": 1},
        {"text": "MNI Coordinates", "col_index": 5, "col_span": 4, "row_span": 1, "row_index": 1},
    ]
    candidates = extract_xyz_candidates_from_header_cells(header_cells, max_cols=9)
    assert candidates
    for group in ((1, 1, 1), (1, 2, 3), (2, 3, 4), (5, 5, 5), (5, 6, 7), (6, 7, 8)):
        assert group in candidates


def test_extract_candidates_uses_descendant_side_anchors():
    header_cells = [
        {"text": "Region", "col_index": 0, "col_span": 1, "row_span": 2, "row_index": 0},
        {"text": "MNI Coordinates", "col_index": 1, "col_span": 8, "row_span": 1, "row_index": 0},
        {"text": "Patients (n=26)", "col_index": 1, "col_span": 4, "row_span": 1, "row_index": 1},
        {"text": "Controls (n=22)", "col_index": 5, "col_span": 4, "row_span": 1, "row_index": 1},
    ]
    candidates = extract_xyz_candidates_from_header_cells(header_cells, max_cols=9)
    assert candidates
    assert (1, 1, 1) in candidates
    assert (1, 2, 3) in candidates
    assert (2, 3, 4) in candidates
    assert (5, 5, 5) in candidates
    assert (5, 6, 7) in candidates
    assert (6, 7, 8) in candidates


def test_extract_candidates_left_right_sides_do_not_swallow_stat_columns():
    """Last side group is its own colspan, not Talairach remainder through mm3."""
    header_cells = [
        {"text": "AREA", "col_index": 0, "col_span": 1, "row_span": 2, "row_index": 0},
        {"text": "Talairach coordinates", "col_index": 1, "col_span": 9, "row_span": 1, "row_index": 0},
        {"text": "left", "col_index": 1, "col_span": 3, "row_span": 1, "row_index": 1},
        {"text": "right", "col_index": 4, "col_span": 3, "row_span": 1, "row_index": 1},
        {"text": "zmax", "col_index": 7, "col_span": 1, "row_span": 1, "row_index": 1},
        {"text": "zmean", "col_index": 8, "col_span": 1, "row_span": 1, "row_index": 1},
        {"text": "mm3", "col_index": 9, "col_span": 1, "row_span": 1, "row_index": 1},
    ]
    candidates = extract_xyz_candidates_from_header_cells(header_cells, max_cols=10)
    assert (1, 2, 3) in candidates
    assert (4, 5, 6) in candidates
    assert (5, 6, 7) not in candidates
    assert (6, 7, 8) not in candidates
    assert (7, 8, 9) not in candidates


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


def test_select_xyz_groups_prefers_wider_x_spread_on_tied_hits():
    """Equal hit counts: prefer the shifted xyz window over a leading z-score column."""
    tbody_grid = [
        ["", "10.5", "-24", "-14", "66"],
        ["", "6.5", "58", "2", "34"],
        ["", "10.8", "-34", "-14", "62"],
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=[(1, 2, 3), (2, 3, 4)],
    )
    assert groups == [(2, 3, 4)]


def test_select_xyz_groups_prefers_coord_header_over_misaligned_axis_leaves():
    """Displacement x/y plus voxel-count z must lose to an MNI peak span."""
    header_cells = [
        {"text": "Clusters", "col_index": 0, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "Group", "col_index": 1, "col_span": 1, "row_span": 1, "row_index": 0},
        {
            "text": "Mean of Edge Displacement (mm)",
            "col_index": 2,
            "col_span": 2,
            "row_span": 1,
            "row_index": 0,
        },
        {"text": "Number of Voxels", "col_index": 4, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "t", "col_index": 5, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "p (peak)", "col_index": 6, "col_span": 1, "row_span": 1, "row_index": 0},
        {
            "text": "Coordinate of p Peak Voxel (MNI152 mm)",
            "col_index": 7,
            "col_span": 3,
            "row_span": 1,
            "row_index": 0,
        },
        {"text": "x", "col_index": 2, "col_span": 1, "row_span": 1, "row_index": 1},
        {"text": "y", "col_index": 3, "col_span": 1, "row_span": 1, "row_index": 1},
        {"text": "z", "col_index": 4, "col_span": 1, "row_span": 1, "row_index": 1},
    ]
    tbody_grid = [
        [
            "Right occipital pole",
            "Schizophrenia",
            "-0.28",
            "0.57",
            "105",
            "4.38",
            ".021",
            "18",
            "-102",
            "-12",
        ],
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=tbody_grid,
        candidates=[(2, 3, 4), (7, 8, 9)],
        header_cells=header_cells,
    )
    assert groups == [(7, 8, 9)]


def test_select_xyz_groups_keeps_axis_leaves_when_no_coord_header():
    header_cells = [
        {"text": "Region", "col_index": 0, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "x", "col_index": 1, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "y", "col_index": 2, "col_span": 1, "row_span": 1, "row_index": 0},
        {"text": "z", "col_index": 3, "col_span": 1, "row_span": 1, "row_index": 0},
    ]
    groups = select_xyz_groups_from_candidates(
        tbody_grid=[["insula", "-16", "7", "-8"]],
        candidates=[(1, 2, 3)],
        header_cells=header_cells,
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


def test_negative_xyz_index_does_not_read_the_last_header():
    assert xyz_group_stem(["Region", "x", "y", "z"], (-1, 0, 1)) == ""
    assert extract_xyz_from_cells(["Insula", "-36", "21", "6"], (-1, 1, 2)) is None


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
    assert looks_like_map_label("Regions responding more to faces than to objects")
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
    assert looks_like_map_label(
        "ExpectEarlyGetLate - ExpectEarlyGetEarly (Unexpected Late)"
    )
    assert not looks_like_map_label("Caudate (extra-nuclear)")
    assert not looks_like_map_label("Insula (extra-nuclear)")
    assert not looks_like_map_label("Sublobar (extra-nuclear)")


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


def test_pmcid_2491646_tx_mm_headers_select_split_triplet():
    """PMID 18601726 / PMC2491646 table 2: T-x (mm), T-y (mm), T-z (mm)."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Magn.</th>
              <th>T-x (mm)</th>
              <th>T-y (mm)</th>
              <th>T-z (mm)</th>
              <th>Hem.</th>
              <th>Lobe</th>
              <th>Area</th>
              <th>BA</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1.24</td><td>-18.5</td><td>-16.1</td><td>-22.2</td>
              <td>L</td><td>Limbic</td><td>Parahippocampal Gyrus</td><td>28</td>
            </tr>
            <tr>
              <td>9.53</td><td>1.5</td><td>-20.3</td><td>26.8</td>
              <td>R</td><td>Limbic</td><td>Cingulate Gyrus</td><td>23</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(table)
    assert layout.xyz_groups
    assert (1, 2, 3) in layout.xyz_groups
    parsed = parse_table_element(table, table_id="t2", caption="Letter-strings")
    coords = parsed.union_coords()
    assert (-18.5, -16.1, -22.2) in coords
    assert (1.5, -20.3, 26.8) in coords
    assert (1.2, -18.5, -16.1) not in coords


def test_pmcid_2697279_xmm_headers_ignore_zscore():
    """PMID 19365394 / PMC2697279 table 3: x/y/z (mm) after Maximum z-score."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Fattening Food &gt; Object</th>
              <th>No. of voxels</th>
              <th>Maximum z-score</th>
              <th>x (mm)</th>
              <th>y (mm)</th>
              <th>z (mm)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Brainstem (midbrain)</td>
              <td>1025</td><td>3.64</td><td>-6</td><td>-28</td><td>-8</td>
            </tr>
            <tr>
              <td>Right insula</td>
              <td>340</td><td>3.54</td><td>44</td><td>12</td><td>-8</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(table)
    assert layout.xyz_groups
    assert layout.xyz_groups == [(3, 4, 5)]
    parsed = parse_table_element(table, table_id="t3", caption="Talaraich")
    coords = parsed.union_coords()
    assert (-6.0, -28.0, -8.0) in coords
    assert (44.0, 12.0, -8.0) in coords
    assert (3.6, -6.0, -28.0) not in coords


def test_pmcid_5069650_mni_span_seeds_both_group_windows():
    """PMID 26991559 / PMC5069650 table 2: 4-col MNI spans, no x/y/z leaves."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout, extract_thead_metadata
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th></th>
              <th colspan="4">Patients (n=26)</th>
              <th colspan="4">Controls (n=22)</th>
            </tr>
            <tr>
              <th></th>
              <th colspan="4">MNI Coordinates</th>
              <th colspan="4">MNI Coordinates</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>L PMd</td>
              <td>10.5</td><td>-24</td><td>-14</td><td>66</td>
              <td>10.2</td><td>-58</td><td>-2</td><td>34</td>
            </tr>
            <tr>
              <td>R PMd</td>
              <td>6.5</td><td>58</td><td>2</td><td>34</td>
              <td>5.1</td><td>56</td><td>4</td><td>34</td>
            </tr>
            <tr>
              <td>L SMC</td>
              <td>10.8</td><td>-34</td><td>-14</td><td>62</td>
              <td>10.3</td><td>-4</td><td>-2</td><td>54</td>
            </tr>
          </tbody>
        </table>
        """
    )
    meta = extract_thead_metadata(table)
    payload = [
        {
            "text": cell.text,
            "col_index": cell.col_index,
            "col_span": cell.col_span,
            "row_span": cell.row_span,
            "row_index": cell.row_index,
        }
        for cell in meta.header_cells
    ]
    candidates = extract_xyz_candidates_from_header_cells(
        payload, max_cols=max(meta.max_cols, 9)
    )
    assert candidates
    for group in ((1, 1, 1), (1, 2, 3), (2, 3, 4), (5, 5, 5), (5, 6, 7), (6, 7, 8)):
        assert group in candidates
    layout = analyze_table_layout(table)
    assert layout.mode == TableMode.HEADERS_LABEL
    assert (2, 3, 4) in layout.xyz_groups
    assert (6, 7, 8) in layout.xyz_groups
    assert layout.xyz_group_labels == ["Patients (n=26)", "Controls (n=22)"]
    parsed = parse_table_element(table, table_id="t2", caption="thumb flexion")
    assert parsed.mode == TableMode.HEADERS_LABEL
    assert len(parsed.blocks) == 2
    inners = {block.labels.inner for block in parsed.blocks}
    assert "Patients (n=26)" in inners
    assert "Controls (n=22)" in inners
    coords = parsed.union_coords()
    assert (-24.0, -14.0, 66.0) in coords
    assert (58.0, 2.0, 34.0) in coords
    assert (-58.0, -2.0, 34.0) in coords
    assert (10.5, -24.0, -14.0) not in coords


def test_pmcid_4604250_prefers_mni_peak_over_displacement_xyz():
    """PMID 26189075 / PMC4604250: misaligned x/y/z leaves sit on displacement + voxels."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Clusters</th>
              <th>Group</th>
              <th colspan="2">Mean of Edge Displacement (mm)</th>
              <th>Number of Voxels</th>
              <th>t</th>
              <th>p (peak)</th>
              <th colspan="3">Coordinate of p Peak Voxel (MNI152 mm)</th>
            </tr>
            <tr>
              <th>Mean</th>
              <th>SD</th>
              <th>x</th>
              <th>y</th>
              <th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Right occipital pole</td>
              <td>Schizophrenia</td>
              <td>-0.28</td><td>0.57</td><td>105</td>
              <td>4.38</td><td>.021</td>
              <td>18</td><td>-102</td><td>-12</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(table)
    assert layout.xyz_groups == [(7, 8, 9)]
    parsed = parse_table_element(table, table_id="t0015")
    coords = parsed.union_coords()
    assert (18.0, -102.0, -12.0) in coords
    assert (-0.3, 0.6, 105.0) not in coords
    assert (-0.28, 0.57, 105.0) not in coords


def test_pmcid_3536745_left_right_talairach_skips_zmax_mm3():
    """PMID 23301101 / PMC3536745 table 2: left/right xyz, not zmax/zmean/mm3."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>AREA</th>
              <th colspan="9">Talairach coordinates</th>
            </tr>
            <tr>
              <th></th>
              <th colspan="3">left</th>
              <th colspan="3">right</th>
              <th>zmax</th>
              <th>zmean</th>
              <th>mm3</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>IFG, BA 47</td>
              <td>-43</td><td>33</td><td>0</td>
              <td>-</td><td>-</td><td>-</td>
              <td>4.16</td><td>3.68</td><td>1053</td>
            </tr>
            <tr>
              <td>DLPC, BA 46/9</td>
              <td>-</td><td>-</td><td>-</td>
              <td>43</td><td>22</td><td>27</td>
              <td>4.28</td><td>3.49</td><td>1836</td>
            </tr>
            <tr>
              <td>FuG</td>
              <td>-</td><td>-</td><td>-</td>
              <td>22</td><td>-68</td><td>9</td>
              <td>3.90</td><td>3.20</td><td>351</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(table)
    assert layout.xyz_groups == [(1, 2, 3), (4, 5, 6)]
    parsed = parse_table_element(table, table_id="t002")
    coords = parsed.union_coords()
    assert (-43.0, 33.0, 0.0) in coords
    assert (43.0, 22.0, 27.0) in coords
    assert (22.0, -68.0, 9.0) in coords
    assert (22.0, 27.0, 4.3) not in coords
    assert (22.0, 27.0, 4.28) not in coords


def test_peak_and_zmax_axis_headers_name_one_coordinate():
    assert _axis_letter_from_header("Peak Z") is None
    assert _axis_letter_from_header("Peak Z Value") is None
    assert _axis_letter_from_header("Z-MAX") is None
    assert _axis_letter_from_header("Max Z") is None
    assert _axis_letter_from_header("Max z-score") is None
    assert _axis_letter_from_header("Max Z-stat") is None
    assert _axis_letter_from_header("Maximum Z") is None
    assert _axis_letter_from_header("Max Z(mm)") == "z"
    assert _axis_letter_from_header("Max Z (mm)") == "z"
    assert _axis_letter_from_header("Maximum Z (mm)") == "z"
    assert _axis_letter_from_header("MAX Z (mm)") == "z"
    assert _axis_letter_from_header("Z-MAX X (mm)") == "x"
    assert _axis_letter_from_header("Z-MAX Y (mm)") == "y"
    assert _axis_letter_from_header("Z-MAX Z (mm)") == "z"
    header_cells = [
        {"text": text, "col_index": index, "col_span": 1, "row_span": 1, "row_index": 0}
        for index, text in enumerate(["Peak X", "Peak Y", "Peak Z"])
    ]
    assert extract_xyz_candidates_from_header_cells(header_cells, max_cols=3) == [
        (0, 1, 2)
    ]
    repeated_peak_headers = [
        "Region",
        "Peak x",
        "Peak y",
        "Peak z",
        "t",
        "Peak x",
        "Peak y",
        "Peak z",
    ]
    repeated_cells = [
        {"text": text, "col_index": index, "col_span": 1, "row_span": 1, "row_index": 0}
        for index, text in enumerate(repeated_peak_headers)
    ]
    repeated_groups = extract_xyz_candidates_from_header_cells(
        repeated_cells, max_cols=len(repeated_peak_headers)
    )
    assert (1, 2, 3) in repeated_groups
    assert (5, 6, 7) in repeated_groups


def test_max_z_with_unit_is_the_coordinate_not_the_voxel_column():
    """Max X/Y/Z (mm) is one coordinate. Voxel # and Max z-score stay out."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Contrast</th>
              <th>Regions</th>
              <th>Voxel #</th>
              <th>Max z-score</th>
              <th>Max X(mm)</th>
              <th>Max Y(mm)</th>
              <th>Max Z(mm)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td></td>
              <td>Left superior parietal lobule</td>
              <td>984</td>
              <td>4.28</td>
              <td>− 26</td>
              <td>− 64</td>
              <td>56</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(table)
    assert layout.xyz_groups == [(4, 5, 6)]
    parsed = parse_table_element(table, table_id="t0015")
    assert parsed.union_coords() == {(-26.0, -64.0, 56.0)}


def test_short_xyz_header_row_starts_under_the_coordinate_parent():
    """A short x/y/z row belongs under the one coordinate header above it."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Cluster</th>
              <th>Size</th>
              <th colspan="4">MNI coordinate(center of gravity)</th>
              <th>Tract label</th>
            </tr>
            <tr>
              <th>x</th>
              <th>y</th>
              <th>z</th>
              <th>p-Value</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>#1</td>
              <td>7439</td>
              <td>33.4</td>
              <td>−35.8</td>
              <td>17.8</td>
              <td>0.034</td>
              <td>Inferior longitudinal fasciculus</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(table)
    assert layout.xyz_groups == [(2, 3, 4)]
    parsed = parse_table_element(table, table_id="t0020")
    assert (33.4, -35.8, 17.8) in parsed.union_coords()

    maximum_z_parent = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Region</th>
              <th>Cluster size</th>
              <th colspan="4">Maximum Z MNI coordinates</th>
              <th colspan="2">Pearson r</th>
            </tr>
            <tr>
              <th>x</th>
              <th>y</th>
              <th>z</th>
              <th>MaxZ</th>
              <th>BP group</th>
              <th>Control group</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Precuneus</td>
              <td>1650</td>
              <td>− 4</td>
              <td>− 66</td>
              <td>20</td>
              <td>4.05</td>
              <td>− .331</td>
              <td>.545</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(maximum_z_parent)
    assert layout.xyz_groups == [(2, 3, 4)]
    parsed = parse_table_element(maximum_z_parent, table_id="t0015")
    assert (-4.0, -66.0, 20.0) in parsed.union_coords()


def test_short_xyz_row_stays_put_when_two_coordinate_parents_match():
    """Two coordinate headers can both hold the short row, so do not guess."""
    from lxml import etree

    from src.tables.classify import extract_thead_metadata

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Region</th>
              <th colspan="3">Left MNI coordinates</th>
              <th colspan="3">Right MNI coordinates</th>
            </tr>
            <tr>
              <th>x</th>
              <th>y</th>
              <th>z</th>
            </tr>
          </thead>
        </table>
        """
    )
    x_cell = next(
        cell
        for cell in extract_thead_metadata(table).header_cells
        if cell.text == "x"
    )
    assert x_cell.col_index == 0


def test_coordinate_span_keeps_each_packed_column_except_sd():
    """Left and right cells under one xyz header are both peaks. SD is not."""
    from lxml import etree

    from src.tables.classify import analyze_table_layout
    from src.tables.parse_blocks import parse_table_element

    both_sides = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Region</th>
              <th colspan="2">Coordinate (x, y, z; in mm)</th>
              <th>Voxel level (z-score)</th>
            </tr>
            <tr>
              <th></th>
              <th>LH</th>
              <th>RH</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Parahippocampal gyrus</td>
              <td></td>
              <td>30, −52, −8</td>
              <td>7.47</td>
            </tr>
            <tr>
              <td></td>
              <td>−26, −52, −10</td>
              <td></td>
              <td>5.67</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(both_sides)
    assert (1, 1, 1) in layout.xyz_groups
    assert (2, 2, 2) in layout.xyz_groups
    parsed = parse_table_element(both_sides, table_id="t003")
    assert (30.0, -52.0, -8.0) in parsed.union_coords()
    assert (-26.0, -52.0, -10.0) in parsed.union_coords()

    mean_and_sd = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Structure</th>
              <th colspan="2">Coordinates (X, Y, Z)</th>
            </tr>
            <tr>
              <th></th>
              <th>Mean</th>
              <th>SD</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Left FFG</td>
              <td>−42, −51, −22</td>
              <td>0.6, 1.8, 1.1</td>
            </tr>
          </tbody>
        </table>
        """
    )
    layout = analyze_table_layout(mean_and_sd)
    assert layout.xyz_groups == [(1, 1, 1)]
    parsed = parse_table_element(mean_and_sd, table_id="Tab2")
    assert (-42.0, -51.0, -22.0) in parsed.union_coords()
    assert (0.6, 1.8, 1.1) not in parsed.union_coords()


def test_select_keeps_axis_groups_beside_a_coordinate_header():
    """GE and SE x/y/z stay when a third group sits under Mean coordinates."""
    header_cells = []
    for index, text in enumerate(["Node", "Network"]):
        header_cells.append(
            {"text": text, "col_index": index, "col_span": 1, "row_span": 2, "row_index": 0}
        )
    header_cells.extend(
        [
            {"text": "GE", "col_index": 2, "col_span": 3, "row_span": 1, "row_index": 0},
            {"text": "SE", "col_index": 5, "col_span": 3, "row_span": 1, "row_index": 0},
            {"text": "Mean coordinates", "col_index": 8, "col_span": 3, "row_span": 1, "row_index": 0},
        ]
    )
    for start in (2, 5, 8):
        for offset, axis in enumerate("xyz"):
            header_cells.append(
                {
                    "text": axis.upper(),
                    "col_index": start + offset,
                    "col_span": 1,
                    "row_span": 1,
                    "row_index": 1,
                }
            )
    groups = select_xyz_groups_from_candidates(
        tbody_grid=[[
            "L_M1", "Motor", "", "", "", "", "", "", "-33", "-28", "51",
        ], [
            "SMA", "Motor", "-3", "-25", "50", "-1", "-23", "51", "-2", "-24", "50",
        ]],
        candidates=[(2, 3, 4), (5, 6, 7), (8, 9, 10)],
        header_cells=header_cells,
    )
    assert groups == [(2, 3, 4), (5, 6, 7), (8, 9, 10)]


def test_packed_cell_keeps_every_peak_including_a_glued_minus():
    assert split_all_xyz_triplets("70 −12 −14") == [(70.0, -12.0, -14.0)]
    assert split_xyz_triplet("70 −12 −14") == (70.0, -12.0, -14.0)
    assert split_all_xyz_triplets("54 −48 8 48 −56 0 64 −32 −2") == [
        (54.0, -48.0, 8.0),
        (48.0, -56.0, 0.0),
        (64.0, -32.0, -2.0),
    ]
    assert split_all_xyz_triplets("−62 −10 −8−42 −10 −4−38 −14 12") == [
        (-62.0, -10.0, -8.0),
        (-42.0, -10.0, -4.0),
        (-38.0, -14.0, 12.0),
    ]
    assert extract_all_xyz_from_cells(
        ["region", "54 −48 8 48 −56 0 64 −32 −2"],
        [(1, 1, 1)],
    ) == [
        (54.0, -48.0, 8.0),
        (48.0, -56.0, 0.0),
        (64.0, -32.0, -2.0),
    ]
    assert extract_all_xyz_from_cells(["region", "36,10,-22,"], [(1, 1, 1)]) == []
    assert extract_all_xyz_from_cells(
        ["region", "+12.0, −55.0, +16.0 (+12, −55, +16)"],
        [(1, 1, 1)],
    ) == []
    assert extract_all_xyz_from_cells(["region", "34.5. −72. −10.5"], [(1, 1, 1)]) == []
    assert extract_all_xyz_from_cells(["region", "(48,7,26)a"], [(1, 1, 1)]) == []

