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


def test_xyz_groups_from_thead_colspan_peak_mni():
    from lxml import etree

    from src.tables.classify import xyz_groups_from_thead_colspans

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Brain region</th>
              <th>Brodmann area</th>
              <th>Volume</th>
              <th>Peak T value</th>
              <th colspan="3">Peak MNI coordinates: x, y, z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Medial frontal gyrus</td><td>10</td><td>5544</td><td>4.46</td>
              <td>0</td><td>50</td><td>-2</td>
            </tr>
          </tbody>
        </table>
        """
    )
    assert xyz_groups_from_thead_colspans(table) == [(4, 5, 6)]
    from src.tables.classify import get_headers

    headers = get_headers(table)
    assert find_xyz_column_groups(
        headers, colspan_xyz_groups=xyz_groups_from_thead_colspans(table)
    ) == [(4, 5, 6)]


def test_xyz_groups_from_thead_axis_leaves_ignore_bogus_yz_colspan():
    """PMID 25830918-style: Y/Z thead cells with colspan=2 still map by start col."""
    from lxml import etree

    from src.tables.classify import (
        classify_table,
        get_headers,
        xyz_groups_from_thead_axis_leaves,
    )
    from src.tables.parse_blocks import parse_table_element

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th rowspan="2">Cluster</th>
              <th colspan="5">MNI Coordinates</th>
              <th rowspan="2">k</th>
              <th rowspan="2">Peak Significance</th>
              <th rowspan="2">Anatomical Region</th>
            </tr>
            <tr>
              <th>X</th>
              <th colspan="2">Y</th>
              <th colspan="2">Z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1</td>
              <td>-2</td>
              <td>-92</td>
              <td colspan="2">4</td>
              <td colspan="2">6617</td>
              <td>6.75</td>
              <td>Occipital pole</td>
            </tr>
          </tbody>
        </table>
        """
    )
    assert xyz_groups_from_thead_axis_leaves(table) == [(1, 2, 4)]
    _mode, _label, groups = classify_table(table)
    assert groups == [(1, 2, 4)]
    parsed = parse_table_element(table, table_id="t1", caption="Peaks")
    assert (-2.0, -92.0, 4.0) in parsed.union_coords()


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
