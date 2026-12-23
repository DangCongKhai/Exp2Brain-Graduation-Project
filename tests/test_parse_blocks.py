"""Golden tests for leaf-block parsing on reference PMC articles."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ids import resolve_tables_xml
from lxml import etree

from src.tables.parse_blocks import (
    extract_table_wrap_notes,
    iter_extracted_tables,
    parse_table_by_id,
    parse_table_element,
    prefer_neuroquery_coords_for_single_map,
)
from src.tables.validate import (
    apply_parser_trusted_override,
    as_coord_set,
    load_parser_trusted_tables,
    reconcile,
)
from src.schemas import (
    BlockLabels,
    ComparisonLabelHint,
    LeafBlock,
    ParsedTable,
    TableMode,
    TableStructureHint,
)

REPO = Path(__file__).resolve().parents[1]
NQ_TSV = REPO / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
MAPPINGS_OK = (REPO / "data/mappings/pmid_pmcid.tsv").exists() and (
    REPO / "data/mappings/pmcid_paths.json"
).exists()


def test_prefer_neuroquery_coords_for_single_map_replaces_peaks():
    parsed = ParsedTable(
        table_id="t1",
        mode=TableMode.SINGLE_MAP,
        blocks=[
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=[(1.0, 2.0, 3.0)],
            )
        ],
        structure_source="heuristic",
    )
    expected = {(-2.0, -92.0, 4.0), (10.0, 20.0, 30.0)}
    updated = prefer_neuroquery_coords_for_single_map(parsed, expected)
    assert updated.union_coords() == as_coord_set(expected)
    assert "neuroquery" in updated.structure_source


def test_prefer_neuroquery_coords_skips_non_single_map_and_empty_expected():
    multi = ParsedTable(
        table_id="t1",
        mode=TableMode.LABEL_SPANS_COL,
        blocks=[
            LeafBlock(
                block_id="a",
                labels=BlockLabels(outer="A vs B"),
                coordinates=[(1.0, 2.0, 3.0)],
            )
        ],
    )
    assert prefer_neuroquery_coords_for_single_map(
        multi, {(-2.0, -92.0, 4.0)}
    ).union_coords() == {(1.0, 2.0, 3.0)}

    single = ParsedTable(
        table_id="t1",
        mode=TableMode.SINGLE_MAP,
        blocks=[
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=[(1.0, 2.0, 3.0)],
            )
        ],
    )
    assert prefer_neuroquery_coords_for_single_map(single, set()).union_coords() == {
        (1.0, 2.0, 3.0)
    }


def _tables_xml(pmid: int) -> Path | None:
    return resolve_tables_xml(pmid, repo_root=REPO)


def _parse(pmid: int, table_id: str):
    path = _tables_xml(pmid)
    if path is None:
        pytest.skip(f"tables.xml not resolved for pmid={pmid}")
    return parse_table_by_id(path, table_id)


def _nq_index():
    from src.inventory import coords_index_from_df, load_neuroquery_coords

    return coords_index_from_df(load_neuroquery_coords(NQ_TSV))


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc3777707_table1_label_spans_row():
    parsed = _parse(24179785, "t0005")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    assert len(parsed.blocks) == 2
    by_id = {b.block_id: b for b in parsed.blocks}
    assert "dev_sta" in by_id
    assert "nov_sta" in by_id
    assert len(by_id["dev_sta"].coordinates) == 6
    assert len(by_id["nov_sta"].coordinates) == 7
    assert len(parsed.union_coords()) == 13


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc3777707_table2_two_level():
    parsed = _parse(24179785, "t0010")
    assert parsed is not None
    assert parsed.mode == TableMode.TWO_LEVEL
    assert len(parsed.blocks) >= 4
    labels = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert ("Controls > ASD", "Dev > Sta") in labels
    assert ("Controls > ASD", "Nov > Sta") in labels
    assert ("ASD > controls", "Dev > Sta") in labels
    assert ("ASD > controls", "Nov > Sta") in labels


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4281542_label_spans_col():
    parsed = _parse(25552613, "BMJOPEN2014006411TB1")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    assert len(parsed.blocks) == 4
    outers = {b.labels.outer for b in parsed.blocks}
    assert outers == {
        "All-Rest",
        "Graphic-Rest",
        "Suffering-Rest",
        "Symbolic-Rest",
    }


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4018444_single_map():
    parsed = _parse(24821143, "pone-0097502-t001")
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].block_id == "default"
    assert len(parsed.blocks[0].coordinates) >= 1


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc2944687_triplet_column():
    parsed = _parse(20660419, "T1")
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert parsed.xyz_groups == [(1, 1, 1)]
    assert (-8.0, 38.0, -16.0) in as_coord_set(parsed.union_coords())


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_reconcile_helper_exact():
    parsed = _parse(24179785, "t0005")
    assert parsed is not None
    expected = parsed.union_coords()
    result = reconcile(parsed, expected)
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_dual_xyz_groups_17566608():
    """Right-hand and Left-hand xyz columns must both be extracted."""
    parsed = _parse(17566608, "tbl1")
    assert parsed is not None
    assert len(parsed.xyz_groups) >= 2
    # Grouping titles like "Temporal derivative" are not map identity, so
    # this is banners of (i)/(ii) subsections rather than two_level.
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    result = reconcile(parsed, _nq_index()[(17566608, "tbl1")])
    assert result["status"] == "exact_match"
    assert (6.0, -20.0, -2.0) in parsed.union_coords()


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_nested_banner_sections_28516421():
    """Consecutive section rows form outer/inner; voxel size is not z."""
    parsed = _parse(28516421, "Tab2")
    assert parsed is not None
    assert parsed.mode == TableMode.TWO_LEVEL
    assert parsed.xyz_groups == [(2, 3, 4)]
    labels = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert ("TD > ASD", "Happiness > anger") in labels
    # The autistic-traits correlation is its own analysis, not a TD > ASD map.
    assert (
        "Autistic traits (ASD group only)",
        "Happiness > disappointment",
    ) in labels
    assert not any(
        outer == "TD > ASD" and inner and "disappointment" in inner
        for outer, inner in labels
    )
    for _x, _y, z in parsed.union_coords():
        assert abs(z) < 150
    result = reconcile(parsed, _nq_index()[(28516421, "Tab2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_rowspan_contrast_28577338():
    """Protocols/Contrasts column uses rowspan — label_spans_row."""
    parsed = _parse(28577338, "Tab2")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    assert parsed.comparison_cols == [0]
    by_inner = {b.labels.inner: b for b in parsed.blocks}
    assert "CONV > WPHF" in by_inner
    assert "WPHF > CONV" in by_inner
    assert len(by_inner["CONV > WPHF"].coordinates) == 4
    assert (-8.0, 4.0, 14.0) in by_inner["CONV > WPHF"].coordinates


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_headers_label_17712786():
    """Contrasts live in header parents of each xyz group; Tesla splits leaves."""
    parsed = _parse(17712786, "tbl5")
    assert parsed is not None
    assert parsed.mode == TableMode.HEADERS_LABEL
    assert len(parsed.xyz_groups) == 4
    keys = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert any(o and "1.5" in o and i and "Words" in i for o, i in keys)
    assert any(o and "3" in o for o, i in keys)
    assert len(parsed.blocks) >= 2
    assert len(parsed.union_coords()) >= 10


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_skip_note_section_17133385():
    """Note banners must not create fake two_level nesting."""
    parsed = _parse(17133385, "tbl2")
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_MAP
    assert any(r["type"] == "note" for r in parsed.row_trace)
    result = reconcile(parsed, _nq_index()[(17133385, "tbl2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_abbreviation_banners_18682729():
    """'(SF-W>AF-W)' merges into prior banner; BA is not a contrast column."""
    parsed = _parse(18682729, "pone-0002868-t001")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    assert parsed.comparison_cols == []
    outers = {b.labels.outer for b in parsed.blocks}
    assert any(o and "Won>Lost" == o for o in outers)
    assert any(o and "SF-W>AF-W" in o and "Smiling" in o for o in outers)
    assert all(b.labels.inner is None for b in parsed.blocks)
    # Must not invent leaves from Brodmann areas
    assert not any(
        b.labels.inner and str(b.labels.inner).isdigit() for b in parsed.blocks
    )
    result = reconcile(parsed, _nq_index()[(18682729, "pone-0002868-t001")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_left_pad_talairach_17764976():
    """Prefer Talairach columns; left-pad short rows so T is not read as z."""
    parsed = _parse(17764976, "tbl3")
    assert parsed is not None
    assert parsed.xyz_groups == [(3, 4, 5)]
    for _x, _y, z in parsed.union_coords():
        assert abs(z) >= 1 or abs(_x) > 1  # not T-values ~3.x as z alone
        assert abs(z) < 100  # T-values as z were ~3–5 with shifted x/y
    result = reconcile(parsed, _nq_index()[(17764976, "tbl3")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc2491646_t2_tx_mm_headers_parse_talairach():
    """T-x/T-y/T-z (mm) leaves must be selected; Magn. must not become x."""
    parsed = _parse(18601726, "T2")
    assert parsed is not None
    assert parsed.xyz_groups == [(1, 2, 3)]
    coords = as_coord_set(parsed.union_coords())
    assert (-18.5, -16.1, -22.2) in coords
    assert (50.8, -0.6, -28.2) in coords
    assert (1.2, -18.5, -16.1) not in coords
    result = reconcile(parsed, _nq_index()[(18601726, "T2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc2697279_t3_xmm_headers_skip_zscore():
    """x/y/z (mm) after Maximum z-score; z-score must not be read as x."""
    parsed = _parse(19365394, "T3")
    assert parsed is not None
    assert parsed.xyz_groups == [(3, 4, 5)]
    coords = as_coord_set(parsed.union_coords())
    assert (-6.0, -28.0, -8.0) in coords
    assert (44.0, 12.0, -8.0) in coords
    assert (3.6, -6.0, -28.0) not in coords
    result = reconcile(parsed, _nq_index()[(19365394, "T3")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc5069650_t2_mni_spans_skip_leading_zscore():
    """4-col MNI spans without x/y/z leaves: use shifted xyz, not z-score+x+y."""
    parsed = _parse(26991559, "hbm23184-tbl-0002")
    assert parsed is not None
    assert parsed.mode == TableMode.HEADERS_LABEL
    assert parsed.xyz_groups == [(2, 3, 4), (6, 7, 8)]
    assert len(parsed.blocks) == 2
    inners = {block.labels.inner for block in parsed.blocks}
    assert any(inner and "Patients" in inner for inner in inners)
    assert any(inner and "Controls" in inner for inner in inners)
    coords = as_coord_set(parsed.union_coords())
    assert (-24.0, -14.0, 66.0) in coords
    assert (58.0, 2.0, 34.0) in coords
    assert (-58.0, -2.0, 34.0) in coords
    assert (10.5, -24.0, -14.0) not in coords
    assert (10.2, -58.0, -2.0) not in coords
    nq_expected = _nq_index()[(26991559, "hbm23184-tbl-0002")]
    result = reconcile(parsed, nq_expected)
    trusted = load_parser_trusted_tables(
        REPO / "data/mappings/parser_trusted_tables.csv"
    )
    overridden = apply_parser_trusted_override(
        result,
        parsed,
        pmid=26991559,
        table_id="hbm23184-tbl-0002",
        trusted_tables=trusted,
    )
    assert overridden["status"] == "exact_match"
    assert (-24.0, -14.0, 66.0) in as_coord_set(parsed.union_coords())
    assert (10.5, -24.0, -14.0) not in as_coord_set(parsed.union_coords())


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc5069650_t3_mni_spans_skip_leading_zscore():
    parsed = _parse(26991559, "hbm23184-tbl-0003")
    assert parsed is not None
    assert parsed.mode == TableMode.HEADERS_LABEL
    assert parsed.xyz_groups == [(2, 3, 4), (6, 7, 8)]
    coords = as_coord_set(parsed.union_coords())
    assert len(coords) >= 20
    assert (-62.0, -28.0, 34.0) in coords
    assert (10.5, -24.0, -14.0) not in coords


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4604250_t2_prefers_mni_peak_over_displacement_xyz():
    """Misaligned x/y/z leaves must not beat Coordinate of p Peak Voxel."""
    parsed = _parse(26189075, "t0010")
    assert parsed is not None
    assert parsed.xyz_groups == [(7, 8, 9)]
    coords = as_coord_set(parsed.union_coords())
    assert (48.0, 52.0, 12.0) in coords
    assert (56.0, 34.0, 18.0) in coords
    assert (-70.0, -44.0, -2.0) in coords
    assert (-0.0, 0.1, 34.0) not in coords
    assert (-0.1, 0.1, 95.0) not in coords


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4604250_t3_prefers_mni_peak_over_displacement_xyz():
    parsed = _parse(26189075, "t0015")
    assert parsed is not None
    assert parsed.xyz_groups == [(7, 8, 9)]
    coords = as_coord_set(parsed.union_coords())
    assert coords == {(18.0, -102.0, -12.0)}


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc3536745_t2_left_right_talairach_skips_zmax_mm3():
    """Left/right xyz groups; zmax/zmean/mm3 must not become a triplet."""
    parsed = _parse(23301101, "pone-0053699-t002")
    assert parsed is not None
    assert parsed.xyz_groups == [(1, 2, 3), (4, 5, 6)]
    coords = as_coord_set(parsed.union_coords())
    assert (-43.0, 33.0, 0.0) in coords
    assert (43.0, 22.0, 27.0) in coords
    assert (22.0, 27.0, 4.3) not in coords
    assert (22.0, 27.0, 4.28) not in coords


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc3600174_t2_rowspan_continuation_keeps_packed_xyz():
    """Hemisphere rowspan must not shift Coordinate (x, y, z mm) on wrap rows."""
    parsed = _parse(23533806, "tab2")
    assert parsed is not None
    assert parsed.xyz_groups == [(3, 3, 3), (6, 6, 6), (9, 9, 9), (12, 12, 12)]
    coords = as_coord_set(parsed.union_coords())
    assert (-66.0, -26.0, 6.0) in coords
    assert (-56.0, -16.0, 2.0) in coords
    assert (56.0, -8.0, 0.0) in coords
    assert (46.0, -20.0, 2.0) in coords
    assert (70.0, -34.0, -2.0) in coords
    assert (-66.0, -38.0, 8.0) in coords


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc5953411_t3_training_and_training_vs_control_are_separate_blocks():
    """Contrast column 'Training' is a leaf even without vs/>."""
    parsed = _parse(27133575, "t0015")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    by_inner = {block.labels.inner: block for block in parsed.blocks}
    assert "Training" in by_inner
    assert "Training vs Control" in by_inner
    assert (64.0, 59.0, 69.0) in by_inner["Training"].coordinates
    assert (34.0, 41.0, 74.0) in by_inner["Training"].coordinates
    assert (22.0, 56.0, 66.0) in by_inner["Training vs Control"].coordinates
    assert (64.0, 59.0, 69.0) not in by_inner["Training vs Control"].coordinates
    assert len(by_inner["Training"].coordinates) == 6
    assert len(by_inner["Training vs Control"].coordinates) == 3


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4780430_t1_left_pads_region_continuation_rows():
    """Omitted SO/OS contrast cells must left-pad so Peak (MNI) stays x,y,z."""
    parsed = _parse(26352468, "t0005")
    assert parsed is not None
    assert parsed.xyz_groups == [(3, 4, 5)]
    coords = as_coord_set(parsed.union_coords())
    assert (-51.0, -6.0, -15.0) in coords
    assert (48.0, -9.0, -12.0) in coords
    assert (51.0, -39.0, 6.0) in coords
    assert (-39.0, 24.0, 15.0) in coords
    assert (36.0, 18.0, 18.0) in coords
    assert (-9.0, -12.0, 3.8) not in coords
    assert (-39.0, 6.0, 2.7) not in coords
    assert (24.0, 15.0, -3.4) not in coords


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4271605_t2_uniform_rows_do_not_shift_packed_xyz():
    """All body rows have 4 tds; Size/(voxels) leftover must not left-pad."""
    parsed = _parse(25566032, "T2")
    assert parsed is not None
    assert parsed.xyz_groups == [(2, 2, 2)]
    coords = as_coord_set(parsed.union_coords())
    assert (-40.0, -86.0, 2.0) in coords
    assert (-10.0, -70.0, 2.0) in coords
    assert (68.0, -34.0, 26.0) in coords
    assert (-32.0, 20.0, -6.0) in coords
    assert len(coords) == 11


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc3615350_t2_than_to_banner_is_its_own_block():
    """'more to faces than to objects' is a contrast, not chrome."""
    parsed = _parse(22535907, "BHS106TB2")
    assert parsed is not None
    by_outer = {block.labels.outer: block for block in parsed.blocks}
    assert "Regions responding more to faces than to objects" in by_outer
    assert (
        "Regions responding more to 25 Hz movies > static phase-scrambled faces"
        in by_outer
    )
    assert len(by_outer["Regions responding more to faces than to objects"].coordinates) == 4


def test_spanning_row_label_backs_up_when_contrast_appears_later():
    """Empty contrast cells inherit one spanning label from rows above / left."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th></th><th>Odor</th><th></th>
              <th>T</th><th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1-sample t-tests, part I all subjects</td>
              <td>FLO</td><td></td>
              <td>4.38</td><td>-30</td><td>16</td><td>10</td>
            </tr>
            <tr>
              <td></td><td></td><td></td>
              <td>4.33</td><td>40</td><td>8</td><td>-8</td>
            </tr>
            <tr>
              <td></td><td>FRU</td><td></td>
              <td>4.20</td><td>-24</td><td>34</td><td>-16</td>
            </tr>
            <tr>
              <td>3-factorial analysis</td>
              <td>FLO</td><td>XG-III vs. CG-III</td>
              <td>3.33</td><td>-32</td><td>38</td><td>-4</td>
            </tr>
            <tr>
              <td></td><td>FRU</td><td>XG-III vs. XG-I</td>
              <td>3.04</td><td>18</td><td>16</td><td>-14</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T3")
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    by_inner = {block.labels.inner: block for block in parsed.blocks}
    assert "FLO" in by_inner
    assert "FRU" in by_inner
    assert "XG-III vs. CG-III" in by_inner
    assert (-30.0, 16.0, 10.0) in by_inner["FLO"].coordinates
    assert (40.0, 8.0, -8.0) in by_inner["FLO"].coordinates
    assert (-24.0, 34.0, -16.0) in by_inner["FRU"].coordinates
    assert (-32.0, 38.0, -4.0) in by_inner["XG-III vs. CG-III"].coordinates
    assert by_inner["FLO"].labels.outer is None


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc5359254_t3_early_rows_use_spanning_odor_labels():
    """PMID 28377697 T3: FLO/FRU/VAN rows must not be dropped before Contrast appears."""
    parsed = _parse(28377697, "T3")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    coords = as_coord_set(parsed.union_coords())
    assert (-30.0, 16.0, 10.0) in coords
    assert (40.0, 8.0, -8.0) in coords
    assert (-24.0, 34.0, -16.0) in coords
    assert (-30.0, -32.0, -10.0) in coords
    assert (-32.0, 38.0, -4.0) in coords
    assert (18.0, 16.0, -14.0) in coords
    assert len(coords) == 21
    by_inner = {block.labels.inner: block for block in parsed.blocks}
    assert "FLO" in by_inner
    assert "FRU" in by_inner
    assert "VAN" in by_inner
    assert len(by_inner["FLO"].coordinates) == 7
    assert len(by_inner["FRU"].coordinates) == 1
    assert len(by_inner["VAN"].coordinates) == 5


_NETWORK_CONTRAST_TABLE = """
<table>
  <thead>
    <tr>
      <th>Anatomical region</th><th>L/R/Bi</th><th>cluster</th>
      <th>z-Score</th><th>p-Value</th><th>MNI (x,y,z)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="6">(A) ANTERIOR DEFAULT MODE NETWORK (aDMN)</td></tr>
    <tr><td colspan="6">(a) SR &gt; HC</td></tr>
    <tr><td colspan="6">—</td></tr>
    <tr><td colspan="6">(b) SR &lt; HC</td></tr>
    <tr><td>Anterior cingulate cortex</td><td>R</td><td>12</td><td>5.71</td>
      <td>&lt;0.001</td><td>9, 42, -3</td></tr>
    <tr><td colspan="6">(B) INFERIOR-POSTERIOR DEFAULT MODE NETWORK (ipDMN)</td></tr>
    <tr><td colspan="6">(b) SR &lt; HC</td></tr>
    <tr><td>Precuneus</td><td>R</td><td>20</td><td>4.20</td>
      <td>&lt;0.001</td><td>6, -54, 30</td></tr>
  </tbody>
</table>
"""


def test_network_banners_are_not_two_level_and_same_contrast_merges():
    """Network chrome is ignored; repeated SR < HC peaks share one leaf."""
    table = etree.fromstring(_NETWORK_CONTRAST_TABLE)
    parsed = parse_table_element(table, table_id="T4")
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    assert len(parsed.blocks) == 1
    block = parsed.blocks[0]
    assert block.labels.outer == "SR < HC"
    assert block.labels.inner is None
    assert (9.0, 42.0, -3.0) in block.coordinates
    assert (6.0, -54.0, 30.0) in block.coordinates


def test_contrast_column_named_condition_is_its_own_block():
    """A Contrast-column value like Training is a leaf even without vs/>."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Contrast</th><th>Region</th>
              <th>Z-Max</th><th>X</th><th>Y</th><th>Z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td rowspan="2">Training</td>
              <td>Precentral Gyrus L</td>
              <td>3.5</td><td>64</td><td>59</td><td>69</td>
            </tr>
            <tr>
              <td>Precentral Gyrus R</td>
              <td>3.2</td><td>27</td><td>56</td><td>63</td>
            </tr>
            <tr>
              <td rowspan="2">Training vs Control</td>
              <td>Precentral Gyrus R</td>
              <td>2.9</td><td>22</td><td>56</td><td>66</td>
            </tr>
            <tr>
              <td>Postcentral Gyrus R</td>
              <td>3.9</td><td>19</td><td>50</td><td>61</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t0015")
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    by_inner = {block.labels.inner: block for block in parsed.blocks}
    assert set(by_inner) == {"Training", "Training vs Control"}
    assert (64.0, 59.0, 69.0) in by_inner["Training"].coordinates
    assert (27.0, 56.0, 63.0) in by_inner["Training"].coordinates
    assert (22.0, 56.0, 66.0) in by_inner["Training vs Control"].coordinates
    assert (19.0, 50.0, 61.0) in by_inner["Training vs Control"].coordinates


def test_network_only_table_is_single_map():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Anatomical region</th><th>L/R/Bi</th><th>MNI (x,y,z)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td colspan="3">(A) ANTERIOR DEFAULT MODE NETWORK (aDMN)</td></tr>
            <tr><td>Medial prefrontal cortex</td><td>Bi</td><td>-6, 45, 0</td></tr>
            <tr><td colspan="3">(B) SALIENCE NETWORK (SN)</td></tr>
            <tr><td>Insula lobe</td><td>R</td><td>36, 18, 0</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T3")
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].block_id == "default"
    assert len(parsed.blocks[0].coordinates) == 2


def test_embedded_contrast_prefix_carries_forward():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Brain regions</th><th>L/R</th><th>BA</th>
              <th>x</th><th>y</th><th>z</th><th>T</th><th>voxel</th>
            </tr>
          </thead>
          <tbody>
            <tr><td colspan="8">PARTICIPANT 1</td></tr>
            <tr>
              <td>1-back Pre &gt; Post Middle temporal gyrus</td>
              <td>R</td><td>37</td><td>66</td><td>-52</td><td>-4</td>
              <td>3.78</td><td>162</td>
            </tr>
            <tr>
              <td>Inferior parietal lobe</td>
              <td>L</td><td>40</td><td>-40</td><td>-50</td><td>48</td>
              <td>4.10</td><td>96</td>
            </tr>
            <tr>
              <td>Post &gt; Pre Inferior frontal gyrus</td>
              <td>L</td><td>45</td><td>-48</td><td>20</td><td>8</td>
              <td>5.00</td><td>80</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(
        table,
        table_id="T2",
        structure_hint=TableStructureHint(
            mode=TableMode.LABEL_SPANS_ROW,
            comparison_cols=[0],
            has_comparison_cols=True,
            xyz_groups=[(3, 4, 5)],
            comparison_labels=[
                ComparisonLabelHint(row=1, label="1-back Pre > Post"),
                ComparisonLabelHint(row=3, label="Post > Pre"),
            ],
            source="llm",
        ),
    )
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    by_inner = {block.labels.inner: block for block in parsed.blocks}
    assert set(by_inner) == {"1-back Pre > Post", "Post > Pre"}
    assert (66.0, -52.0, -4.0) in by_inner["1-back Pre > Post"].coordinates
    assert (-40.0, -50.0, 48.0) in by_inner["1-back Pre > Post"].coordinates
    assert (-48.0, 20.0, 8.0) in by_inner["Post > Pre"].coordinates
    assert all(block.labels.outer is None for block in parsed.blocks)


def test_two_comparison_cols_are_joined_into_one_label():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Task</th><th>Contrast</th><th>Region</th>
              <th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td rowspan="2">1-back</td><td rowspan="2">Pre &gt; Post</td>
              <td>Middle temporal gyrus</td><td>66</td><td>-52</td><td>-4</td>
            </tr>
            <tr>
              <td>Inferior parietal lobe</td><td>-40</td><td>-50</td><td>48</td>
            </tr>
            <tr>
              <td>2-back</td><td>Pre &gt; Post</td>
              <td>Inferior frontal gyrus</td><td>-48</td><td>20</td><td>8</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(
        table,
        table_id="T2cols",
        structure_hint=TableStructureHint(
            mode=TableMode.LABEL_SPANS_ROW,
            comparison_cols=[0, 1],
            has_comparison_cols=True,
            xyz_groups=[(3, 4, 5)],
            source="llm",
        ),
    )
    by_inner = {block.labels.inner: block for block in parsed.blocks}
    assert set(by_inner) == {"1-back Pre > Post", "2-back Pre > Post"}
    assert (66.0, -52.0, -4.0) in by_inner["1-back Pre > Post"].coordinates
    assert (-40.0, -50.0, 48.0) in by_inner["1-back Pre > Post"].coordinates
    assert (-48.0, 20.0, 8.0) in by_inner["2-back Pre > Post"].coordinates


def test_anatomy_inners_do_not_split_a_contrast():
    """Gyrus banners are chrome; CPH<PPH stays one leaf."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">CPH&lt;PPH</td></tr>
            <tr><td colspan="4">Inferior Parietal Lobule (IL)</td></tr>
            <tr><td>IL</td><td>-39</td><td>-39</td><td>45</td></tr>
            <tr><td colspan="4">Postcentral Gyrus (CL)</td></tr>
            <tr><td>CL</td><td>54</td><td>-24</td><td>45</td></tr>
            <tr><td colspan="4">PPH&gt;HC</td></tr>
            <tr><td colspan="4">Premotor cortex (IL)</td></tr>
            <tr><td>IL</td><td>-18</td><td>-12</td><td>78</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t002")
    by_outer = {block.labels.outer: block for block in parsed.blocks}
    assert set(by_outer) == {"CPH<PPH", "PPH>HC"}
    assert all(block.labels.inner is None for block in parsed.blocks)
    assert by_outer["CPH<PPH"].coordinates == [
        (-39.0, -39.0, 45.0),
        (54.0, -24.0, 45.0),
    ]
    assert by_outer["PPH>HC"].coordinates == [(-18.0, -12.0, 78.0)]


def test_region_abbreviation_banners_collapse_to_one_leaf():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">SMA</td></tr>
            <tr><td>SMA</td><td>-8</td><td>-8</td><td>52</td></tr>
            <tr><td colspan="4">SII</td></tr>
            <tr><td>SII</td><td>-48</td><td>-22</td><td>16</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(
        table,
        table_id="T1",
        caption="All movement conditions versus Rest.",
    )
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].labels.outer is None
    assert parsed.blocks[0].labels.inner is None
    assert len(parsed.blocks[0].coordinates) == 2


def test_sign_tail_correlations_are_two_leaves():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">Positive correlations</td></tr>
            <tr><td>Visual cortex</td><td>21</td><td>-70</td><td>-8</td></tr>
            <tr><td colspan="4">Negative correlations</td></tr>
            <tr><td>Precentral gyrus</td><td>-9</td><td>11</td><td>49</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T2")
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].labels.outer is None
    assert len(parsed.blocks[0].coordinates) == 2


def test_hemisphere_banners_collapse_to_one_leaf():
    hemisphere = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">LEFT HEMISPHERE</td></tr>
            <tr><td>IFG</td><td>-48</td><td>20</td><td>22</td></tr>
            <tr><td colspan="4">RIGHT HEMISPHERE</td></tr>
            <tr><td>IFG</td><td>33</td><td>20</td><td>-5</td></tr>
          </tbody>
        </table>
        """
    )
    parsed_hemisphere = parse_table_element(hemisphere, table_id="T1")
    assert len(parsed_hemisphere.blocks) == 1
    assert parsed_hemisphere.blocks[0].labels.outer is None
    assert len(parsed_hemisphere.blocks[0].coordinates) == 2


def test_lettered_banners_use_caption_clauses():
    caption = (
        "(a) Positive regression between hormones and BOLD during Social>Basic. "
        "(b) Negative regression between age and BOLD during Social>Basic."
    )
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">a.</td></tr>
            <tr><td>Temporal cortex</td><td>-42</td><td>-8</td><td>-22</td></tr>
            <tr><td colspan="4">b.</td></tr>
            <tr><td>Medial prefrontal</td><td>-16</td><td>50</td><td>22</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="tbl5", caption=caption)
    assert len(parsed.blocks) == 2
    outers = [block.labels.outer or "" for block in parsed.blocks]
    assert any("hormone" in outer.lower() for outer in outers)
    assert any("age" in outer.lower() for outer in outers)


_TABLES_XML_WITH_FOOT = """\
<?xml version="1.0" encoding="UTF-8"?>
<extracted-tables-set>
  <extracted-table>
    <table-id>t0010</table-id>
    <table-label>Table 1</table-label>
    <table-caption>ALFF differences</table-caption>
    <original-table>
      <table-wrap id="t0010">
        <caption><p>ALFF differences</p></caption>
        <table><tr><td>1</td></tr></table>
        <table-wrap-foot>
          <fn><p>CPI = chronic primary insomnia; HC = healthy controls.</p></fn>
        </table-wrap-foot>
      </table-wrap>
    </original-table>
  </extracted-table>
  <extracted-table>
    <table-id>t0015</table-id>
    <table-label>Table 2</table-label>
    <table-caption>No footnotes</table-caption>
    <original-table>
      <table-wrap id="t0015">
        <caption><p>No footnotes</p></caption>
        <table><tr><td>1</td></tr></table>
      </table-wrap>
    </original-table>
  </extracted-table>
</extracted-tables-set>
"""


def test_iter_extracted_tables_reads_table_wrap_foot(tmp_path):
    path = tmp_path / "tables.xml"
    path.write_text(_TABLES_XML_WITH_FOOT, encoding="utf-8")
    by_id = {item["table_id"]: item for item in iter_extracted_tables(path)}
    assert "CPI = chronic primary insomnia" in by_id["t0010"]["table_notes"]
    assert by_id["t0015"]["table_notes"] == ""


_JATS_TABLES_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<tables>
  <table-wrap id="T1">
    <label>Table 1</label>
    <caption><p>Regions of significant activation in the SPCH &gt; SIL contrast</p></caption>
    <table><tr><td>-59, -33, 9</td></tr></table>
    <table-wrap-foot><p>SPCH &gt; SIL = speech relative to silence.</p></table-wrap-foot>
  </table-wrap>
  <table-wrap id="T2">
    <label>Table 2</label>
    <caption><p>Attachment only</p></caption>
  </table-wrap>
</tables>
"""


def test_iter_extracted_tables_reads_jats_table_wrap(tmp_path):
    path = tmp_path / "tables.xml"
    path.write_text(_JATS_TABLES_XML, encoding="utf-8")
    tables = list(iter_extracted_tables(path))
    assert [item["table_id"] for item in tables] == ["T1"]
    assert tables[0]["table_label"] == "Table 1"
    assert "SPCH > SIL" in (tables[0]["caption"] or "")
    assert "speech relative to silence" in tables[0]["table_notes"]
    assert tables[0]["table_element"] is not None


def test_extract_table_wrap_notes_truncates():
    from lxml import etree as xml_etree

    long_note = "CPI = chronic primary insomnia. " * 80
    raw = (
        "<extracted-table><original-table><table-wrap>"
        f"<table-wrap-foot><fn><p>{long_note}</p></fn></table-wrap-foot>"
        "</table-wrap></original-table></extracted-table>"
    )
    extracted = xml_etree.fromstring(raw)
    notes = extract_table_wrap_notes(extracted)
    assert len(notes) <= 801
    assert notes.endswith("…")


def test_empty_cell_contrast_column_is_label_spans_row():
    """Contrast labels with empty carry-forward, no rowspan, no Contrast header."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Group</th><th>Region</th><th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>AD vs CN</td><td>OFC</td><td>-24</td><td>39</td><td>-21</td></tr>
            <tr><td></td><td>ACC</td><td>-48</td><td>3</td><td>54</td></tr>
            <tr><td>MCI vs CN</td><td>OFC</td><td>-33</td><td>39</td><td>-9</td></tr>
            <tr><td></td><td>POC</td><td>-45</td><td>-78</td><td>12</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t002")
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    by_id = {block.block_id: block for block in parsed.blocks}
    assert "ad_vs_cn" in by_id
    assert "mci_vs_cn" in by_id
    assert len(by_id["ad_vs_cn"].coordinates) == 2
    assert len(by_id["mci_vs_cn"].coordinates) == 2
    assert (-24.0, 39.0, -21.0) in by_id["ad_vs_cn"].coordinates
    assert (-33.0, 39.0, -9.0) in by_id["mci_vs_cn"].coordinates


def test_empty_sibling_banners_are_label_spans_col():
    """A contrast in the first cell plus empty siblings is a section banner."""
    from src.tables.classify import is_section_row

    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Brain regions</th><th>BA</th><th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Regulate CS+ versus Attend CS+ Trials</td>
              <td></td><td></td><td></td>
            </tr>
            <tr>
              <td>Right dACC</td><td></td><td>6</td><td>32</td><td>24</td>
            </tr>
            <tr>
              <td>Right Cuneus</td><td></td><td>12</td><td>-80</td><td>8</td>
            </tr>
            <tr>
              <td>Attend CS+ versus Regulate CS+ Trials</td>
              <td></td><td></td><td></td>
            </tr>
            <tr>
              <td>Right vlPFC</td><td>BA44/45</td><td>-40</td><td>20</td><td>4</td>
            </tr>
          </tbody>
        </table>
        """
    )
    banner = table.xpath(".//tbody/tr")[0]
    assert is_section_row(banner, 4)
    parsed = parse_table_element(table, table_id="pone-0043598-t001")
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    by_outer = {block.labels.outer: block for block in parsed.blocks}
    assert set(by_outer) == {
        "Regulate CS+ versus Attend CS+ Trials",
        "Attend CS+ versus Regulate CS+ Trials",
    }
    assert (6.0, 32.0, 24.0) in by_outer[
        "Regulate CS+ versus Attend CS+ Trials"
    ].coordinates
    assert "Right dACC" not in by_outer


def test_parenthetical_contrast_banners_are_label_spans_col():
    """Allowlisted A>B banners in col 0 still split even when other cells are empty."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th></th><th>BA</th><th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Male (human partner &gt; baseline)</td>
              <td></td><td></td><td></td><td></td>
            </tr>
            <tr>
              <td>L Inferior Frontal Gyrus</td>
              <td>47</td><td>32</td><td>19</td><td>-8</td>
            </tr>
            <tr>
              <td>Male (computer partner &gt; baseline)</td>
              <td></td><td></td><td></td><td></td>
            </tr>
            <tr>
              <td>L Middle Frontal Gyrus</td>
              <td>8</td><td>36</td><td>55</td><td>5</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T2")
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    by_outer = {block.labels.outer: block for block in parsed.blocks}
    assert set(by_outer) == {
        "Male (human partner > baseline)",
        "Male (computer partner > baseline)",
    }
    assert (32.0, 19.0, -8.0) in by_outer["Male (human partner > baseline)"].coordinates
    assert (36.0, 55.0, 5.0) in by_outer["Male (computer partner > baseline)"].coordinates


def test_thead_map_label_seeds_first_span_leaf():
    """First contrast may live in thead; later A>B banners still split the table."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Male (person &gt; computer)</th>
              <th>BA</th><th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>R Superior Frontal Gyrus</td>
              <td>9</td><td>4</td><td>52</td><td>38</td>
            </tr>
            <tr>
              <td>Female (person &gt; computer)</td>
              <td></td><td></td><td></td><td></td>
            </tr>
            <tr>
              <td>L Superior Frontal Gyrus</td>
              <td>10</td><td>12</td><td>59</td><td>23</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T3")
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    by_outer = {block.labels.outer: block for block in parsed.blocks}
    assert set(by_outer) == {
        "Male (person > computer)",
        "Female (person > computer)",
    }
    assert (4.0, 52.0, 38.0) in by_outer["Male (person > computer)"].coordinates
    assert (12.0, 59.0, 23.0) in by_outer["Female (person > computer)"].coordinates


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc2667181_t2_parenthetical_contrasts():
    parsed = _parse(19193204, "T2")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    outers = {block.labels.outer for block in parsed.blocks}
    assert "Male (human partner > baseline)" in outers
    assert "Female (computer partner > baseline)" in outers
    assert len(parsed.blocks) == 4
    result = reconcile(parsed, _nq_index()[(19193204, "T2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc2667181_t3_thead_and_body_contrasts():
    parsed = _parse(19193204, "T3")
    assert parsed is not None
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    outers = {block.labels.outer for block in parsed.blocks}
    assert "Male (person > computer)" in outers
    assert "Female (person > computer)" in outers
    assert any(outer and "Male > female" in outer for outer in outers)
    result = reconcile(parsed, _nq_index()[(19193204, "T3")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4418835_table2_label_spans_row():
    parsed = _parse(25938561, "pone.0126310.t002")
    if parsed is None:
        pytest.skip("tables.xml not resolved for pmid=25938561")
    assert parsed.mode == TableMode.LABEL_SPANS_ROW
    assert len(parsed.blocks) >= 2


def test_midline_banners_are_single_map():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">MIDLINE</td></tr>
            <tr><td>ACC</td><td>1</td><td>12</td><td>48</td></tr>
            <tr><td>PCC</td><td>-4</td><td>-60</td><td>44</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T2")
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].labels.outer is None
    assert (1.0, 12.0, 48.0) in parsed.blocks[0].coordinates


def test_rsn_name_banners_are_single_map():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">SENSORIMOTOR</td></tr>
            <tr><td>Postcentral</td><td>41</td><td>-27</td><td>44</td></tr>
            <tr><td colspan="4">FRONTOPARIETAL (L)</td></tr>
            <tr><td>IPL</td><td>-40</td><td>-50</td><td>48</td></tr>
            <tr><td colspan="4">VISUAL-1</td></tr>
            <tr><td>Calcarine</td><td>2.1</td><td>-74.5</td><td>4.1</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T2")
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert len(parsed.blocks[0].coordinates) == 3


def test_aal_and_cluster_size_column_is_single_map():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td>Frontal_Inf_Tri_L</td><td>-51</td><td>24</td><td>18</td></tr>
            <tr><td>Frontal_Sup_Medial_L</td><td>-3</td><td>57</td><td>21</td></tr>
            <tr><td>CEN (cluster size &gt; 43)</td><td>6</td><td>-12</td><td>39</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="tab2")
    assert parsed.mode == TableMode.SINGLE_MAP
    assert all(block.labels.inner is None for block in parsed.blocks)


def test_cluster_size_and_tvalue_columns_are_not_span_labels():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>Voxels</th><th>x</th><th>y</th><th>z</th><th>t</th></tr>
          </thead>
          <tbody>
            <tr><td>Putamen</td><td rowspan="2">107</td><td>-26</td><td>-10</td><td>0</td>
              <td>&gt;7.80***</td></tr>
            <tr><td>Caudate</td><td>-32</td><td>-8</td><td>4</td><td>4.70***</td></tr>
            <tr><td>Thalamus</td><td>103</td><td>38</td><td>26</td><td>8</td>
              <td>6.64***</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="tbl2")
    assert parsed.mode == TableMode.SINGLE_MAP
    inners = {block.labels.inner for block in parsed.blocks}
    assert "107" not in inners
    assert ">7.80***" not in inners


def test_anatomy_column_with_one_contrast_is_single_map():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td>Pallidum</td><td>-9</td><td>1</td><td>-6</td></tr>
            <tr><td>Tectum</td><td>-5</td><td>-31</td><td>-7</td></tr>
            <tr><td>Connectivity Brainstem: SB&gt;MV</td><td>-14</td><td>-43</td><td>-51</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t001")
    assert parsed.mode == TableMode.SINGLE_MAP


def test_pvalue_and_stat_cells_are_not_inners():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th><th>p</th></tr>
          </thead>
          <tbody>
            <tr><td>Insula</td><td>-40</td><td>1</td><td>9</td><td>0.000029</td></tr>
            <tr><td>IFG</td><td>-28</td><td>-11</td><td>-21</td><td>&lt;0,001</td></tr>
            <tr>
              <td>ACC</td><td>3</td><td>9</td><td>6</td>
              <td>t(176) = 5.92, p &lt; 0.0001</td>
            </tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="T1")
    assert parsed.mode == TableMode.SINGLE_MAP
    assert all(
        block.labels.inner not in {"0.000029", "<0,001", "t(176) = 5.92, p < 0.0001"}
        for block in parsed.blocks
    )


def test_sex_differences_anatomy_inners_are_not_leaves():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td colspan="4">Sex differences</td></tr>
            <tr><td colspan="4">(a) follicular&gt;men</td></tr>
            <tr><td>ACC</td><td>9</td><td>-48</td><td>3</td></tr>
            <tr><td colspan="4">Precentral g.</td></tr>
            <tr><td>Precentral</td><td>57</td><td>6</td><td>39</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t004")
    inners = {block.labels.inner for block in parsed.blocks}
    assert "Precentral g." not in inners
    outers = {block.labels.outer for block in parsed.blocks}
    assert "follicular>men" in " ".join(o or "" for o in outers) or any(
        "follicular" in (block.labels.outer or "") for block in parsed.blocks
    )


def test_coord_parent_span_with_missing_y_leaf_still_parses():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Contrast</th>
              <th colspan="3">Peak MNI coordinates</th>
              <th>Region</th>
            </tr>
            <tr>
              <th></th><th>x</th><th></th><th>z</th><th></th>
            </tr>
          </thead>
          <tbody>
            <tr><td>AD vs CN</td><td>-8</td><td>-14</td><td>34</td><td>Cingulate</td></tr>
            <tr><td></td><td>-34</td><td>20</td><td>40</td><td>Precentral</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="missing-y")
    assert parsed.xyz_groups == [(1, 2, 3)]
    coords = as_coord_set(parsed.union_coords())
    assert (-8.0, -14.0, 34.0) in coords
    assert (-34.0, 20.0, 40.0) in coords


def test_wide_xyz_span_with_packed_triplets_is_parsed_conservatively():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Size</th><th>p</th><th colspan="5">x,y,z</th>
            </tr>
          </thead>
          <tbody>
            <tr><td colspan="7">Realistic (p &lt; .001, unc.)</td></tr>
            <tr><td>703</td><td>1.000</td><td>-8 -14 34</td><td>Right</td><td>Limbic</td><td>Cingulate</td><td>BA 23</td></tr>
            <tr><td>117</td><td>0.000</td><td>-34 20 40</td><td>Left</td><td>Frontal</td><td>Precentral</td><td>BA 9</td></tr>
            <tr><td>255</td><td>0.001</td><td>64 20 4</td><td>Right</td><td>Frontal</td><td>Inferior frontal</td><td>BA 45</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="packed-span")
    assert parsed.xyz_groups == [(2, 2, 2)]
    coords = as_coord_set(parsed.union_coords())
    assert (-8.0, -14.0, 34.0) in coords
    assert (-34.0, 20.0, 40.0) in coords
    assert (64.0, 20.0, 4.0) in coords


def test_wide_xyz_span_prefers_dominant_alignment_without_row_rescue():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Size</th><th>p</th><th colspan="5">x,y,z</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>703</td><td>1.000</td><td>-8</td><td>-14</td><td>34</td><td>Right</td><td>Limbic</td></tr>
            <tr><td>117</td><td>0.000</td><td>-34</td><td>20</td><td>40</td><td>Left</td><td>Frontal</td></tr>
            <tr><td>255</td><td>0.001</td><td>Right</td><td>64</td><td>20</td><td>4</td><td>Frontal</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="drifted-row")
    assert parsed.xyz_groups == [(2, 3, 4)]
    coords = as_coord_set(parsed.union_coords())
    # Dominant alignment rows are parsed; shifted row is intentionally ignored.
    assert (-8.0, -14.0, 34.0) in coords
    assert (-34.0, 20.0, 40.0) in coords
    assert (64.0, 20.0, 4.0) not in coords


def test_statistic_label_column_demotes_to_one_single_map():
    """Z-scores and voxel counts are not map names, but the peaks stay."""
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Z; k</th><th>x</th><th>y</th><th>z</th></tr>
          </thead>
          <tbody>
            <tr><td>Inf \u204e\u204e</td><td>-44</td><td>-44</td><td>-16</td></tr>
            <tr><td>3.6; 91</td><td>-50</td><td>16</td><td>8</td></tr>
            <tr><td>(ns)</td><td>-42</td><td>6</td><td>46</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(
        table,
        table_id="tbl2",
        structure_hint=TableStructureHint(
            mode=TableMode.LABEL_SPANS_ROW,
            comparison_cols=[0],
            has_comparison_cols=True,
            xyz_groups=[(1, 2, 3)],
            source="llm",
        ),
    )
    assert parsed.mode == TableMode.SINGLE_MAP
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].labels.outer is None
    assert parsed.blocks[0].labels.inner is None
    assert parsed.blocks[0].coordinates == [
        (-44.0, -44.0, -16.0),
        (-50.0, 16.0, 8.0),
        (-42.0, 6.0, 46.0),
    ]
    assert any(
        item.get("type") == "demoted_single_map" for item in parsed.row_trace
    )


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4670482_t2_anatomy_rows_do_not_become_inner_labels():
    """Anatomy entries in the comparison column should not split extra leaves."""
    parsed = _parse(25648705, "hbm22755-tbl-0002")
    assert parsed is not None
    outers = {block.labels.outer or "" for block in parsed.blocks}
    assert "Novel > Standard" in outers
    assert "Neutral > Standard" in outers
    assert "R fusiform gyrusa" not in outers
    assert "L fusiform gyrusa" not in outers
    assert "L postcentral gyrusa" not in outers
    assert "R anterior cingulated (extending to posterior region)" not in outers
    assert "L culmen" not in outers


def test_parenthetical_coordinate_is_not_a_section_banner():
    from src.tables.classify import is_section_row

    coordinate = etree.fromstring(
        "<tr><td></td><td></td><td></td><td></td><td>(30, -74, 28)</td></tr>"
    )
    alias = etree.fromstring(
        "<tr><td>(SF-W&gt;AF-W)</td><td></td><td></td><td></td></tr>"
    )
    assert is_section_row(coordinate, 5) is False
    assert is_section_row(alias, 4) is True


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_recovered_exact_tables_match_neuroquery():
    from src.tables.validate import reconcile

    expected = _nq_index()
    cases = [
        (23033990, "T3"),
        (28356560, "Tab1"),
        (28760866, "T1"),
        (25749359, "pone.0120398.t001"),
    ]
    for pmid, table_id in cases:
        parsed = _parse(pmid, table_id)
        assert parsed is not None
        result = reconcile(parsed, expected[(pmid, table_id)])
        assert result["status"] == "exact_match", (pmid, table_id, result["status"])


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_printed_coordinates_are_kept_when_neuroquery_shifted_a_column():
    parsed = _parse(23667541, "pone-0062911-t002")
    assert parsed is not None
    coords = parsed.union_coords()
    assert (-21.0, -3.0, -24.0) in coords
    assert (-21.0, -21.0, -3.0) not in coords
    printed = _parse(24098513, "pone-0076488-t005")
    assert printed is not None
    printed_coords = printed.union_coords()
    assert (22.0, -6.0, -34.0) in printed_coords
    assert (-6.0, -6.0, -34.0) not in printed_coords


def test_select_extracted_table_prefers_the_id_over_a_repeated_label():
    from src.tables.parse_blocks import select_extracted_table

    tables = [
        {"table_id": "T1a", "table_label": "(a)"},
        {"table_id": "T2a", "table_label": "(a)"},
    ]
    selected = select_extracted_table(
        tables, table_id="T2a", table_name="(a)"
    )
    assert selected["table_id"] == "T2a"
    fallback = select_extracted_table(
        [{"table_id": "T1", "table_label": "Table 1"}],
        table_id="missing",
        table_name="Table 1",
    )
    assert fallback["table_id"] == "T1"


def test_select_extracted_table_matches_unique_normalized_labels():
    from src.tables.parse_blocks import select_extracted_table

    nbsp_match = select_extracted_table(
        [{"table_id": "T1", "table_label": "Table 1"}],
        table_id="t0005",
        table_name="Table\xa01",
    )
    assert nbsp_match["table_id"] == "T1"

    for xml_label in ("Table 2:", "Table-2", "Table.2"):
        selected = select_extracted_table(
            [{"table_id": "T2", "table_label": xml_label}],
            table_id="t0010",
            table_name="Table 2",
        )
        assert selected["table_id"] == "T2"

    roman_match = select_extracted_table(
        [{"table_id": "T1", "table_label": "Table I"}],
        table_id="t0005",
        table_name="Table 1",
    )
    assert roman_match["table_id"] == "T1"

    panel_spelling = select_extracted_table(
        [{"table_id": "T3", "table_label": "Table 2.B"}],
        table_id="t0015",
        table_name="Table 2B",
    )
    assert panel_spelling["table_id"] == "T3"

    appendix_match = select_extracted_table(
        [{"table_id": "T5", "table_label": "Table A 5"}],
        table_id="t0025",
        table_name="Table A.5",
    )
    assert appendix_match["table_id"] == "T5"


def test_select_extracted_table_refuses_ambiguous_or_nearby_labels():
    from src.tables.parse_blocks import select_extracted_table

    assert (
        select_extracted_table(
            [{"table_id": "T3", "table_label": "Table 2a"}],
            table_id="tbl2",
            table_name="Table 2",
        )
        is None
    )
    assert (
        select_extracted_table(
            [{"table_id": "T3", "table_label": "Table 3"}],
            table_id="t0015",
            table_name="Table 3a",
        )
        is None
    )
    assert (
        select_extracted_table(
            [
                {"table_id": "T1", "table_label": "Table 1"},
                {"table_id": "T2", "table_label": "Table 1"},
            ],
            table_id="tbl1",
            table_name="Table 1",
        )
        is None
    )
    assert (
        select_extracted_table(
            [
                {"table_id": "T1", "table_label": "Table 1"},
                {"table_id": "T2", "table_label": "Table 2"},
                {"table_id": "T3", "table_label": "Table 3"},
                {"table_id": "T4", "table_label": "Table 5"},
            ],
            table_id="t0020",
            table_name="Table 4",
        )
        is None
    )
    assert (
        select_extracted_table(
            [
                {"table_id": "T5", "table_label": "Table 5"},
                {"table_id": "T6", "table_label": "Table 5"},
            ],
            table_id="tbl6",
            table_name="Table 6",
        )
        is None
    )
    assert (
        select_extracted_table(
            [{"table_id": "T1", "table_label": "Table A.1"}],
            table_id="tbl1",
            table_name="Table 1",
        )
        is None
    )
    assert (
        select_extracted_table(
            [{"table_id": "T1", "table_label": "Table"}],
            table_id="t0005",
            table_name="Table 1",
        )
        is None
    )
    assert (
        select_extracted_table(
            [{"table_id": "T10", "table_label": "Table 10"}],
            table_id="t0005",
            table_name="Table 1",
        )
        is None
    )


def _extracted_table(table_id: str, table_label: str) -> dict:
    return {
        "table_id": table_id,
        "table_label": table_label,
        "table_element": None,
        "caption": None,
        "table_notes": "",
    }


def test_two_neuroquery_ids_for_one_xml_table_make_one_parse_job():
    from src.pipeline import group_ready_rows_for_paper

    jobs = group_ready_rows_for_paper(
        [
            {
                "pmid": 22569101,
                "pmcid": 3407313,
                "table_id": "T2",
                "table_name": "Table 2",
            },
            {
                "pmid": 22569101,
                "pmcid": 3407313,
                "table_id": "tbl0010",
                "table_name": "Table 2",
            },
        ],
        [_extracted_table("T2", "Table 2")],
    )

    assert len(jobs) == 1
    assert jobs[0].xml_table_id == "T2"
    assert jobs[0].unmatched is False
    assert jobs[0].neuroquery_table_ids == ["T2", "tbl0010"]


def test_unmatched_neuroquery_id_stays_a_missing_xml_table():
    from src.pipeline import group_ready_rows_for_paper

    jobs = group_ready_rows_for_paper(
        [
            {
                "pmid": 1,
                "pmcid": 2,
                "table_id": "tbl9",
                "table_name": "Table 9",
            }
        ],
        [_extracted_table("T1", "Table 1")],
    )

    assert len(jobs) == 1
    assert jobs[0].unmatched is True
    assert jobs[0].xml_table_id == "tbl9"
    assert jobs[0].neuroquery_table_ids == ["tbl9"]


def test_best_neuroquery_listing_prefers_the_parsed_peak_match():
    from src.pipeline import choose_best_neuroquery_listing

    parsed = ParsedTable(
        table_id="T3",
        mode=TableMode.SINGLE_MAP,
        blocks=[
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=[(46.0, 4.0, 20.0), (-4.0, -46.0, 4.0)],
            )
        ],
    )
    chosen = choose_best_neuroquery_listing(
        parsed,
        [
            ("T3", {(2.98, 54.0, -46.0), (46.0, 4.0, 20.0)}),
            ("t0015", {(46.0, 4.0, 20.0), (-4.0, -46.0, 4.0)}),
        ],
        xml_table_id="T3",
    )
    assert chosen == "t0015"


def test_identical_neuroquery_listings_validate_as_one_exact_match():
    from src.pipeline import choose_best_neuroquery_listing

    peaks = {(-6.0, -101.0, -4.0), (29.0, -76.0, -8.0)}
    parsed = ParsedTable(
        table_id="T2",
        mode=TableMode.SINGLE_MAP,
        blocks=[
            LeafBlock(
                block_id="default",
                labels=BlockLabels(),
                coordinates=sorted(peaks),
            )
        ],
    )
    chosen = choose_best_neuroquery_listing(
        parsed,
        [("T2", peaks), ("tbl0010", peaks)],
        xml_table_id="T2",
    )
    result = reconcile(parsed, peaks)
    assert chosen == "T2"
    assert result["status"] == "exact_match"


def test_statistic_column_with_contrast_like_values_is_not_a_label_column():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>ROIs</th><th>Vol mm3</th><th>Talairach coord. x y z</th>
                <th>Side effect</th></tr>
          </thead>
          <tbody>
            <tr><td>Precuneus</td><td>569</td><td>4 -60 30</td><td>13.9* (R&gt;L)</td></tr>
            <tr><td>Cingulate</td><td>412</td><td>4 21 44</td><td>10.8* (R&gt;L)</td></tr>
            <tr><td>Insula</td><td>300</td><td>46 -31 32</td><td>13.4* (R&gt;L)</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t004")
    labels = {block.labels.inner for block in parsed.blocks}
    assert not any(label and "R>L" in label for label in labels)
    assert not any(label and label[0].isdigit() for label in labels)


def test_contrast_banner_with_degrees_of_freedom_cell_still_splits_blocks():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr><th>Contrasts and regions</th><th colspan="3">Talairach coordinates</th>
                <th>Volume (mm3)</th><th>Maximum t</th></tr>
          </thead>
          <tbody>
            <tr><td>Sequence&gt;Control (all subjects)</td><td></td><td></td><td></td><td></td><td>t(21)</td></tr>
            <tr><td>Right precuneus (BA7)</td><td>21</td><td>-62</td><td>49</td><td>2698</td><td>6.12</td></tr>
            <tr><td>Right SMA (BA6)</td><td>24</td><td>-14</td><td>53</td><td>730</td><td>5.29</td></tr>
            <tr><td>Sequence&gt;Control (Global&gt;Incremental)</td><td></td><td></td><td></td><td></td><td>t(10)</td></tr>
            <tr><td>Right STG (BA21)</td><td>54</td><td>-22</td><td>-2</td><td>830</td><td>3.84</td></tr>
          </tbody>
        </table>
        """
    )
    parsed = parse_table_element(table, table_id="t002")
    assert parsed.mode == TableMode.LABEL_SPANS_COL
    assert [block.labels.outer for block in parsed.blocks] == [
        "Sequence>Control (all subjects)",
        "Sequence>Control (Global>Incremental)",
    ]
    assert [len(block.coordinates) for block in parsed.blocks] == [2, 1]


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_nested_banners_keep_group_headings_24348371():
    parsed = _parse(24348371, "TA1")
    assert parsed is not None
    labels = {(block.labels.outer, block.labels.inner) for block in parsed.blocks}
    assert labels == {
        ("EXPERTS", "Chess minus random chess"),
        ("EXPERTS", "Random chess minus chess"),
        ("LESS EXPERIENCED PLAYERS", "Random chess minus chess"),
        ("EXPERT > LESS EXPERIENCED PLAYERS", "Chess minus random chess"),
        ("EXPERT > LESS EXPERIENCED PLAYERS", "Random chess minus chess"),
    }


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_nested_banners_do_not_use_region_names_27670428():
    parsed = _parse(27670428, "Tab2")
    assert parsed is not None
    labels = [(block.labels.outer, block.labels.inner) for block in parsed.blocks]
    assert labels == [
        ("EM vs. NC", "EM<NC"),
        ("CM vs. NC", "CM<NC"),
        ("MOH + CMvs. NC", "MOH + CM>NC"),
    ]


def test_header_words_that_only_start_like_statistics_do_not_block_labels():
    from src.tables.classify import _header_blocks_label_column

    assert _header_blocks_label_column("t-contrast") is False
    assert _header_blocks_label_column("Voxel-based cortical thickness analysis") is False
    assert _header_blocks_label_column("F value (best>worst blocks)") is True
    assert _header_blocks_label_column("Vol mm3") is True

