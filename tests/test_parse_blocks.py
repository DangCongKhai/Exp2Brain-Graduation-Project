"""Golden tests for leaf-block parsing on reference PMC articles."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ids import resolve_tables_xml
from src.schemas import TableMode
from src.tables.parse_blocks import parse_table_by_id
from src.tables.validate import as_coord_set, reconcile

REPO = Path(__file__).resolve().parents[1]
NQ_TSV = REPO / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
MAPPINGS_OK = (REPO / "data/mappings/pmid_pmcid.tsv").exists() and (
    REPO / "data/mappings/pmcid_paths.json"
).exists()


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
def test_pmc3777707_table1_contrast_spans_row():
    parsed = _parse(24179785, "t0005")
    assert parsed is not None
    assert parsed.mode == TableMode.CONTRAST_SPANS_ROW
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
def test_pmc4281542_contrast_spans_col():
    parsed = _parse(25552613, "BMJOPEN2014006411TB1")
    assert parsed is not None
    assert parsed.mode == TableMode.CONTRAST_SPANS_COL
    assert len(parsed.blocks) == 4
    outers = {b.labels.outer for b in parsed.blocks}
    assert outers == {
        "All-Rest",
        "Graphic-Rest",
        "Suffering-Rest",
        "Symbolic-Rest",
    }


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc4018444_single_contrast():
    parsed = _parse(24821143, "pone-0097502-t001")
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_CONTRAST
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].block_id == "default"
    assert len(parsed.blocks[0].coordinates) >= 1


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_pmc2944687_triplet_column():
    parsed = _parse(20660419, "T1")
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_CONTRAST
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
    assert parsed.mode == TableMode.TWO_LEVEL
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
    assert (
        "Autistic traits (ASD group only)",
        "Happiness > anger",
    ) in labels
    for _x, _y, z in parsed.union_coords():
        assert abs(z) < 150
    result = reconcile(parsed, _nq_index()[(28516421, "Tab2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_rowspan_contrast_28577338():
    """Protocols/Contrasts column uses rowspan — contrast_spans_row."""
    parsed = _parse(28577338, "Tab2")
    assert parsed is not None
    assert parsed.mode == TableMode.CONTRAST_SPANS_ROW
    assert parsed.comparison_col == 0
    by_inner = {b.labels.inner: b for b in parsed.blocks}
    assert "CONV > WPHF" in by_inner
    assert "WPHF > CONV" in by_inner
    assert len(by_inner["CONV > WPHF"].coordinates) == 4
    assert (-8.0, 4.0, 14.0) in by_inner["CONV > WPHF"].coordinates


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_headers_contrast_17712786():
    """Contrasts live in header parents of each xyz group; Tesla splits leaves."""
    parsed = _parse(17712786, "tbl5")
    assert parsed is not None
    assert parsed.mode == TableMode.HEADERS_CONTRAST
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
    assert parsed.mode == TableMode.CONTRAST_SPANS_COL
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].labels.outer and "TLE" in parsed.blocks[0].labels.outer
    assert parsed.blocks[0].labels.inner is None
    assert any(r["type"] == "note" for r in parsed.row_trace)
    result = reconcile(parsed, _nq_index()[(17133385, "tbl2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(not MAPPINGS_OK, reason="pmid/pmcid mappings not present")
def test_abbreviation_banners_18682729():
    """'(SF-W>AF-W)' merges into prior banner; BA is not a contrast column."""
    parsed = _parse(18682729, "pone-0002868-t001")
    assert parsed is not None
    assert parsed.mode == TableMode.CONTRAST_SPANS_COL
    assert parsed.comparison_col is None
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
