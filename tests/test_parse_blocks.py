"""Golden tests for leaf-block parsing on reference PMC articles."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.schemas import TableMode
from src.tables.parse_blocks import parse_table_by_id
from src.tables.validate import as_coord_set, reconcile

REPO = Path(__file__).resolve().parents[1]
ARTICLES = (
    REPO
    / "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050/articles"
)


def _tables(pmcid: str, bucket: str) -> Path:
    return ARTICLES / bucket / f"pmcid_{pmcid}" / "tables" / "tables.xml"


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc3777707_table1_contrast_spans_row():
    parsed = parse_table_by_id(_tables("3777707", "1f7"), "t0005")
    assert parsed is not None
    assert parsed.mode == TableMode.CONTRAST_SPANS_ROW
    assert len(parsed.blocks) == 2
    by_id = {b.block_id: b for b in parsed.blocks}
    assert "dev_sta" in by_id
    assert "nov_sta" in by_id
    assert len(by_id["dev_sta"].coordinates) == 6
    assert len(by_id["nov_sta"].coordinates) == 7
    assert len(parsed.union_coords()) == 13


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc3777707_table2_two_level():
    parsed = parse_table_by_id(_tables("3777707", "1f7"), "t0010")
    assert parsed is not None
    assert parsed.mode == TableMode.TWO_LEVEL
    assert len(parsed.blocks) >= 4
    labels = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert ("Controls > ASD", "Dev > Sta") in labels
    assert ("Controls > ASD", "Nov > Sta") in labels
    assert ("ASD > controls", "Dev > Sta") in labels
    assert ("ASD > controls", "Nov > Sta") in labels


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc4281542_contrast_spans_col():
    parsed = parse_table_by_id(
        _tables("4281542", "550"), "BMJOPEN2014006411TB1"
    )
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


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc4018444_single_contrast():
    parsed = parse_table_by_id(
        _tables("4018444", "0a2"), "pone-0097502-t001"
    )
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_CONTRAST
    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].block_id == "default"
    assert len(parsed.blocks[0].coordinates) >= 1


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc2944687_triplet_column():
    parsed = parse_table_by_id(_tables("2944687", "1f3"), "T1")
    assert parsed is not None
    assert parsed.mode == TableMode.SINGLE_CONTRAST
    assert len(parsed.blocks) == 1
    assert parsed.xyz_cols == (1, 1, 1)
    assert (-8.0, 38.0, -16.0) in as_coord_set(parsed.union_coords())


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_reconcile_helper_exact():
    parsed = parse_table_by_id(_tables("3777707", "1f7"), "t0005")
    assert parsed is not None
    expected = parsed.union_coords()
    result = reconcile(parsed, expected)
    assert result["status"] == "exact_match"


QUARANTINE = REPO / "data/quarantine"


@pytest.mark.skipif(
    not (QUARANTINE / "17566608_tbl1/tables.xml").exists(),
    reason="quarantine fixture missing",
)
def test_dual_xyz_groups_17566608():
    """Right-hand and Left-hand xyz columns must both be extracted."""
    from src.inventory import coords_index_from_df, load_neuroquery_coords

    parsed = parse_table_by_id(QUARANTINE / "17566608_tbl1/tables.xml", "tbl1")
    assert parsed is not None
    assert len(parsed.xyz_groups) >= 2
    assert parsed.mode == TableMode.TWO_LEVEL
    idx = coords_index_from_df(
        load_neuroquery_coords(
            REPO / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
        )
    )
    result = reconcile(parsed, idx[(17566608, "tbl1")])
    assert result["status"] == "exact_match"
    assert (6.0, -20.0, -2.0) in parsed.union_coords()  # left-hand peak


@pytest.mark.skipif(
    not (QUARANTINE / "28516421_Tab2/tables.xml").exists(),
    reason="quarantine fixture missing",
)
def test_nested_banner_sections_28516421():
    """Consecutive section rows form outer/inner; voxel size is not z."""
    from src.inventory import coords_index_from_df, load_neuroquery_coords

    parsed = parse_table_by_id(QUARANTINE / "28516421_Tab2/tables.xml", "Tab2")
    assert parsed is not None
    assert parsed.mode == TableMode.TWO_LEVEL
    assert parsed.xyz_groups == [(2, 3, 4)]
    labels = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert ("TD > ASD", "Happiness > anger") in labels
    assert (
        "Autistic traits (ASD group only)",
        "Happiness > anger",
    ) in labels
    for x, y, z in parsed.union_coords():
        assert abs(z) < 150
    idx = coords_index_from_df(
        load_neuroquery_coords(
            REPO / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
        )
    )
    result = reconcile(parsed, idx[(28516421, "Tab2")])
    assert result["status"] == "exact_match"


@pytest.mark.skipif(
    not (QUARANTINE / "28577338_Tab2/tables.xml").exists(),
    reason="quarantine fixture missing",
)
def test_rowspan_contrast_28577338():
    """Protocols/Contrasts column uses rowspan — contrast_spans_row."""
    parsed = parse_table_by_id(QUARANTINE / "28577338_Tab2/tables.xml", "Tab2")
    assert parsed is not None
    assert parsed.mode == TableMode.CONTRAST_SPANS_ROW
    assert parsed.comparison_col == 0
    by_inner = {b.labels.inner: b for b in parsed.blocks}
    assert "CONV > WPHF" in by_inner
    assert "WPHF > CONV" in by_inner
    assert len(by_inner["CONV > WPHF"].coordinates) == 4
    assert (-8.0, 4.0, 14.0) in by_inner["CONV > WPHF"].coordinates


@pytest.mark.skipif(
    not (QUARANTINE / "17712786_tbl2/tables.xml").exists(),
    reason="quarantine fixture missing",
)
def test_headers_contrast_17712786():
    """Contrasts live in header parents of each xyz group; Tesla splits leaves."""
    parsed = parse_table_by_id(QUARANTINE / "17712786_tbl2/tables.xml", "tbl5")
    assert parsed is not None
    assert parsed.mode == TableMode.HEADERS_CONTRAST
    assert len(parsed.xyz_groups) == 4
    # Field strength is outer; contrast is inner
    keys = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert any(o and "1.5" in o and i and "Words" in i for o, i in keys)
    assert any(o and "3" in o for o, i in keys)
    assert len(parsed.blocks) >= 2
    assert len(parsed.union_coords()) >= 10
