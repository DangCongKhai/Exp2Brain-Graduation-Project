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
def test_pmc3777707_table1_carry_forward():
    parsed = parse_table_by_id(_tables("3777707", "1f7"), "t0005")
    assert parsed is not None
    assert parsed.mode == TableMode.COMPARISON_CARRY_FORWARD
    assert len(parsed.blocks) == 2
    by_id = {b.block_id: b for b in parsed.blocks}
    assert "dev_sta" in by_id
    assert "nov_sta" in by_id
    assert len(by_id["dev_sta"].coordinates) == 6
    assert len(by_id["nov_sta"].coordinates) == 7
    assert len(parsed.union_coords()) == 13


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc3777707_table2_multi_level():
    parsed = parse_table_by_id(_tables("3777707", "1f7"), "t0010")
    assert parsed is not None
    assert parsed.mode == TableMode.MULTI_LEVEL
    assert len(parsed.blocks) >= 4
    labels = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert ("Controls > ASD", "Dev > Sta") in labels
    assert ("Controls > ASD", "Nov > Sta") in labels
    assert ("ASD > controls", "Dev > Sta") in labels
    assert ("ASD > controls", "Nov > Sta") in labels


@pytest.mark.skipif(not ARTICLES.exists(), reason="pubget articles not present")
def test_pmc4281542_section_rows():
    parsed = parse_table_by_id(
        _tables("4281542", "550"), "BMJOPEN2014006411TB1"
    )
    assert parsed is not None
    assert parsed.mode == TableMode.SECTION_ROWS_ONLY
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
    assert parsed.mode == TableMode.MULTI_LEVEL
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
    assert parsed.mode == TableMode.MULTI_LEVEL
    assert parsed.xyz_groups == [(2, 3, 4)]
    labels = {(b.labels.outer, b.labels.inner) for b in parsed.blocks}
    assert ("TD > ASD", "Happiness > anger") in labels
    assert (
        "Autistic traits (ASD group only)",
        "Happiness > anger",
    ) in labels
    # Voxel counts must not appear as z
    for x, y, z in parsed.union_coords():
        assert abs(z) < 150
    idx = coords_index_from_df(
        load_neuroquery_coords(
            REPO / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
        )
    )
    result = reconcile(parsed, idx[(28516421, "Tab2")])
    assert result["status"] == "exact_match"
