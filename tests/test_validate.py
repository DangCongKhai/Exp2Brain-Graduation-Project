"""Unit tests for NeuroQuery reconcile helpers and parser-trusted override."""

from __future__ import annotations

from pathlib import Path

from src.schemas import BlockLabels, LeafBlock, ParsedTable, TableMode, ValidationStatus
from src.tables.validate import (
    PARSER_TRUSTED_TABLES_RELATIVE,
    apply_parser_trusted_override,
    load_parser_trusted_tables,
    reconcile,
)

REPO = Path(__file__).resolve().parents[1]


def _parsed_with_coords(
    coords: list[tuple[float, float, float]],
) -> ParsedTable:
    return ParsedTable(
        table_id="t1",
        mode=TableMode.HEADERS_LABEL,
        blocks=[
            LeafBlock(
                block_id="patients",
                labels=BlockLabels(inner="Patients (n=26)"),
                coordinates=coords,
            )
        ],
    )


def test_load_parser_trusted_tables_real_mapping():
    trusted = load_parser_trusted_tables(REPO / PARSER_TRUSTED_TABLES_RELATIVE)
    assert (26991559, "hbm23184-tbl-0002") in trusted
    assert (26991559, "hbm23184-tbl-0003") in trusted


def test_load_parser_trusted_tables_skips_blank_rows(tmp_path):
    csv_path = tmp_path / "parser_trusted_tables.csv"
    csv_path.write_text(
        "pmid,table_id,reason\n"
        "\n"
        "26991559,hbm23184-tbl-0002,NQ used Z-score as x\n"
        "   ,   ,   \n"
        "12345,tbl-1,reviewed\n",
        encoding="utf-8",
    )
    trusted = load_parser_trusted_tables(csv_path)
    assert trusted == {
        (26991559, "hbm23184-tbl-0002"),
        (12345, "tbl-1"),
    }


def test_load_parser_trusted_tables_missing_file(tmp_path):
    assert load_parser_trusted_tables(tmp_path / "missing.csv") == frozenset()


def test_parser_trusted_override_forces_exact_match_on_mismatch():
    parsed = _parsed_with_coords([(-24.0, -14.0, 66.0)])
    result = reconcile(parsed, {(10.5, -24.0, -14.0)})
    assert result["status"] == ValidationStatus.MISMATCH.value
    overridden = apply_parser_trusted_override(
        result,
        parsed,
        pmid=26991559,
        table_id="hbm23184-tbl-0002",
        trusted_tables=frozenset({(26991559, "hbm23184-tbl-0002")}),
    )
    assert overridden["status"] == ValidationStatus.EXACT_MATCH.value
    assert overridden["parsed"] == {(-24.0, -14.0, 66.0)}


def test_parser_trusted_override_skips_unknown_tables():
    parsed = _parsed_with_coords([(-24.0, -14.0, 66.0)])
    result = reconcile(parsed, {(10.5, -24.0, -14.0)})
    overridden = apply_parser_trusted_override(
        result,
        parsed,
        pmid=26991559,
        table_id="other-table",
        trusted_tables=frozenset({(26991559, "hbm23184-tbl-0002")}),
    )
    assert overridden["status"] == ValidationStatus.MISMATCH.value


def test_parser_trusted_override_skips_empty_parse():
    parsed = ParsedTable(table_id="t1", mode=TableMode.SINGLE_MAP, blocks=[])
    result = {"status": ValidationStatus.MISMATCH.value}
    overridden = apply_parser_trusted_override(
        result,
        parsed,
        pmid=26991559,
        table_id="hbm23184-tbl-0002",
        trusted_tables=frozenset({(26991559, "hbm23184-tbl-0002")}),
    )
    assert overridden["status"] == ValidationStatus.MISMATCH.value


def test_reconcile_marks_near_match_for_tiny_same_count_deltas():
    parsed = _parsed_with_coords([(45.64, 14.54, 8.64)])
    result = reconcile(parsed, {(45.61, 14.54, 8.64)})
    assert result["status"] == ValidationStatus.EXACT_MATCH.value


def test_reconcile_keeps_large_same_count_deltas_as_mismatch():
    parsed = _parsed_with_coords([(-49.0, -29.0, 36.0)])
    result = reconcile(parsed, {(-49.0, -29.0, -29.0)})
    assert result["status"] == ValidationStatus.MISMATCH.value


def test_reconcile_keeps_more_than_one_extra_peak_as_superset():
    parsed = _parsed_with_coords(
        [
            (10.0, 20.0, 30.0),
            (11.0, 21.0, 31.0),
            (12.0, 22.0, 32.0),
        ]
    )
    result = reconcile(parsed, {(10.0, 20.0, 30.0)})
    assert result["status"] == ValidationStatus.SUPERSET.value


def test_reconcile_accepts_single_extra_peak_as_exact_match():
    parsed = _parsed_with_coords(
        [
            (10.0, 20.0, 30.0),
            (11.0, 21.0, 31.0),
        ]
    )
    result = reconcile(parsed, {(10.0, 20.0, 30.0)})
    assert result["status"] == ValidationStatus.EXACT_MATCH.value
