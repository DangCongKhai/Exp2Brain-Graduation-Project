"""Tests for parse inventory before/after diff."""

from __future__ import annotations

import json
from pathlib import Path

from src.tables.regression import compare_parse_inventories, write_parse_diff


def _write_inv(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def test_compare_parse_inventories(tmp_path: Path):
    baseline = tmp_path / "before.jsonl"
    current = tmp_path / "after.jsonl"
    _write_inv(
        baseline,
        [
            {
                "pmid": 1,
                "pmcid": 10,
                "table_id": "T1",
                "validation_status": "exact_match",
                "table_mode": "contrast_spans_row",
                "n_blocks": 2,
                "n_expected": 5,
                "n_parsed": 5,
                "n_missing": 0,
                "n_extra": 0,
                "comparison_col": 0,
                "xyz_groups": [[1, 2, 3]],
            },
            {
                "pmid": 2,
                "pmcid": 20,
                "table_id": "T1",
                "validation_status": "mismatch",
                "table_mode": "single_contrast",
                "n_blocks": 1,
                "n_expected": 3,
                "n_parsed": 1,
                "n_missing": 2,
                "n_extra": 0,
                "comparison_col": None,
                "xyz_groups": [[0, 1, 2]],
            },
            {
                "pmid": 3,
                "pmcid": 30,
                "table_id": "T1",
                "validation_status": "exact_match",
                "table_mode": "two_level",
                "n_blocks": 4,
                "n_expected": 8,
                "n_parsed": 8,
                "n_missing": 0,
                "n_extra": 0,
                "comparison_col": None,
                "xyz_groups": [[2, 3, 4]],
            },
        ],
    )
    _write_inv(
        current,
        [
            {
                "pmid": 1,
                "pmcid": 10,
                "table_id": "T1",
                "validation_status": "mismatch",
                "table_mode": "single_contrast",
                "n_blocks": 1,
                "n_expected": 5,
                "n_parsed": 4,
                "n_missing": 1,
                "n_extra": 0,
                "comparison_col": None,
                "xyz_groups": [[1, 2, 3]],
            },
            {
                "pmid": 2,
                "pmcid": 20,
                "table_id": "T1",
                "validation_status": "exact_match",
                "table_mode": "contrast_spans_col",
                "n_blocks": 2,
                "n_expected": 3,
                "n_parsed": 3,
                "n_missing": 0,
                "n_extra": 0,
                "comparison_col": None,
                "xyz_groups": [[0, 1, 2]],
            },
            {
                "pmid": 3,
                "pmcid": 30,
                "table_id": "T1",
                "validation_status": "exact_match",
                "table_mode": "contrast_spans_col",
                "n_blocks": 4,
                "n_expected": 8,
                "n_parsed": 8,
                "n_missing": 0,
                "n_extra": 0,
                "comparison_col": None,
                "xyz_groups": [[2, 3, 4]],
            },
        ],
    )

    report = compare_parse_inventories(baseline, current)
    assert report["summary"]["regressed"] == 1
    assert report["summary"]["improved"] == 1
    assert report["summary"]["mode_changed_still_exact"] == 1
    assert report["regressed"][0]["pmid"] == 1
    assert report["regressed"][0]["likely_cause"] == "comparison_col_lost"
    assert report["improved"][0]["pmid"] == 2
    assert report["mode_changed_still_exact"][0]["pmid"] == 3

    out = tmp_path / "parse_diff.json"
    write_parse_diff(report, out)
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["summary"]["regressed"] == 1
