"""Compare two parse inventory snapshots (baseline vs current)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file_handle:
        for line in file_handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _index_inventory(
    rows: list[dict[str, Any]],
) -> dict[tuple[int, str], dict[str, Any]]:
    """Last row wins for duplicate (pmid, table_id) keys."""
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows:
        key = (int(row["pmid"]), str(row["table_id"]))
        out[key] = row
    return out


def _snapshot_fields(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "validation_status": row.get("validation_status"),
        "table_mode": row.get("table_mode"),
        "n_blocks": row.get("n_blocks"),
        "n_expected": row.get("n_expected"),
        "n_parsed": row.get("n_parsed"),
        "n_missing": row.get("n_missing"),
        "n_extra": row.get("n_extra"),
        "comparison_col": row.get("comparison_col"),
        "xyz_groups": row.get("xyz_groups"),
    }


def _guess_cause(
    before: dict[str, Any] | None, after: dict[str, Any] | None
) -> str:
    if before is None or after is None:
        return "other"
    before_comparison_col = before.get("comparison_col")
    after_comparison_col = after.get("comparison_col")
    before_xyz = before.get("xyz_groups")
    after_xyz = after.get("xyz_groups")
    before_mode = before.get("table_mode")
    after_mode = after.get("table_mode")

    if before_comparison_col is not None and after_comparison_col is None:
        return "comparison_col_lost"
    if before_comparison_col != after_comparison_col and (
        before_comparison_col is not None or after_comparison_col is not None
    ):
        return "comparison_col_changed"
    if before_xyz is not None and after_xyz is not None and before_xyz != after_xyz:
        return "xyz_groups_changed"
    if before_mode != after_mode:
        return "mode_changed"
    return "other"


def compare_parse_inventories(
    baseline_path: Path,
    current_path: Path,
    *,
    baseline_label: str | None = None,
    current_label: str | None = None,
) -> dict[str, Any]:
    """Diff two table_inventory.jsonl files produced by step_parse_validate."""
    baseline = _index_inventory(_read_jsonl(baseline_path))
    current = _index_inventory(_read_jsonl(current_path))
    keys = sorted(set(baseline) | set(current))

    regressed: list[dict[str, Any]] = []
    improved: list[dict[str, Any]] = []
    mode_changed_still_exact: list[dict[str, Any]] = []
    status_transitions: Counter[str] = Counter()
    mode_transitions: Counter[str] = Counter()

    still_exact = 0
    only_baseline = 0
    only_current = 0

    for pmid, table_id in keys:
        baseline_row = baseline.get((pmid, table_id))
        current_row = current.get((pmid, table_id))
        if baseline_row is None:
            only_current += 1
            continue
        if current_row is None:
            only_baseline += 1
            continue

        baseline_status = baseline_row.get("validation_status")
        current_status = current_row.get("validation_status")
        baseline_mode = baseline_row.get("table_mode")
        current_mode = current_row.get("table_mode")
        status_transitions[f"{baseline_status}->{current_status}"] += 1
        if baseline_mode != current_mode:
            mode_transitions[f"{baseline_mode}->{current_mode}"] += 1

        entry = {
            "pmid": pmid,
            "pmcid": baseline_row.get("pmcid") or current_row.get("pmcid"),
            "table_id": table_id,
            "table_name": current_row.get("table_name") or baseline_row.get("table_name"),
            "before": _snapshot_fields(baseline_row),
            "after": _snapshot_fields(current_row),
            "likely_cause": _guess_cause(baseline_row, current_row),
        }

        if baseline_status == "exact_match" and current_status == "exact_match":
            still_exact += 1
            if (
                baseline_mode != current_mode
                or baseline_row.get("n_blocks") != current_row.get("n_blocks")
            ):
                mode_changed_still_exact.append(entry)
        elif baseline_status == "exact_match" and current_status != "exact_match":
            regressed.append(entry)
        elif baseline_status != "exact_match" and current_status == "exact_match":
            improved.append(entry)

    return {
        "baseline_source": str(baseline_path),
        "current_source": str(current_path),
        "baseline_label": baseline_label or "baseline",
        "current_label": current_label or "current",
        "summary": {
            "n_compared": len(keys) - only_baseline - only_current,
            "n_only_in_baseline": only_baseline,
            "n_only_in_current": only_current,
            "still_exact": still_exact,
            "regressed": len(regressed),
            "improved": len(improved),
            "mode_changed_still_exact": len(mode_changed_still_exact),
            "status_transitions": dict(status_transitions.most_common()),
            "mode_transitions": dict(mode_transitions.most_common()),
            "regressed_by_cause": dict(
                Counter(entry["likely_cause"] for entry in regressed).most_common()
            ),
        },
        "regressed": regressed,
        "improved": improved,
        "mode_changed_still_exact": mode_changed_still_exact,
    }


def write_parse_diff(report: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path
