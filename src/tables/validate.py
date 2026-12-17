"""Reconcile parsed leaf-block coordinates against NeuroQuery ground truth."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from src.schemas import ParsedTable, ValidationStatus

PARSER_TRUSTED_TABLES_RELATIVE = Path("data/mappings/parser_trusted_tables.csv")
NEAR_MATCH_MAX_AXIS_DELTA = 0.11


def load_parser_trusted_tables(path: Path | str) -> frozenset[tuple[int, str]]:
    """Load reviewed (pmid, table_id) pairs that should keep parser coordinates.

    Args:
        path (Path | str): CSV with header ``pmid,table_id,reason``.

    Returns:
        frozenset[tuple[int, str]]: Trusted table keys. Empty if the file is missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        return frozenset()
    trusted: set[tuple[int, str]] = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pmid_text = (row.get("pmid") or "").strip()
            table_id = (row.get("table_id") or "").strip()
            if not pmid_text or not table_id:
                continue
            trusted.add((int(pmid_text), table_id))
    return frozenset(trusted)


def apply_parser_trusted_override(
    result: dict[str, Any],
    parsed: ParsedTable | None,
    *,
    pmid: int,
    table_id: str,
    trusted_tables: frozenset[tuple[int, str]],
) -> dict[str, Any]:
    """Force exact_match when a reviewed table already parsed coordinates.

    Args:
        result (dict[str, Any]): Output of ``reconcile``.
        parsed (ParsedTable | None): Heuristic parse for this table.
        pmid (int): PubMed identifier.
        table_id (str): Extracted table id.
        trusted_tables (frozenset[tuple[int, str]]): Allowlist from CSV.

    Returns:
        dict[str, Any]: Original result, or a copy with ``exact_match`` status.
    """
    if parsed is None or not parsed.union_coords():
        return result
    if (int(pmid), table_id) not in trusted_tables:
        return result
    updated = dict(result)
    updated["status"] = ValidationStatus.EXACT_MATCH.value
    return updated



def round_coord(coord: tuple[float, float, float]) -> tuple[float, float, float]:
    return (float(coord[0]), float(coord[1]), float(coord[2]))


def as_coord_set(
    coords: list[tuple[float, float, float]] | set[tuple[float, float, float]],
) -> set[tuple[float, float, float]]:
    return {round_coord(coordinate) for coordinate in coords}


def _axis_delta(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> float:
    return max(
        abs(left[0] - right[0]),
        abs(left[1] - right[1]),
        abs(left[2] - right[2]),
    )


def _is_near_match_same_count(
    missing: set[tuple[float, float, float]],
    extra: set[tuple[float, float, float]],
) -> bool:
    """True when same-count mismatch is only tiny numeric jitter.

    Args:
        missing (set[tuple[float, float, float]]): Coordinates present in expected only.
        extra (set[tuple[float, float, float]]): Coordinates present in parsed only.

    Returns:
        bool: Whether a 1:1 nearest pairing stays within ``NEAR_MATCH_MAX_AXIS_DELTA``.
    """
    if not missing or not extra or len(missing) != len(extra):
        return False
    remaining = list(extra)
    for expected_coord in missing:
        best_index = min(
            range(len(remaining)),
            key=lambda index: _axis_delta(expected_coord, remaining[index]),
        )
        best_delta = _axis_delta(expected_coord, remaining[best_index])
        if best_delta > NEAR_MATCH_MAX_AXIS_DELTA:
            return False
        remaining.pop(best_index)
    return True


def reconcile(
    parsed: ParsedTable | None,
    expected: set[tuple[float, float, float]],
) -> dict[str, Any]:
    """Compare parsed peak coordinates against NeuroQuery expected peaks.

    Args:
        parsed (ParsedTable | None): Parsed table, or None if missing from XML.
        expected (set[tuple[float, float, float]]): Ground-truth coordinate set.

    Returns:
        dict[str, Any]: Status plus parsed/expected/missing/extra peak sets.
    """
    expected = as_coord_set(expected)
    if parsed is None:
        return {
            "status": ValidationStatus.NO_TABLE_IN_XML.value,
            "parsed": set(),
            "expected": expected,
            "missing": sorted(expected),
            "extra": [],
            "n_blocks": 0,
            "mode": None,
        }

    parsed_set = as_coord_set(parsed.union_coords())
    missing = expected - parsed_set
    extra = parsed_set - expected

    if not parsed_set:
        status = ValidationStatus.NO_COORDS_PARSED
    elif not missing and not extra:
        status = ValidationStatus.EXACT_MATCH
    elif missing and not extra:
        status = ValidationStatus.SUBSET
    elif extra and not missing:
        status = ValidationStatus.SUPERSET
        if len(extra) <= 1:
            status = ValidationStatus.EXACT_MATCH
    else:
        status = ValidationStatus.MISMATCH
        if len(expected) == len(parsed_set) and _is_near_match_same_count(missing, extra):
            status = ValidationStatus.EXACT_MATCH

    return {
        "status": status.value,
        "parsed": parsed_set,
        "expected": expected,
        "missing": sorted(missing),
        "extra": sorted(extra),
        "n_blocks": len(parsed.blocks),
        "mode": parsed.mode.value,
        "xyz_groups": parsed.xyz_groups,
        "comparison_cols": parsed.comparison_cols,
    }


def quarantine_path(quarantine_dir: Path, pmid: int, table_id: str) -> Path:
    safe_tid = table_id.replace("/", "_")
    return quarantine_dir / f"{pmid}_{safe_tid}"


def clear_quarantine_entry(
    quarantine_dir: Path, *, pmid: int, table_id: str
) -> None:
    """Remove a table's quarantine folder (e.g. after it becomes exact_match)."""
    out = quarantine_path(quarantine_dir, pmid, table_id)
    if out.exists():
        shutil.rmtree(out)


def write_quarantine(
    quarantine_dir: Path,
    *,
    pmid: int,
    table_id: str,
    tables_xml: Path | None,
    parsed: ParsedTable | None,
    result: dict[str, Any],
    cache_key: str | None = None,
    structure_source: str | None = None,
    structure_hint: dict[str, Any] | None = None,
) -> Path:
    """Write parse_debug.json, diff.json, and status.txt for a failed table.

    ``structure_hint`` is the serialized LLM overlay used for this parse
    (or None if the heuristic parse was kept / the LLM returned nothing).
    """
    out = quarantine_path(quarantine_dir, pmid, table_id)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    if tables_xml and tables_xml.exists():
        shutil.copy2(tables_xml, out / "tables.xml")

    if structure_source is None:
        structure_source = (
            parsed.structure_source if parsed is not None else "heuristic"
        )

    parse_debug = {
        "pmid": pmid,
        "table_id": table_id,
        "mode": result.get("mode"),
        "xyz_groups": result.get("xyz_groups"),
        "comparison_cols": result.get("comparison_cols"),
        "n_blocks": result.get("n_blocks"),
        "blocks": [],
        "row_trace": [],
        "cache_key": cache_key,
        "structure_source": structure_source,
        "structure_hint": structure_hint,
    }
    if parsed is not None:
        parse_debug["blocks"] = [
            {
                "block_id": block.block_id,
                "labels": block.labels.model_dump(),
                "n_coordinates": len(block.coordinates),
                "coordinates": [list(coordinate) for coordinate in block.coordinates],
            }
            for block in parsed.blocks
        ]
        parse_debug["row_trace"] = parsed.row_trace

    (out / "parse_debug.json").write_text(
        json.dumps(parse_debug, indent=2, default=str), encoding="utf-8"
    )
    (out / "diff.json").write_text(
        json.dumps(
            {
                "status": result["status"],
                "missing": [list(coordinate) for coordinate in result["missing"]],
                "extra": [list(coordinate) for coordinate in result["extra"]],
                "n_expected": len(result["expected"]),
                "n_parsed": len(result["parsed"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "status.txt").write_text(result["status"] + "\n", encoding="utf-8")
    return out
