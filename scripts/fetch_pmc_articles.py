#!/usr/bin/env python3
"""Copy Pubget papers into papers_data and download every missing PMC article."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ids import load_pmcid_paths
from src.papers_data import (
    FetchSummary,
    append_fetch_counts_to_log,
    copy_indexed_pubget_papers,
    download_missing_papers,
    load_manifest,
    load_neuroquery_coords,
    load_progress,
    missing_pmcids,
    paper_folder_is_complete,
    read_requested_pmcids,
    verify_coordinates,
    verify_copied_table_ids,
    write_papers_data_mappings,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--pmcids", type=Path, default=None)
    parser.add_argument("--papers-root", type=Path, default=None)
    parser.add_argument("--skip-download", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo_root = args.repo_root
    pmcids_path = args.pmcids or (repo_root / "pmcids.txt")
    papers_root = args.papers_root or (repo_root / "papers_data")
    pubget_index = load_pmcid_paths(repo_root / "data/mappings/pmcid_paths.json")
    requested = read_requested_pmcids(pmcids_path)
    missing_ids = missing_pmcids(requested, set(pubget_index))

    n_copied, copy_failures = copy_indexed_pubget_papers(
        repo_root=repo_root,
        path_index=pubget_index,
        papers_root=papers_root,
    )
    download_counts = {
        "n_full_text": 0,
        "n_oai_error": 0,
        "n_request_failed": 0,
        "n_no_pmid": 0,
    }
    if not args.skip_download:
        download_counts = download_missing_papers(
            missing_ids=missing_ids,
            papers_root=papers_root,
            progress_path=repo_root / "outputs/pmc_fetch/progress.jsonl",
        )
    else:
        progress = load_progress(repo_root / "outputs/pmc_fetch/progress.jsonl")
        download_counts["n_oai_error"] = sum(
            1 for record in progress.values() if record.status == "oai_error"
        )
        download_counts["n_request_failed"] = sum(
            1
            for record in progress.values()
            if record.status in {"request_failed", "no_article"}
        )
        for pmcid in missing_ids:
            folder = papers_root / pmcid
            if not paper_folder_is_complete(folder):
                continue
            manifest = load_manifest(folder)
            if manifest.source != "oai":
                continue
            download_counts["n_full_text"] += 1
            if manifest.pmid is None:
                download_counts["n_no_pmid"] += 1

    write_papers_data_mappings(
        papers_root=papers_root,
        repo_root=repo_root,
        paths_out=repo_root / "data/mappings/papers_data_paths.json",
        pmid_map_out=repo_root / "data/mappings/papers_data_pmid_pmcid.tsv",
    )

    expected = load_neuroquery_coords(
        repo_root / "data/v5_short_query_tags/processed/neuroquery_coords_clean.jsonl"
    )
    n_tables, n_matching, n_blocks = verify_coordinates(
        papers_root=papers_root,
        expected_coords=expected,
    )
    _new_tables, n_new_matching, n_new_blocks = verify_coordinates(
        papers_root=papers_root,
        expected_coords=expected,
        source="oai",
    )
    summary = FetchSummary(
        n_copied_pubget=n_copied,
        n_copy_failed=len(copy_failures),
        n_requested_missing=len(missing_ids),
        n_request_failed=download_counts["n_request_failed"],
        n_oai_error=download_counts["n_oai_error"],
        n_full_text=download_counts["n_full_text"],
        n_no_pmid=download_counts["n_no_pmid"],
        n_tables_with_cells=n_tables,
        n_matching_coordinate_tables=n_matching,
        n_verified_contrast_blocks=n_blocks,
        n_new_matching_coordinate_tables=n_new_matching,
        n_new_verified_contrast_blocks=n_new_blocks,
        n_copied_table_id_mismatches=verify_copied_table_ids(
            repo_root=repo_root,
            pubget_index=pubget_index,
            papers_root=papers_root,
        ),
        copy_failures=copy_failures,
    )
    summary_path = repo_root / "outputs/pmc_fetch/summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    append_fetch_counts_to_log(repo_root / "docs/DATA_EXPERIMENT_LOG.md", summary)
    print(json.dumps(summary.model_dump(), indent=2))


if __name__ == "__main__":
    main()
