"""Load and clean NeuroQuery coordinates; build work queue."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.dataset_paths import DEFAULT_DATASET_NAME, resolve_dataset_paths
from src.ids import (
    DEFAULT_ARTICLES_ROOT,
    build_mapping_from_articles,
    build_pmcid_path_index,
    mapping_paths_for_articles_root,
    load_or_build_pmid_pmcid,
    resolve_article_paths,
    save_pmcid_paths,
)
from src.tables.validate import round_coord
from src.text.extract_methods import extract_keywords, kept_keywords
import logging

logger = logging.getLogger(__name__)

def load_neuroquery_coords(
    tsv_path: Path | str,
) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t")
    df = df.rename(columns={"id": "pmid"})
    df["pmid"] = df["pmid"].astype(int)
    df["table_id"] = df["table_id"].astype(str)
    df["x"] = df["x"].astype(float)
    df["y"] = df["y"].astype(float)
    df["z"] = df["z"].astype(float)
    df = df.drop_duplicates(subset=["pmid", "table_id", "x", "y", "z"])
    return df.reset_index(drop=True)


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        for record in records:
            file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as file_handle:
        for line in file_handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def coords_index_from_df(
    df: pd.DataFrame,
) -> dict[tuple[int, str], set[tuple[float, float, float]]]:
    index: dict[tuple[int, str], set[tuple[float, float, float]]] = defaultdict(set)
    for row in df.itertuples(index=False):
        index[(int(row.pmid), str(row.table_id))].add(
            round_coord((row.x, row.y, row.z))
        )
    return dict(index)


def build_inventory(
    *,
    repo_root: Path,
    neuroquery_tsv: Path,
    articles_root: Path = DEFAULT_ARTICLES_ROOT,
    mapping_path: Path | None = None,
    paths_path: Path | None = None,
    coords_out: Path | None = None,
    work_queue_out: Path | None = None,
    keywords_out: Path | None = None,
    force_refresh_mapping: bool = False,
    skip_api: bool = False,
) -> dict:
    """Clean NeuroQuery coords, map IDs, build work queue."""
    logger.info("Building inventory...")
    repo_root = Path(repo_root)
    articles_root = (
        articles_root
        if articles_root.is_absolute()
        else repo_root / articles_root
    )
    dataset_paths = resolve_dataset_paths(repo_root, DEFAULT_DATASET_NAME)
    default_mapping_path, default_paths_path = mapping_paths_for_articles_root(
        repo_root, articles_root
    )
    mapping_path = mapping_path or default_mapping_path
    paths_path = paths_path or default_paths_path
    coords_out = coords_out or (dataset_paths.processed / "neuroquery_coords_clean.jsonl")
    work_queue_out = work_queue_out or (dataset_paths.processed / "work_queue.jsonl")
    keywords_out = keywords_out or (dataset_paths.processed / "paper_keywords.jsonl")
    logger.info("Loading NeuroQuery coordinates...")
    coords_df = load_neuroquery_coords(neuroquery_tsv)
    write_jsonl(
        [
            {
                "pmid": int(row.pmid),
                "table_id": str(row.table_id),
                "table_name": getattr(row, "table_name", None),
                "x": float(row.x),
                "y": float(row.y),
                "z": float(row.z),
            }
            for row in coords_df.itertuples(index=False)
        ],
        coords_out,
    )

    path_index = build_pmcid_path_index(articles_root, relative_to=repo_root)
    save_pmcid_paths(path_index, paths_path)
    downloaded_pmcids = {int(k) for k in path_index.keys()}

    pmids = sorted(coords_df["pmid"].unique().tolist())

    if skip_api:
        if mapping_path.exists() and not force_refresh_mapping:
            mapping_df = pd.read_csv(mapping_path, sep="\t")
            mapping_df["pmid"] = mapping_df["pmid"].astype(int)
            mapping_df["pmcid"] = pd.to_numeric(mapping_df["pmcid"], errors="coerce")
        else:
            mapping_df = build_mapping_from_articles(articles_root, mapping_path)
    else:
        # Prefer offline article scan first so downloaded papers are covered,
        # then fill remaining NeuroQuery PMIDs via API.
        if not mapping_path.exists() or force_refresh_mapping:
            build_mapping_from_articles(articles_root, mapping_path)
        mapping_df = load_or_build_pmid_pmcid(
            pmids,
            mapping_path,
            force_refresh=False,
        )

    # Work queue from NeuroQuery tables
    tables = coords_df[["pmid", "table_id", "table_name"]].drop_duplicates()
    if len(mapping_df):
        tables = tables.merge(mapping_df, on="pmid", how="left")
    else:
        tables["pmcid"] = pd.NA
        tables["status"] = "no_mapping"

    records = []
    for row in tables.itertuples(index=False):
        pmcid = row.pmcid if hasattr(row, "pmcid") else pd.NA
        status = "ready"
        if pd.isna(pmcid):
            status = "no_fulltext"
            pmcid_int = None
        else:
            pmcid_int = int(pmcid)
            if pmcid_int not in downloaded_pmcids:
                status = "no_fulltext"
            else:
                entry = path_index.get(str(pmcid_int), {})
                if not entry.get("tables"):
                    status = "no_tables_xml"

        records.append(
            {
                "pmid": int(row.pmid),
                "pmcid": pmcid_int,
                "table_id": str(row.table_id),
                "table_name": getattr(row, "table_name", None),
                "status": status,
            }
        )

    write_jsonl(records, work_queue_out)
    logger.info("Collecting paper keywords")
    keyword_rows = _collect_paper_keywords(
        records, path_index=path_index, repo_root=repo_root
    )
    write_jsonl(keyword_rows, keywords_out)
    n_ready = sum(1 for record in records if record["status"] == "ready")
    return {
        "n_coord_rows": len(coords_df),
        "n_tables": len(records),
        "n_ready": n_ready,
        "n_downloaded_pmcids": len(downloaded_pmcids),
        "n_papers_with_keywords": sum(
            1 for row in keyword_rows if row.get("keywords")
        ),
        "coords_out": str(coords_out),
        "work_queue_out": str(work_queue_out),
        "keywords_out": str(keywords_out),
        "paths_out": str(paths_path),
        "mapping_out": str(mapping_path),
    }


def load_paper_keywords(path: Path | str) -> dict[int, dict]:
    """Map PMID to a paper_keywords.jsonl row."""
    by_pmid: dict[int, dict] = {}
    for row in read_jsonl(Path(path)):
        by_pmid[int(row["pmid"])] = row
    return by_pmid


def _collect_paper_keywords(
    records: list[dict],
    *,
    path_index: dict[str, dict[str, str]],
    repo_root: Path,
) -> list[dict]:
    seen: set[int] = set()
    rows: list[dict] = []
    for record in records:
        pmid = int(record["pmid"])
        if pmid in seen:
            continue
        seen.add(pmid)
        pmcid = record.get("pmcid")
        keywords: list[str] = []
        if pmcid is not None:
            article_xml, _tables = resolve_article_paths(
                pmcid, path_index, repo_root=repo_root
            )
            if article_xml is not None:
                try:
                    keywords = extract_keywords(article_xml)
                except Exception:
                    logger.exception("Keyword extract failed for pmid=%s", pmid)
                    keywords = []
        rows.append(
            {
                "pmid": pmid,
                "pmcid": pmcid,
                "keywords": keywords,
                "kept_keywords": kept_keywords(keywords),
            }
        )
    return rows
