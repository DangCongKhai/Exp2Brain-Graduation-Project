"""CLI orchestration for the experiment-block dataset pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm

from src.ai import get_json_client
from src.dataset_paths import dataset_paths_from_args, write_dataset_manifest
from src.ai.base import TokenUsage, UsageMeter
from src.ids import (
    PUBGET_COORDINATE_SPACE_CSV,
    load_pmcid_paths,
    mapping_paths_for_articles_root,
    resolve_article_paths,
    uses_papers_data_layout,
)
from src.inventory import (
    build_inventory,
    coords_index_from_df,
    load_neuroquery_coords,
    load_paper_keywords,
    read_jsonl,
    write_jsonl,
)
from src.schemas import (
    BlockLabels,
    BlockTextBundle,
    ExperimentBlockRecord,
    PaperTextBundle,
    ParsedTable,
    ValidationStatus,
)
from src.tables.coords import detect_coordinate_space, reported_coordinate_space
from src.tables.llm_coord_space import (
    coord_space_cache_fingerprint,
    coord_space_cache_key,
    extract_coordinate_space,
    load_coord_space_cache,
    load_pubget_coordinate_spaces,
    save_coord_space_cache,
)
from src.tables.llm_structure import (
    extract_table_structure,
    hint_from_cache_entry,
    hint_to_cache_entry,
    load_structure_cache,
    sanitize_structure_hint,
    save_structure_cache,
    should_ask_structure_llm,
    structure_cache_fingerprint,
    structure_cache_key,
)
from src.tables.target_role import classify_target_role, partition_by_target_role
from src.tables.parse_blocks import (
    iter_extracted_tables,
    parse_table_element,
    select_extracted_table,
)
from src.tables.regression import compare_parse_inventories, write_parse_diff
from src.tables.validate import (
    PARSER_TRUSTED_TABLES_RELATIVE,
    apply_parser_trusted_override,
    clear_quarantine_entry,
    load_parser_trusted_tables,
    reconcile,
    write_quarantine,
)
from src.text.extract_methods import cache_methods, extract_results_mentions
from src.text.paraphrase import (
    paraphrase_blocks_cached,
    paraphrase_cache_fingerprint,
)
from src.text.llm_rewrite import (
    block_text_key,
    flatten_text,
    get_rewriter,
    has_region_leakage,
    heuristic_block_sentence,
    load_anatomy_lexicon,
    quality_ok,
    rewrite_cache_fingerprint,
    rewrite_cached_papers
)
logger = logging.getLogger(__name__)


def _resolve_provider(args: argparse.Namespace, keyword: str) -> str:
    explicit = getattr(args, keyword, None)
    if explicit:
        return explicit
    if keyword == "llm_provider":
        rewriter = getattr(args, "rewriter", "locally")
        if rewriter in {"gemini", "locally"}:
            return rewriter
        if rewriter in {"openai", "local"}:
            return "locally"
    return "gemini"

class XmlTableParseJob(BaseModel):
    """One unique XML table, or one unmatched NeuroQuery row."""

    pmid: int
    pmcid: int
    xml_table_id: str
    table_name: str | None = None
    unmatched: bool = False
    neuroquery_table_ids: list[str] = Field(default_factory=list)
    neuroquery_rows: list[dict[str, Any]] = Field(default_factory=list)


def group_ready_rows_for_paper(
    ready_items: list[dict[str, Any]],
    extracted_tables: Sequence[dict[str, Any]],
) -> list[XmlTableParseJob]:
    """Group one paper's NeuroQuery rows onto unique XML tables.

    Args:
        ready_items (list[dict[str, Any]]): Ready work-queue rows for one paper.
        extracted_tables (Sequence[dict[str, Any]]): Tables from that paper XML.

    Returns:
        list[XmlTableParseJob]: One job per matched XML table, then unmatched rows.
    """
    claims: dict[str, list[dict[str, Any]]] = {}
    xml_order: list[str] = []
    xml_labels: dict[str, str | None] = {}
    unmatched_jobs: list[XmlTableParseJob] = []

    for item in ready_items:
        matched = select_extracted_table(
            extracted_tables,
            table_id=str(item["table_id"]),
            table_name=item.get("table_name"),
        )
        if matched is None:
            unmatched_jobs.append(
                XmlTableParseJob(
                    pmid=int(item["pmid"]),
                    pmcid=int(item["pmcid"]),
                    xml_table_id=str(item["table_id"]),
                    table_name=item.get("table_name"),
                    unmatched=True,
                    neuroquery_table_ids=[str(item["table_id"])],
                    neuroquery_rows=[item],
                )
            )
            continue
        xml_table_id = str(matched["table_id"])
        if xml_table_id not in claims:
            claims[xml_table_id] = []
            xml_order.append(xml_table_id)
            xml_labels[xml_table_id] = matched.get("table_label")
        claims[xml_table_id].append(item)

    jobs: list[XmlTableParseJob] = []
    for xml_table_id in xml_order:
        rows = claims[xml_table_id]
        jobs.append(
            XmlTableParseJob(
                pmid=int(rows[0]["pmid"]),
                pmcid=int(rows[0]["pmcid"]),
                xml_table_id=xml_table_id,
                table_name=xml_labels.get(xml_table_id) or rows[0].get("table_name"),
                unmatched=False,
                neuroquery_table_ids=[str(row["table_id"]) for row in rows],
                neuroquery_rows=rows,
            )
        )
    jobs.extend(unmatched_jobs)
    return jobs


def build_xml_table_parse_jobs(
    ready_items: list[dict[str, Any]],
    path_index: dict[str, dict[str, str]],
    repo_root: Path,
) -> list[XmlTableParseJob]:
    """Build unique XML-table parse jobs from ready NeuroQuery rows.

    Args:
        ready_items (list[dict[str, Any]]): Ready work-queue rows.
        path_index (dict[str, dict[str, str]]): PMCID path index.
        repo_root (Path): Repository root.

    Returns:
        list[XmlTableParseJob]: Parse jobs in first-seen paper order.
    """
    rows_by_paper: dict[tuple[int, int], list[dict[str, Any]]] = {}
    paper_order: list[tuple[int, int]] = []
    for item in ready_items:
        paper_key = (int(item["pmid"]), int(item["pmcid"]))
        if paper_key not in rows_by_paper:
            rows_by_paper[paper_key] = []
            paper_order.append(paper_key)
        rows_by_paper[paper_key].append(item)

    jobs: list[XmlTableParseJob] = []
    extracted_tables_by_pmcid: dict[int, list[dict[str, Any]]] = {}
    for pmid, pmcid in paper_order:
        if pmcid not in extracted_tables_by_pmcid:
            _article_xml, tables_xml = resolve_article_paths(
                pmcid, path_index, repo_root=repo_root
            )
            if tables_xml is None:
                extracted_tables_by_pmcid[pmcid] = []
            else:
                extracted_tables_by_pmcid[pmcid] = list(
                    iter_extracted_tables(tables_xml)
                )
        jobs.extend(
            group_ready_rows_for_paper(
                rows_by_paper[(pmid, pmcid)],
                extracted_tables_by_pmcid[pmcid],
            )
        )
    return jobs


def choose_best_neuroquery_listing(
    parsed: ParsedTable | None,
    listings: list[tuple[str, set]],
    xml_table_id: str,
) -> str:
    """Pick the NeuroQuery listing whose peaks best match the parsed table.

    Args:
        parsed (ParsedTable | None): Parsed XML table, if parsing succeeded.
        listings (list[tuple[str, set]]): ``(neuroquery_table_id, peaks)`` pairs.
        xml_table_id (str): XML table id used as a tie breaker.

    Returns:
        str: Chosen NeuroQuery table id.
    """
    if not listings:
        raise ValueError("At least one NeuroQuery listing is required")

    def listing_rank(listing: tuple[str, set]) -> tuple[int, int, int, str]:
        neuroquery_table_id, expected = listing
        result = reconcile(parsed, expected)
        exact_rank = (
            0 if result["status"] == ValidationStatus.EXACT_MATCH.value else 1
        )
        peak_delta = len(result.get("missing") or []) + len(result.get("extra") or [])
        xml_id_rank = 0 if neuroquery_table_id == xml_table_id else 1
        return (exact_rank, peak_delta, xml_id_rank, neuroquery_table_id)

    return min(listings, key=listing_rank)[0]


def parser_trusted_lookup_id(
    *,
    pmid: int,
    xml_table_id: str,
    neuroquery_table_id: str,
    trusted_tables: frozenset[tuple[int, str]],
) -> str:
    """Return the table id that should be checked against the trusted list."""
    if (pmid, xml_table_id) in trusted_tables:
        return xml_table_id
    if (pmid, neuroquery_table_id) in trusted_tables:
        return neuroquery_table_id
    return xml_table_id


def _construct_coordinate_space_path(repo: Path, args: argparse.Namespace) -> Path:
    csv_arg = getattr(args, "coord_space_csv", None)
    if csv_arg:
        csv_path = Path(csv_arg)
        if not csv_path.is_absolute():
            csv_path = repo / csv_path
    elif uses_papers_data_layout(args.articles_root):
        csv_path = repo / PUBGET_COORDINATE_SPACE_CSV
    else:
        csv_path = (
            Path(args.articles_root).parent
            / "subset_allArticles_extractedData"
            / "coordinate_space.csv"
        )
    return csv_path

def _parsed_block_record(
    *,
    pmid: int,
    pmcid: int,
    table_id: str,
    table_name: str | None,
    table_mode: str | None,
    block_id: str,
    block_labels: dict[str, Any],
    coordinates: list,
    coordinate_space: str,
    caption: str | None,
    table_notes: str,
    validation_status: str,
    granularity: str,
) -> dict[str, Any]:
    return {
        "pmid": pmid,
        "pmcid": pmcid,
        "table_id": table_id,
        "table_name": table_name,
        "block_id": block_id,
        "table_mode": table_mode,
        "block_labels": block_labels,
        "coordinates": coordinates,
        "n_coordinates": len(coordinates),
        "coordinate_space": coordinate_space,
        "caption": caption,
        "table_notes": table_notes,
        "validation_status": validation_status,
        "granularity": granularity,
        "target_role": classify_target_role(caption, table_notes, block_labels),
    }


class _LlmJob(BaseModel):
    client: Any = None
    fingerprint: str = ""
    cache_path: Path | None = None
    tables: dict[str, Any] = Field(default_factory=dict)
    misses: list[str] = Field(default_factory=list)


def _bootstrap_llm_job(
    *,
    enabled: bool,
    provider: str,
    repo: Path,
    default_cache: Path,
    cache_arg: Path | str | None,
    fingerprint_fn: Callable[..., str],
    load_fn: Callable[..., Any],
    log_label: str,
) -> _LlmJob:
    job = _LlmJob(cache_path=default_cache)
    if not enabled:
        return job
    try:
        from src.ai import get_json_client

        client = get_json_client(provider)
        fingerprint = fingerprint_fn(model=client.model)
        cache_path = default_cache
        if cache_arg:
            cache_path = Path(cache_arg)
            if not cache_path.is_absolute():
                cache_path = repo / cache_path
        loaded = load_fn(cache_path, fingerprint=fingerprint)
        tables = getattr(loaded, "tables", {}) or {}
        misses = list(getattr(loaded, "misses", []) or [])
        logger.info(
            "%s enabled (%s / %s); cache=%s (%d entries%s)",
            log_label,
            provider,
            client.model,
            cache_path,
            len(tables),
            f", {len(misses)} misses" if hasattr(loaded, "misses") else "",
        )
        return _LlmJob(
            client=client,
            fingerprint=fingerprint,
            cache_path=cache_path,
            tables=tables,
            misses=misses,
        )
    except Exception as exc:
        logger.warning("%s disabled: %s", log_label, exc)
        return job

DEFAULT_REPO = Path(__file__).resolve().parents[1]
DEFAULT_ARTICLES = (
    DEFAULT_REPO
    / "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050/articles"
)
DEFAULT_NQ = (
    DEFAULT_REPO
    / "neuroquery_data/data/data-neuroquery_version-1_coordinates.tsv"
)


def _bind_dataset(args: argparse.Namespace):
    """Resolve the dataset folders for a pipeline step.

    Args:
        args (argparse.Namespace): CLI arguments. ``dataset_paths`` is set.

    Returns:
        tuple[DatasetPaths, Path]: Dataset locations and the processed folder.
    """
    paths = getattr(args, "dataset_paths", None)
    if paths is None:
        paths = dataset_paths_from_args(args)
        args.dataset_paths = paths
    return paths, paths.processed


def _record_step(
    args: argparse.Namespace,
    step: str,
    fingerprints: dict[str, str] | None = None,
) -> None:
    """Append this step to the dataset manifest."""
    cli_args: dict[str, Any] = {}
    for key, value in vars(args).items():
        if key == "dataset_paths":
            continue
        if isinstance(value, Path):
            cli_args[key] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            cli_args[key] = value
    write_dataset_manifest(
        args.dataset_paths,
        repo_root=args.repo_root,
        step=step,
        cli_args=cli_args,
        parent_dataset=getattr(args, "from_dataset", None),
        fingerprints=fingerprints,
    )


def step_inventory(args: argparse.Namespace) -> None:
    paths, _processed = _bind_dataset(args)
    summary = build_inventory(
        repo_root=Path(args.repo_root),
        neuroquery_tsv=Path(args.neuroquery_tsv),
        articles_root=Path(args.articles_root),
        coords_out=paths.processed / "neuroquery_coords_clean.jsonl",
        work_queue_out=paths.processed / "work_queue.jsonl",
        keywords_out=paths.processed / "paper_keywords.jsonl",
        force_refresh_mapping=args.force_refresh_mapping,
        skip_api=args.skip_api,
    )
    _record_step(args, "inventory")
    logger.info("Inventory complete: %s", summary)
    print(json.dumps(summary, indent=2))


def step_parse_validate(args: argparse.Namespace) -> None:
    logger.info("Starting parse and validate step")
    t1 = time.time()
    repo = Path(args.repo_root)
    paths, processed = _bind_dataset(args)
    work_queue = read_jsonl(processed / "work_queue.jsonl")
    coords_df = load_neuroquery_coords(args.neuroquery_tsv)
    expected_index = coords_index_from_df(coords_df)
    _mapping_path, paths_path = mapping_paths_for_articles_root(
        repo, args.articles_root
    )
    path_index = load_pmcid_paths(paths_path)
    parser_trusted_tables = load_parser_trusted_tables(
        repo / PARSER_TRUSTED_TABLES_RELATIVE
    )
    quarantine_dir = paths.quarantine
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    inventory = []
    quarantine_summary = []
    parsed_blocks_path = processed / "parsed_blocks.jsonl"
    parsed_records = []

    ready = [item for item in work_queue if item.get("status") == "ready"]
    parse_jobs = build_xml_table_parse_jobs(ready, path_index, repo)
    if args.limit:
        parse_jobs = parse_jobs[: args.limit]

    status_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    n_demoted_single_map = 0
    n_llm_structure = 0
    n_llm_structure_exact = 0
    n_llm_structure_cache_hits = 0
    structure_usage_meter = UsageMeter()
    structure_job = _bootstrap_llm_job(
        enabled=getattr(args, "llm_structure", False),
        provider=_resolve_provider(args, "llm_provider"),
        repo=repo,
        default_cache=processed / "llm_structure_cache.json",
        cache_arg=getattr(args, "llm_structure_cache", None),
        fingerprint_fn=structure_cache_fingerprint,
        load_fn=load_structure_cache,
        log_label="LLM table-structure fallback",
    )
    llm_client = structure_job.client
    structure_cache_tables = structure_job.tables
    structure_cache_misses = structure_job.misses
    structure_cache_path = structure_job.cache_path
    structure_fingerprint = structure_job.fingerprint
    structure_cache_dirty = False

    n_llm_coord_space = 0
    n_llm_coord_space_cache_hits = 0
    coord_space_usage_meter = UsageMeter()
    coord_job = _bootstrap_llm_job(
        enabled=getattr(args, "llm_coord_space", False),
        provider=_resolve_provider(args, "coord_space_provider"),
        repo=repo,
        default_cache=processed / "llm_coord_space_cache.json",
        cache_arg=getattr(args, "llm_coord_space_cache", None),
        fingerprint_fn=coord_space_cache_fingerprint,
        load_fn=load_coord_space_cache,
        log_label="LLM coordinate-space fallback",
    )
    coord_space_client = coord_job.client
    coord_space_cache_tables = coord_job.tables
    coord_space_cache_path = coord_job.cache_path
    coord_space_fingerprint = coord_job.fingerprint
    coord_space_cache_dirty = False
    methods_cache_dir = processed / "methods_cache"
    methods_by_pmid: dict[int, dict] = {}

    csv_path = _construct_coordinate_space_path(repo, args)
    csv_spaces = load_pubget_coordinate_spaces(csv_path)
    logger.info("Loaded %d pubget coordinate spaces from %s", len(csv_spaces), csv_path)
    with tqdm(parse_jobs) as tables_pbar:
        for job in tables_pbar:
            pmid = job.pmid
            pmcid = job.pmcid
            table_id = job.xml_table_id
            tables_pbar.set_description(f"Processing pmid={pmid},table_id={table_id}")
            article_xml, tables_xml = resolve_article_paths(
                pmcid, path_index, repo_root=repo
            )
            listings = [
                (
                    neuroquery_table_id,
                    expected_index.get((pmid, neuroquery_table_id), set()),
                )
                for neuroquery_table_id in job.neuroquery_table_ids
            ]
            neuroquery_table_id = choose_best_neuroquery_listing(
                None, listings, xml_table_id=table_id
            )
            expected = expected_index.get((pmid, neuroquery_table_id), set())
            chosen_row = next(
                (
                    row
                    for row in job.neuroquery_rows
                    if str(row["table_id"]) == neuroquery_table_id
                ),
                job.neuroquery_rows[0],
            )

            parsed = None
            skip_quarantine_rewrite = False
            debug_cache_key: str | None = None
            debug_structure_hint: dict | None = None
            debug_structure_source: str | None = None
            try:
                if tables_xml is None or job.unmatched:
                    result = reconcile(None, expected)
                    result["status"] = ValidationStatus.NO_TABLE_IN_XML.value
                else:
                    matched_table_element = None
                    matched_table_id = table_id
                    matched_table_label = job.table_name
                    matched_caption = None
                    matched_table_notes = ""
                    matched = select_extracted_table(
                        iter_extracted_tables(tables_xml),
                        table_id=table_id,
                        table_name=job.table_name,
                    )
                    if matched is not None:
                        matched_table_element = matched["table_element"]
                        matched_table_id = matched["table_id"]
                        matched_table_label = matched["table_label"]
                        matched_caption = matched["caption"]
                        matched_table_notes = matched.get("table_notes") or ""
                        parsed = parse_table_element(
                            matched_table_element,
                            table_id=matched_table_id,
                            table_label=matched_table_label,
                            caption=matched_caption,
                            table_notes=matched_table_notes,
                            coordinate_space_hint=csv_spaces.get(pmcid),
                        )

                    neuroquery_table_id = choose_best_neuroquery_listing(
                        parsed, listings, xml_table_id=table_id
                    )
                    expected = expected_index.get((pmid, neuroquery_table_id), set())
                    chosen_row = next(
                        (
                            row
                            for row in job.neuroquery_rows
                            if str(row["table_id"]) == neuroquery_table_id
                        ),
                        job.neuroquery_rows[0],
                    )
                    result = reconcile(parsed, expected)
                    result = apply_parser_trusted_override(
                        result,
                        parsed,
                        pmid=pmid,
                        table_id=parser_trusted_lookup_id(
                            pmid=pmid,
                            xml_table_id=table_id,
                            neuroquery_table_id=neuroquery_table_id,
                            trusted_tables=parser_trusted_tables,
                        ),
                        trusted_tables=parser_trusted_tables,
                    )
                    if (
                        llm_client is not None
                        and matched_table_element is not None
                        and result["status"] != ValidationStatus.EXACT_MATCH.value
                    ):
                        cache_key = structure_cache_key(pmid, table_id)
                        debug_cache_key = cache_key
                        if not should_ask_structure_llm(
                            status=result["status"],
                            xyz_groups=(parsed.xyz_groups if parsed else []),
                            cache_key=cache_key,
                            misses=structure_cache_misses,
                        ):
                            logger.info("Skipping quarantine rewrite for %s %s", pmid, table_id)
                            skip_quarantine_rewrite = True
                        else:
                            hint = None
                            hint_from_cache = False
                            cached_entry = structure_cache_tables.get(cache_key)
                            
                            if cached_entry is not None:
                                # Build hint from cached entry
                                hint = sanitize_structure_hint(
                                    hint_from_cache_entry(cached_entry),
                                    matched_table_element,
                                )
                                hint_from_cache = hint is not None

                            if hint is None:
                                logger.info("Extracting table structure for pmid: %s, table_id: %s", pmid, table_id)
                                # Extract table structure from LLM
                                hint = extract_table_structure(
                                    matched_table_element,
                                    caption=matched_caption,
                                    client=llm_client,
                                    usage_meter=structure_usage_meter,
                                )
                                hint_from_cache = False

                            if hint is not None:
                                if hint_from_cache:
                                    n_llm_structure_cache_hits += 1
                                else:
                                    n_llm_structure += 1
                                parsed = parse_table_element(
                                    matched_table_element,
                                    table_id=matched_table_id,
                                    table_label=matched_table_label,
                                    caption=matched_caption,
                                    table_notes=matched_table_notes,
                                    structure_hint=hint,
                                    coordinate_space_hint=csv_spaces.get(pmcid),
                                )
                                neuroquery_table_id = choose_best_neuroquery_listing(
                                    parsed, listings, xml_table_id=table_id
                                )
                                expected = expected_index.get(
                                    (pmid, neuroquery_table_id), set()
                                )
                                chosen_row = next(
                                    (
                                        row
                                        for row in job.neuroquery_rows
                                        if str(row["table_id"]) == neuroquery_table_id
                                    ),
                                    job.neuroquery_rows[0],
                                )
                                result = reconcile(parsed, expected)
                                if (
                                    result["status"]
                                    == ValidationStatus.EXACT_MATCH.value
                                ):
                                    n_llm_structure_exact += 1
                                    if not hint_from_cache:
                                        structure_cache_tables[cache_key] = (
                                            hint_to_cache_entry(hint)
                                        )
                                        structure_cache_dirty = True
                                    if cache_key in structure_cache_misses:
                                        structure_cache_misses.remove(cache_key)
                                        structure_cache_dirty = True
                                else:
                                    structure_cache_tables.pop(cache_key, None)
                                    if cache_key not in structure_cache_misses:
                                        structure_cache_misses.append(cache_key)
                                    structure_cache_dirty = True
                                result["structure_source"] = parsed.structure_source
                                debug_structure_hint = hint_to_cache_entry(hint)
                                debug_structure_source = parsed.structure_source
                            else:
                                # Both cache miss and hint extraction from LLM failed
                                debug_structure_source = "llm_none"
                                if cache_key not in structure_cache_misses:
                                    structure_cache_misses.append(cache_key)
                                    structure_cache_dirty = True

            except Exception as exc:
                logger.exception("Parse failed for %s %s", pmid, table_id)
                result = {
                    "status": ValidationStatus.PARSE_FAILED.value,
                    "parsed": set(),
                    "expected": expected,
                    "missing": sorted(expected),
                    "extra": [],
                    "n_blocks": 0,
                    "mode": None,
                    "error": str(exc),
                }

            if parsed is not None and coord_space_client is not None:
                space_key = coord_space_cache_key(pmid)
                if parsed.coordinate_space in {"MNI", "Talairach"}:
                    cached_space = coord_space_cache_tables.get(space_key)
                    if cached_space is None or cached_space == "unknown":
                        coord_space_cache_tables[space_key] = parsed.coordinate_space
                        coord_space_cache_dirty = True
                elif parsed.coordinate_space == "unknown":
                    cached_space = coord_space_cache_tables.get(space_key)
                    if cached_space is not None:
                        n_llm_coord_space_cache_hits += 1
                        if cached_space in {"MNI", "Talairach"}:
                            parsed = parsed.model_copy(
                                update={"coordinate_space": cached_space}
                            )
                    else:
                        if pmid not in methods_by_pmid:
                            if article_xml is None:
                                methods_by_pmid[pmid] = {
                                    "methods_excerpt": "",
                                    "coord_space_excerpt": "",
                                }
                            else:
                                methods_by_pmid[pmid] = cache_methods(
                                    article_xml, methods_cache_dir, pmid
                                )
                        excerpt = (
                            methods_by_pmid[pmid].get("coord_space_excerpt")
                            or methods_by_pmid[pmid].get("methods_excerpt")
                            or ""
                        )
                        space = "unknown"
                        if excerpt.strip():
                            space = detect_coordinate_space(excerpt)
                            if space not in {"MNI", "Talairach"}:
                                logger.info(
                                    "Extracting coordinate space from methods for pmid: %s",
                                    pmid,
                                )
                                space = extract_coordinate_space(
                                    methods_excerpt=excerpt,
                                    client=coord_space_client,
                                    usage_meter=coord_space_usage_meter,
                                )
                                n_llm_coord_space += 1
                        coord_space_cache_tables[space_key] = space
                        coord_space_cache_dirty = True
                        if space in {"MNI", "Talairach"}:
                            parsed = parsed.model_copy(
                                update={"coordinate_space": space}
                            )

            if parsed is not None:
                reported_space = reported_coordinate_space(
                    parsed.caption, parsed.table_notes
                )
                if reported_space in {"MNI", "Talairach"}:
                    parsed = parsed.model_copy(
                        update={"coordinate_space": reported_space}
                    )

            if parsed is not None and any(
                trace.get("type") == "demoted_single_map"
                for trace in parsed.row_trace
            ):
                n_demoted_single_map += 1

            status_counts[result["status"]] += 1
            if result.get("mode"):
                mode_counts[result["mode"]] += 1

            inv_row = {
                "pmid": pmid,
                "pmcid": pmcid,
                "table_id": table_id,
                "table_name": job.table_name or chosen_row.get("table_name"),
                "neuroquery_table_id": neuroquery_table_id,
                "neuroquery_table_ids": job.neuroquery_table_ids,
                "validation_status": result["status"],
                "table_mode": result.get("mode"),
                "n_blocks": result.get("n_blocks", 0),
                "n_expected": len(expected),
                "n_parsed": len(result.get("parsed") or []),
                "n_missing": len(result.get("missing") or []),
                "n_extra": len(result.get("extra") or []),
                "comparison_cols": result.get("comparison_cols"),
                "xyz_groups": result.get("xyz_groups"),
            }
            inventory.append(inv_row)

            if result["status"] != ValidationStatus.EXACT_MATCH.value:
                if not skip_quarantine_rewrite:
                    write_quarantine(
                        quarantine_dir,
                        pmid=pmid,
                        table_id=table_id,
                        tables_xml=tables_xml,
                        parsed=parsed,
                        result=result,
                        cache_key=debug_cache_key,
                        structure_source=debug_structure_source,
                        structure_hint=debug_structure_hint,
                    )
                quarantine_summary.append(
                    {
                        **inv_row,
                        "failure_reason": result["status"],
                    }
                )
                # Table-level NeuroQuery fallback for training (still quarantined)
                if expected:
                    coords = [list(coordinate) for coordinate in sorted(expected)]
                    parsed_records.append(
                        _parsed_block_record(
                            pmid=pmid,
                            pmcid=pmcid,
                            table_id=table_id,
                            table_name=job.table_name
                            or chosen_row.get("table_name")
                            or (parsed.table_label if parsed else None),
                            table_mode=(parsed.mode.value if parsed else None),
                            block_id="nq_table_fallback",
                            block_labels={"outer": None, "inner": None},
                            coordinates=coords,
                            coordinate_space=(
                                parsed.coordinate_space if parsed else "unknown"
                            ),
                            caption=parsed.caption if parsed else None,
                            table_notes=parsed.table_notes if parsed else "",
                            validation_status=result["status"],
                            granularity="table",
                        )
                    )
                continue

            clear_quarantine_entry(
                quarantine_dir, pmid=pmid, table_id=table_id
            )
            for alias_table_id in job.neuroquery_table_ids:
                if alias_table_id != table_id:
                    clear_quarantine_entry(
                        quarantine_dir, pmid=pmid, table_id=alias_table_id
                    )
            assert parsed is not None
            for block in parsed.blocks:
                parsed_records.append(
                    _parsed_block_record(
                        pmid=pmid,
                        pmcid=pmcid,
                        table_id=table_id,
                        table_name=job.table_name
                        or chosen_row.get("table_name")
                        or parsed.table_label,
                        table_mode=parsed.mode.value,
                        block_id=block.block_id,
                        block_labels=block.labels.model_dump(),
                        coordinates=[
                            list(coordinate) for coordinate in block.coordinates
                        ],
                        coordinate_space=parsed.coordinate_space,
                        caption=parsed.caption,
                        table_notes=parsed.table_notes,
                        validation_status=ValidationStatus.EXACT_MATCH.value,
                        granularity="effect",
                    )
                )

    inventory_path = processed / "table_inventory.jsonl"
    write_jsonl(inventory, inventory_path)
    write_jsonl(
        quarantine_summary, processed / "quarantine_summary.jsonl"
    )
    write_jsonl(parsed_records, parsed_blocks_path)

    if llm_client is not None and structure_fingerprint and structure_cache_dirty:
        save_structure_cache(
            structure_cache_path,
            fingerprint=structure_fingerprint,
            model=llm_client.model,
            tables=structure_cache_tables,
            misses=structure_cache_misses,
        )
        logger.info(
            "Wrote LLM structure cache → %s (%d entries, %d misses)",
            structure_cache_path,
            len(structure_cache_tables),
            len(structure_cache_misses),
        )

    if (
        coord_space_client is not None
        and coord_space_fingerprint
        and coord_space_cache_dirty
    ):
        save_coord_space_cache(
            coord_space_cache_path,
            fingerprint=coord_space_fingerprint,
            model=coord_space_client.model,
            tables=coord_space_cache_tables,
        )
        logger.info(
            "Wrote LLM coord-space cache → %s (%d entries)",
            coord_space_cache_path,
            len(coord_space_cache_tables),
        )

    snapshot = getattr(args, "snapshot_inventory", None)
    if snapshot:
        snapshot = Path(snapshot)
        if not snapshot.is_absolute():
            snapshot = repo / snapshot
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(inventory_path, snapshot)
        logger.info("Snapshot inventory → %s", snapshot)

    compare_baseline = getattr(args, "compare_baseline", None)
    if compare_baseline:
        baseline = Path(compare_baseline)
        if not baseline.is_absolute():
            baseline = repo / baseline
        if baseline.exists():
            diff_out = getattr(args, "parse_diff_out", None) or (
                processed / "parse_diff.json"
            )
            diff_out = Path(diff_out)
            if not diff_out.is_absolute():
                diff_out = repo / diff_out
            report = compare_parse_inventories(
                baseline,
                inventory_path,
                baseline_label="before",
                current_label="after",
            )
            write_parse_diff(report, diff_out)
            logger.info(
                "Parse diff → %s (regressed=%s improved=%s)",
                diff_out,
                report["summary"]["regressed"],
                report["summary"]["improved"],
            )
            print(json.dumps(report["summary"], indent=2))
        else:
            logger.warning("compare-baseline not found: %s", baseline)

    n_exact = status_counts.get(ValidationStatus.EXACT_MATCH.value, 0)
    n_total = sum(status_counts.values()) or 1

    t2 = time.time()
    logger.info("Parse and validate step completed in %s seconds", t2 - t1)
    metrics = {
        "n_tables": n_total,
        "n_exact_match": n_exact,
        "n_tables_failed": n_total - n_exact,
        "reconciliation_rate": round(n_exact / n_total, 4),
        "status_counts": dict(status_counts),
        "mode_counts": dict(mode_counts),
        "n_parsed_blocks": len(parsed_records),
        "n_demoted_single_map": n_demoted_single_map,
        "n_llm_structure": n_llm_structure,
        "n_llm_structure_exact": n_llm_structure_exact,
        "n_llm_structure_cache_hits": n_llm_structure_cache_hits,
        "llm_structure": structure_usage_meter.job("structure"),
        "n_llm_coord_space": n_llm_coord_space,
        "n_llm_coord_space_cache_hits": n_llm_coord_space_cache_hits,
        "llm_coord_space": coord_space_usage_meter.job("coord_space"),
        "parse_time": f"{t2 - t1:.2f} seconds",
    }
    (processed / "parse_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    _record_step(args, "parse")



def step_text(args: argparse.Namespace) -> None:
    logger.info("Starting constructing text for experiment blocks")
    t1 = time.time()
    repo = Path(args.repo_root)
    _paths, processed = _bind_dataset(args)
    _mapping_path, paths_path = mapping_paths_for_articles_root(
        repo, args.articles_root
    )
    path_index = load_pmcid_paths(paths_path)
    parsed_blocks = read_jsonl(processed / "parsed_blocks.jsonl")
    if args.limit:
        parsed_blocks = parsed_blocks[: args.limit]

    cache_dir = processed / "methods_cache"
    lexicon_path = (
        repo
        / "neuroquery_data/data/data-neuroquery_version-1_termcategories.csv"
    )
    lexicon = load_anatomy_lexicon(lexicon_path if lexicon_path.exists() else None)
    if args.rewriter == "heuristic":
        logger.warning(
            "Heuristic rewriter will not write the dataset rewrite_cache."
        )
    rewriter = get_rewriter(args.rewriter)
    rewrite_usage_meter = UsageMeter()

    # Prefetch methods once per PMID
    methods_by_pmid: dict[int, dict] = {}
    results_by_key: dict[tuple[int, str], str] = {}
    unique_pmids = {
        int(block["pmid"]): int(block["pmcid"]) for block in parsed_blocks
    }
    tables_by_pmid: dict[int, set[str]] = defaultdict(set)
    rows_by_pmid: dict[int, list[dict]] = defaultdict(list)
    for block in parsed_blocks:
        pmid = int(block["pmid"])
        tables_by_pmid[pmid].add(str(block["table_id"]))
        rows_by_pmid[pmid].append(block)

    for index, (pmid, pmcid) in enumerate(unique_pmids.items()):
        article_xml, _tables = resolve_article_paths(
            pmcid, path_index, repo_root=repo
        )
        if article_xml is None:
            methods_by_pmid[pmid] = {
                "title": "",
                "abstract": "",
                "methods_excerpt": "",
                "coord_space_excerpt": "",
            }
            for table_id in tables_by_pmid[pmid]:
                results_by_key[(pmid, table_id)] = ""
            continue
        methods_by_pmid[pmid] = cache_methods(article_xml, cache_dir, pmid)
        # Skip per-table results xref scan by default (slow on large JATS);
        # captions + methods + block labels are the primary text sources.
        for table_id in tables_by_pmid[pmid]:
            results_by_key[(pmid, table_id)] = ""
        if getattr(args, "include_results", False):
            for table_id in tables_by_pmid[pmid]:
                results_by_key[(pmid, table_id)] = extract_results_mentions(
                    article_xml, table_id
                )
        if index and index % 200 == 0:
            logger.info(
                "Cached methods for %d / %d PMIDs",
                index,
                len(unique_pmids),
            )

    rewrite_cache_dir = processed / "rewrite_cache"
    rewrite_model = str(
        getattr(getattr(rewriter, "client", None), "model", "") or ""
    )
    rewrite_fingerprint = rewrite_cache_fingerprint(
        rewriter_kind=args.rewriter,
        model=rewrite_model,
    )
    force_rewrite = bool(getattr(args, "force_rewrite", False))
    rewrite_workers = max(1, int(getattr(args, "rewrite_workers", 1) or 1))

    papers: list[PaperTextBundle] = []
    paper_rows: list[tuple[int, list[dict]]] = []
    for pmid, rows in rows_by_pmid.items():
        methods = methods_by_pmid.get(
            pmid, {"title": "", "abstract": "", "methods_excerpt": ""}
        )
        pmcid = int(rows[0]["pmcid"])
        paper_blocks = []
        for row in rows:
            labels = row.get("block_labels") or {}
            paper_blocks.append(
                BlockTextBundle(
                    pmid=pmid,
                    pmcid=pmcid,
                    table_id=str(row["table_id"]),
                    block_id=str(row["block_id"]),
                    block_labels=BlockLabels(
                        outer=labels.get("outer"), inner=labels.get("inner")
                    ),
                    caption=row.get("caption"),
                    table_notes=row.get("table_notes") or "",
                )
            )
        papers.append(
            PaperTextBundle(
                pmid=pmid,
                pmcid=pmcid,
                title=methods.get("title", ""),
                abstract_excerpt=(methods.get("abstract") or "")[:400],
                methods_excerpt=methods.get("methods_excerpt", ""),
                blocks=paper_blocks,
            )
        )
        paper_rows.append((pmid, rows))

    rewrite_results = rewrite_cached_papers(
        papers,
        rewriter=rewriter,
        cache_dir=rewrite_cache_dir,
        fingerprint=rewrite_fingerprint,
        force=force_rewrite,
        max_workers=rewrite_workers,
        show_progress=True,
    )
    structured_by_key: dict[tuple[int, str, str], object] = {}
    origin_by_key: dict[tuple[int, str, str], str] = {}
    fidelity_failures: list[dict] = []
    relation_mismatches: list[dict] = []
    n_rewrite_cache_hits = 0
    n_task_title_rejected = 0
    n_task_retries = 0
    n_table_rewrites = 0
    n_table_name_retries = 0
    for (pmid, rows), result in zip(paper_rows, rewrite_results):
        if result.cache_hit:
            n_rewrite_cache_hits += 1
        n_task_title_rejected += result.n_task_title_rejected
        n_task_retries += result.n_task_retries
        n_table_rewrites += result.n_table_rewrites
        n_table_name_retries += result.n_table_name_retries
        fidelity_failures.extend(result.fidelity_failures)
        relation_mismatches.extend(result.relation_mismatches)
        if result.usage_paper and int(result.usage_paper.get("n_calls") or 0) > 0:
            rewrite_usage_meter.add(
                TokenUsage(
                    **{
                        key: result.usage_paper[key]
                        for key in TokenUsage.model_fields
                        if key in result.usage_paper
                    }
                ),
                job="rewrite_paper",
            )
        if result.usage_table and int(result.usage_table.get("n_calls") or 0) > 0:
            rewrite_usage_meter.add(
                TokenUsage(
                    **{
                        key: result.usage_table[key]
                        for key in TokenUsage.model_fields
                        if key in result.usage_table
                    }
                ),
                job="rewrite_table",
            )
        for row in rows:
            key = block_text_key(str(row["table_id"]), str(row["block_id"]))
            structured_by_key[(pmid, str(row["table_id"]), str(row["block_id"]))] = (
                result.blocks[key]
            )
            origin_by_key[(pmid, str(row["table_id"]), str(row["block_id"]))] = (
                (result.text_origins or {}).get(key, "")
            )
    out_records = []
    rejected = []
    for row in parsed_blocks:
        pmid = int(row["pmid"])
        structured = structured_by_key[
            (pmid, str(row["table_id"]), str(row["block_id"]))
        ]
        methods = methods_by_pmid.get(
            pmid, {"title": "", "abstract": "", "methods_excerpt": ""}
        )
        text = flatten_text(structured)
        require_task = args.rewriter not in {"heuristic"}
        ok, reason = quality_ok(
            structured, lexicon, require_task=require_task
        )
        results_excerpt = results_by_key.get((pmid, str(row["table_id"])), "")
        record = {
            **row,
            "text": text,
            "fallback_text": structured.fallback_text,
            "text_structured": structured.model_dump(),
            "text_sources": {
                "caption": row.get("caption"),
                "block_labels": row.get("block_labels"),
                "methods_excerpt": (methods.get("methods_excerpt") or "")[:500],
                "results_excerpt": results_excerpt,
                "title": methods.get("title", ""),
                "abstract_excerpt": (methods.get("abstract") or "")[:400],
                "rewrite_origin": origin_by_key.get(
                    (pmid, str(row["table_id"]), str(row["block_id"])),
                    "",
                ),
            },
            "granularity": "effect",
            "text_quality": reason,
        }
        if ok or reason in {"caption_chrome", "region_leakage"}:
            out_records.append(record)
        else:
            rejected.append({**record, "reject_reason": reason})

    write_jsonl(out_records, processed / "blocks_with_text.jsonl")
    write_jsonl(rejected, processed / "text_rejected.jsonl")
    write_jsonl(fidelity_failures, processed / "fidelity_failures.jsonl")
    write_jsonl(
        relation_mismatches, processed / "relation_mismatches.jsonl"
    )
    t2 = time.time()
    logger.info("Text step completed in %s seconds", t2 - t1)
    text_metrics = {
        "n_workers": rewrite_workers,
        "n_kept": len(out_records),
        "n_rejected": len(rejected),
        "n_papers": len(rows_by_pmid),
        "n_task_title_rejected": n_task_title_rejected,
        "n_task_retries": n_task_retries,
        "n_table_rewrites": n_table_rewrites,
        "n_table_name_retries": n_table_name_retries,
        "n_rewrite_cache_hits": n_rewrite_cache_hits,
        "n_relation_mismatches": len(relation_mismatches),
        "llm_rewrite_paper": rewrite_usage_meter.job("rewrite_paper"),
        "llm_rewrite_table": rewrite_usage_meter.job("rewrite_table"),
        "text_step_time": f"{t2 - t1:.2f} seconds",
    }
    (processed / "text_metrics.json").write_text(
        json.dumps(text_metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(text_metrics, indent=2))
    _record_step(
        args,
        "text",
        {"rewrite": rewrite_cache_fingerprint(rewriter_kind=args.rewriter)},
    )


def _take_papers_until_blocks(
    ordered: list[int],
    by_pmid: dict[int, list[dict]],
    n_blocks: int,
) -> tuple[list[int], list[int]]:
    taken: list[int] = []
    count = 0
    index = 0
    while index < len(ordered) and count < n_blocks:
        pmid = ordered[index]
        taken.append(pmid)
        count += len(by_pmid[pmid])
        index += 1
    return taken, ordered[index:]


def _coordinate_set_key(record: dict) -> tuple[tuple[float, float, float], ...] | None:
    """Hash a block coordinate list when it has at least three points."""
    coordinates = record.get("coordinates") or []
    if len(coordinates) < 3:
        return None
    points: list[tuple[float, float, float]] = []
    for coordinate in coordinates:
        if coordinate is None or len(coordinate) < 3:
            continue
        points.append(
            tuple(round(float(value), 3) for value in coordinate[:3])
        )
    if len(points) < 3:
        return None
    return tuple(sorted(points))


def _pmid_groups_sharing_coordinates(
    by_pmid: dict[int, list[dict]],
) -> list[list[int]]:
    """Group papers that print the same coordinate set of at least three points.

    Args:
        by_pmid (dict[int, list[dict]]): Records already grouped by PMID.

    Returns:
        list[list[int]]: PMID groups sorted by the smallest PMID. A paper with
        no shared set is a group of one. Single-voxel coincidences stay apart.
    """
    parent = {pmid: pmid for pmid in by_pmid}

    def find(pmid: int) -> int:
        while parent[pmid] != pmid:
            parent[pmid] = parent[parent[pmid]]
            pmid = parent[pmid]
        return pmid

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    owners: dict[tuple[tuple[float, float, float], ...], int] = {}
    for pmid, pmid_records in by_pmid.items():
        for record in pmid_records:
            key = _coordinate_set_key(record)
            if key is None:
                continue
            previous = owners.get(key)
            if previous is None:
                owners[key] = pmid
            else:
                union(previous, pmid)
    buckets: dict[int, list[int]] = defaultdict(list)
    for pmid in by_pmid:
        buckets[find(pmid)].append(pmid)
    groups = [sorted(members) for members in buckets.values()]
    groups.sort(key=lambda members: members[0])
    return groups


def _groups_for_pmids(
    groups: list[list[int]],
    pmids: list[int],
) -> list[list[int]]:
    """Keep group membership for PMIDs that remain after keyword filtering."""
    remaining = set(pmids)
    kept: list[list[int]] = []
    for group in groups:
        members = [pmid for pmid in group if pmid in remaining]
        if members:
            kept.append(members)
    return kept


def _take_groups_until_blocks(
    groups: list[list[int]],
    by_pmid: dict[int, list[dict]],
    n_blocks: int,
) -> tuple[list[int], list[int]]:
    """Take whole PMID groups until the block count reaches ``n_blocks``."""
    taken: list[int] = []
    count = 0
    index = 0
    while index < len(groups) and count < n_blocks:
        for pmid in groups[index]:
            taken.append(pmid)
            count += len(by_pmid[pmid])
        index += 1
    leftover = [pmid for group in groups[index:] for pmid in group]
    return taken, leftover


def assign_splits(
    records: list[dict],
    *,
    seed: int = 42,
    test_ratio: float = 0.10,
    val_ratio: float = 0.15,
    kept_keywords_by_pmid: dict[int, list[str]] | None = None,
    keyword_split: bool = False,
) -> tuple[list[dict], dict]:
    """Assign train/val/test splits; papers stay in one split.

    Random mode shuffles PMIDs and fills splits by block count. Keyword mode
    also drops leftover papers whose kept keywords overlap the test set.

    Args:
        records (list[dict]): Experiment-block records to split.
        seed (int): RNG seed for shuffling papers.
        test_ratio (float): Fill test with whole papers until this share of
            original blocks is reached.
        val_ratio (float): Fill val from the remainder using this share of
            leftover blocks.
        kept_keywords_by_pmid (dict[int, list[str]] | None): Split keywords per paper.
        keyword_split (bool): If True, drop non-test papers that share a kept
            keyword with the test set. If False, keep every paper.

    Returns:
        tuple[list[dict], dict]: Kept records with ``split`` set, plus drop stats.
    """
    by_pmid: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_pmid[int(record["pmid"])].append(record)

    kept_keywords_by_pmid = kept_keywords_by_pmid or {}
    groups = _pmid_groups_sharing_coordinates(by_pmid)
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_original = len(records)
    n_test_target = math.ceil(test_ratio * n_original) if n_original else 0
    test_pmids, leftover = _take_groups_until_blocks(
        groups, by_pmid, n_test_target
    )

    dropped_pmids: list[int] = []
    if keyword_split:
        test_keywords: set[str] = set()
        for pmid in test_pmids:
            test_keywords.update(kept_keywords_by_pmid.get(pmid) or [])
        filtered: list[int] = []
        for pmid in leftover:
            paper_keywords = set(kept_keywords_by_pmid.get(pmid) or [])
            if paper_keywords and paper_keywords & test_keywords:
                dropped_pmids.append(pmid)
            else:
                filtered.append(pmid)
    else:
        filtered = leftover

    n_remainder = sum(len(by_pmid[pmid]) for pmid in filtered)
    n_val_target = math.ceil(val_ratio * n_remainder) if n_remainder else 0
    filtered_groups = _groups_for_pmids(groups, filtered)
    val_pmids, train_pmids = _take_groups_until_blocks(
        filtered_groups, by_pmid, n_val_target
    )
    split_of = {pmid: "test" for pmid in test_pmids}
    split_of.update({pmid: "val" for pmid in val_pmids})
    split_of.update({pmid: "train" for pmid in train_pmids})

    out: list[dict] = []
    for pmid, pmid_records in by_pmid.items():
        split = split_of.get(pmid)
        if split is None:
            continue
        for record in pmid_records:
            record = dict(record)
            record["split"] = split
            out.append(record)

    n_blocks_dropped = sum(len(by_pmid[pmid]) for pmid in dropped_pmids)
    stats = {
        "n_blocks_original": n_original,
        "test_ratio": test_ratio,
        "val_ratio": val_ratio,
        "keyword_split": keyword_split,
        "n_pmids_dropped_keyword_overlap": len(dropped_pmids),
        "n_blocks_dropped_keyword_overlap": n_blocks_dropped,
        "n_test_blocks": sum(len(by_pmid[pmid]) for pmid in test_pmids),
        "n_val_blocks": sum(len(by_pmid[pmid]) for pmid in val_pmids),
        "n_train_blocks": sum(len(by_pmid[pmid]) for pmid in train_pmids),
    }
    return out, stats


def step_export(args: argparse.Namespace) -> None:
    repo = Path(args.repo_root)
    _paths, processed = _bind_dataset(args)
    records = read_jsonl(processed / "blocks_with_text.jsonl")
    if not records:
        # Allow export from parsed blocks without text during early runs
        records = read_jsonl(processed / "parsed_blocks.jsonl")
        for record in records:
            record.setdefault("text", "")
            record.setdefault("text_structured", {})
            record.setdefault("text_sources", {})
            record.setdefault("granularity", "effect")

    keywords_by_pmid = load_paper_keywords(
        processed / "paper_keywords.jsonl"
    )
    kept_keywords_by_pmid = {
        pmid: list(row.get("kept_keywords") or [])
        for pmid, row in keywords_by_pmid.items()
    }
    keyword_split = bool(getattr(args, "keyword_split", False))
    logger.info(
        "Splitting dataset into train, val, test sets (%s)",
        "keyword hold-out" if keyword_split else "random PMID",
    )
    peak_records, nonpeak_records = partition_by_target_role(records)
    write_jsonl(
        nonpeak_records,
        processed / "nonpeak_coordinate_tables.jsonl",
    )
    records = peak_records
    records, split_stats = assign_splits(
        records,
        seed=args.seed,
        test_ratio=getattr(args, "test_ratio", 0.10),
        val_ratio=getattr(args, "val_ratio", 0.15),
        kept_keywords_by_pmid=kept_keywords_by_pmid,
        keyword_split=keyword_split,
    )
    # Normalize to ExperimentBlockRecord fields
    final = []
    for record in records:
        pmid = int(record["pmid"])
        keyword_row = keywords_by_pmid.get(pmid) or {}
        table_mode = record.get("table_mode") or "single_map"
        fallback_text = record.get("fallback_text")
        if fallback_text is None:
            fallback_text = (record.get("text_structured") or {}).get(
                "fallback_text"
            ) or ""
        final.append(
            ExperimentBlockRecord(
                pmid=pmid,
                pmcid=int(record["pmcid"]),
                table_id=str(record["table_id"]),
                table_name=record.get("table_name"),
                block_id=str(record["block_id"]),
                table_mode=table_mode,
                block_labels=record.get("block_labels") or {},
                n_coordinates=int(
                    record.get("n_coordinates")
                    or len(record.get("coordinates") or [])
                ),
                coordinates=record.get("coordinates") or [],
                coordinate_space=record.get("coordinate_space") or "unknown",
                text=record.get("text") or "",
                text_variants=list(record.get("text_variants") or []),
                text_variant_candidates=list(
                    record.get("text_variant_candidates") or []
                ),
                fallback_text=fallback_text,
                text_structured=record.get("text_structured") or {},
                text_sources=record.get("text_sources") or {},
                validation_status=record.get("validation_status")
                or ValidationStatus.EXACT_MATCH.value,
                granularity=record.get("granularity") or "effect",
                split=record.get("split") or "train",
                keywords=list(keyword_row.get("keywords") or []),
                target_role=record.get("target_role") or "activation_peak",
            ).model_dump()
        )

    jsonl_path = processed / "experiment_blocks.jsonl"
    write_jsonl(final, jsonl_path)

    # Derive Parquet from JSONL
    df = pd.DataFrame(final)
    for col in (
        "block_labels",
        "coordinates",
        "text_structured",
        "text_sources",
        "text_variants",
        "text_variant_candidates",
        "keywords",
    ):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.dumps(x, ensure_ascii=False))
    parquet_path = processed / "experiment_blocks.parquet"
    df.to_parquet(parquet_path, index=False)

    parse_metrics = {}
    parse_metrics_path = processed / "parse_metrics.json"
    if parse_metrics_path.exists():
        parse_metrics = json.loads(parse_metrics_path.read_text(encoding="utf-8"))
    text_metrics = {}
    text_metrics_path = processed / "text_metrics.json"
    if text_metrics_path.exists():
        text_metrics = json.loads(text_metrics_path.read_text(encoding="utf-8"))
    paraphrase_metrics = {}
    paraphrase_metrics_path = processed / "paraphrase_metrics.json"
    if paraphrase_metrics_path.exists():
        paraphrase_metrics = json.loads(
            paraphrase_metrics_path.read_text(encoding="utf-8")
        )

    summary = {
        "n_blocks": len(final),
        "n_pmids": int(df["pmid"].nunique()) if len(df) else 0,
        "splits": {
            str(name): int(count)
            for name, count in (
                df["split"].value_counts().to_dict() if len(df) else {}
            ).items()
        },
        **split_stats,
        "parse_metrics": parse_metrics,
        "text_metrics": text_metrics,
        "paraphrase_metrics": paraphrase_metrics,
        "jsonl": str(jsonl_path),
        "parquet": str(parquet_path),
    }
    (processed / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    _record_step(args, "export")


def step_paraphrase(args: argparse.Namespace) -> None:
    """Add ``text_variants`` to every block, using a per-PMID cache.

    Args:
        args (argparse.Namespace): CLI arguments for the paraphrase step.
    """
    started = time.time()
    repo = Path(args.repo_root)
    _paths, processed = _bind_dataset(args)
    source_path = processed / "blocks_with_text.jsonl"
    rows = read_jsonl(source_path)
    limit = getattr(args, "limit", None)
    if limit is None:
        selected = rows
        untouched = []
    else:
        selected = rows[:limit]
        untouched = rows[len(selected):]
    provider = getattr(args, "paraphrase_provider", None) or "locally"
    client = get_json_client(provider)
    fingerprint = paraphrase_cache_fingerprint(
        provider=provider, model=str(getattr(client, "model", "") or "")
    )
    usage_meter = UsageMeter()
    updated, stats = paraphrase_blocks_cached(
        selected,
        cache_dir=processed / "paraphrase_cache",
        provider=provider,
        fingerprint=fingerprint,
        usage_meter=usage_meter,
        force=bool(getattr(args, "force_paraphrase", False)),
        max_workers=max(1, int(getattr(args, "paraphrase_workers", 1) or 1)),
        show_progress=True,
    )
    combined = updated + untouched
    temporary_path = source_path.with_suffix(".jsonl.tmp")
    write_jsonl(combined, temporary_path)
    temporary_path.replace(source_path)
    metrics = {
        "n_blocks": stats.n_blocks,
        "n_cache_hits": stats.n_cache_hits,
        "n_generated": stats.n_generated,
        "variant_count_histogram": stats.variant_counts,
        "n_variants_dropped_relation": stats.n_variants_dropped_relation,
        "n_variants_dropped_phrase": stats.n_variants_dropped_phrase,
        "n_synonym_variants": stats.n_synonym_variants,
        "check_counts": getattr(stats, "check_counts", {}),
        "llm_paraphrase_block": usage_meter.job("llm_paraphrase_block"),
        "elapsed_seconds": round(time.time() - started, 2),
        "fingerprint": fingerprint,
        "provider": provider,
        "model": str(getattr(client, "model", "") or ""),
    }
    (processed / "paraphrase_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    logger.info(
        "Paraphrased %s blocks (%s cache hits, %s generated)",
        stats.n_blocks,
        stats.n_cache_hits,
        stats.n_generated,
    )
    _record_step(args, "paraphrase", {"paraphrase": fingerprint})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Experiment-block dataset pipeline")
    p.add_argument("--repo-root", type=Path, default=DEFAULT_REPO)
    p.add_argument(
        "--dataset",
        default="v4_short_query",
        help="Dataset folder under data/. Writes go to data/<name>/{processed,quarantine}.",
    )
    p.add_argument(
        "--from-dataset",
        default=None,
        help="Copy this dataset into --dataset when the destination does not exist yet.",
    )
    p.add_argument("--neuroquery-tsv", type=Path, default=DEFAULT_NQ)
    p.add_argument("--articles-root", type=Path, default=DEFAULT_ARTICLES)
    p.add_argument(
        "--step",
        choices=["inventory", "parse", "text", "paraphrase", "export", "all"],
        required=True,
    )
    p.add_argument("--skip-api", action="store_true", help="Do not call NCBI ID API")
    p.add_argument("--force-refresh-mapping", action="store_true")
    p.add_argument(
        "--force-rewrite",
        action="store_true",
        help=(
            "Ignore per-PMID rewrite cache and rewrite every paper from scratch."
        ),
    )
    p.add_argument(
        "--rewrite-workers",
        type=int,
        default=1,
        help=(
            "Max papers to rewrite in flight. Call 2 stays sequential per paper. "
            "Use 2 with a local LM Studio slot count of 2–4."
        ),
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--rewriter",
        choices=["heuristic", "gemini", "locally", "openai"],
        default="locally",
        help=(
            "Text rewrite backend. locally = LM Studio / OpenAI-compatible "
            "endpoint (default); openai is an alias for locally; gemini = "
            "Gemini API. heuristic never writes rewrite_cache."
        ),
    )
    p.add_argument(
        "--llm-structure",
        action="store_true",
        help=(
            "If heuristic parse ≠ exact_match, ask an LLM for a layout plan "
            "and re-parse (coords still come from XML). Skips tables with no "
            "xyz columns and tables listed in the cache misses list."
        ),
    )
    p.add_argument(
        "--llm-structure-cache",
        type=Path,
        default=None,
        help=(
            "JSON cache for successful LLM structure hints and miss ids "
            "(default: data/<dataset>/processed/llm_structure_cache.json). "
            "Delete this file after changing llm_structure prompts."
        ),
    )
    p.add_argument(
        "--llm-provider",
        choices=["gemini", "locally"],
        default=None,
        help=(
            "Provider for --llm-structure. Defaults to --rewriter when that is "
            "gemini/locally, otherwise gemini."
        ),
    )
    p.add_argument(
        "--llm-coord-space",
        action="store_true",
        help=(
            "If regex cannot find MNI/Talairach in caption, notes, or headers, "
            "ask an LLM to extract coordinate space from paper methods "
            "(one call per PMID)."
        ),
    )
    p.add_argument(
        "--coord-space-provider",
        choices=["gemini", "locally"],
        default=None,
        help=(
            "Provider for --llm-coord-space. Defaults to gemini. "
            "Independent of --llm-provider."
        ),
    )
    p.add_argument(
        "--llm-coord-space-cache",
        type=Path,
        default=None,
        help=(
            "JSON cache for LLM coordinate-space results keyed by PMID "
            "(default: data/<dataset>/processed/llm_coord_space_cache.json). "
            "Delete this file after changing coord-space prompts."
        ),
    )
    p.add_argument(
        "--coord-space-csv",
        type=Path,
        default=None,
        help=(
            "Pubget coordinate_space.csv (pmcid, coordinate_space). "
            "Default: {articles-root}/../subset_allArticles_extractedData/"
            "coordinate_space.csv"
        ),
    )
    p.add_argument(
        "--include-results",
        action="store_true",
        help="Include Results paragraphs that xref the table (slower)",
    )
    p.add_argument(
        "--paraphrase-provider",
        choices=["gemini", "locally", "openai"],
        default="locally",
        help="JSON client for --step paraphrase. openai is an alias for locally.",
    )
    p.add_argument(
        "--paraphrase-workers",
        type=int,
        default=1,
        help="Papers to paraphrase at once.",
    )
    p.add_argument(
        "--force-paraphrase",
        action="store_true",
        help="Ignore paraphrase cache hits and call the model again.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--keyword-split",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Hold out leftover papers whose kept keywords overlap the test set. "
            "Default is a random PMID split with no keyword dropping. "
            "Use --keyword-split for the harder hold-out; --no-keyword-split "
            "for the random sanity-check split."
        ),
    )
    p.add_argument(
        "--test-ratio",
        type=float,
        default=0.10,
        help="Fill test with whole papers until this share of original blocks.",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help=(
            "Fill val from leftover papers using this share of leftover blocks "
            "(after keyword dropping when --keyword-split is on)."
        ),
    )
    p.add_argument(
        "--snapshot-inventory",
        type=Path,
        default=None,
        help=(
            "After parse, copy table_inventory.jsonl to this path "
            "(e.g. data/<dataset>/processed/baselines/table_inventory_before.jsonl)"
        ),
    )
    p.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help=(
            "After parse, diff current inventory against this baseline "
            "and write parse_diff.json"
        ),
    )
    p.add_argument(
        "--parse-diff-out",
        type=Path,
        default=None,
        help="Output path for --compare-baseline (default: the dataset processed/parse_diff.json)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.step in {"inventory", "all"}:
        step_inventory(args)
    if args.step in {"parse", "all"}:
        step_parse_validate(args)
    if args.step in {"text", "all"}:
        step_text(args)
    if args.step == "paraphrase":
        step_paraphrase(args)
    if args.step in {"export", "all"}:
        step_export(args)


if __name__ == "__main__":
    main()



