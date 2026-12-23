"""Copy Pubget papers and download PMC articles into papers_data/<pmcid>/."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import requests
from lxml import etree
from pydantic import BaseModel, Field

from src.ids import (
    extract_pmid_from_article,
    normalize_pmcid,
    save_pmcid_paths,
)
from src.tables.parse_blocks import (
    iter_extracted_tables,
    parse_table_element,
    select_extracted_table,
)
from src.tables.validate import as_coord_set, reconcile

OAI_BASE_URL = "https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/"
OAI_REQUESTS_PER_SECOND = 3
OAI_HEADERS = {
    "Accept-Encoding": "gzip, deflate",
    "User-Agent": "graduation-project-pmc-fetch/1.0",
}
PERMANENT_FETCH_STATUSES = {
    "oai_error",
    "no_article",
}


class PaperManifest(BaseModel):
    """One papers_data folder."""

    pmcid: str
    pmid: int | None = None
    source: str
    license_text: str = ""
    n_table_wraps_with_table: int = 0
    n_table_wraps_without_table: int = 0
    status: str = "ok"


class FetchProgressRecord(BaseModel):
    """One finished download attempt."""

    pmcid: str
    status: str
    detail: str = ""


class FetchSummary(BaseModel):
    """Counts written after copy, download, and coordinate checks."""

    n_copied_pubget: int = 0
    n_copy_failed: int = 0
    n_requested_missing: int = 0
    n_request_failed: int = 0
    n_oai_error: int = 0
    n_full_text: int = 0
    n_no_pmid: int = 0
    n_tables_with_cells: int = 0
    n_matching_coordinate_tables: int = 0
    n_verified_contrast_blocks: int = 0
    n_new_matching_coordinate_tables: int = 0
    n_new_verified_contrast_blocks: int = 0
    n_copied_table_id_mismatches: int = 0
    copy_failures: list[str] = Field(default_factory=list)


def local_tag_name(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def strip_namespaces(element: etree._Element) -> etree._Element:
    """Remove XML namespaces so the existing table parser can read the file.

    Args:
        element (etree._Element): Parsed article or table node.

    Returns:
        etree._Element: The same node, with local tag names only.
    """
    for node in element.iter():
        if isinstance(node.tag, str):
            node.tag = local_tag_name(node.tag)
        namespaced_attributes = [
            attribute_name
            for attribute_name in node.attrib
            if "}" in attribute_name
        ]
        for attribute_name in namespaced_attributes:
            local_name = local_tag_name(attribute_name)
            node.attrib[local_name] = node.attrib.pop(attribute_name)
    etree.cleanup_namespaces(element)
    return element


def missing_pmcids(requested_ids: Iterable[str], local_ids: set[str]) -> list[str]:
    """Return requested PMCIDs that are not already local, in request order.

    Args:
        requested_ids (Iterable[str]): IDs from pmcids.txt.
        local_ids (set[str]): PMCIDs that already have a local article.

    Returns:
        list[str]: Numeric PMCIDs still missing.
    """
    missing: list[str] = []
    seen: set[str] = set()
    for raw_id in requested_ids:
        pmcid = normalize_pmcid(raw_id)
        if pmcid is None or pmcid in local_ids or pmcid in seen:
            continue
        seen.add(pmcid)
        missing.append(pmcid)
    return missing


def read_requested_pmcids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def paper_folder(papers_root: Path, pmcid: str) -> Path:
    return papers_root / pmcid


def paper_folder_is_complete(folder: Path) -> bool:
    return (
        (folder / "article.xml").exists()
        and (folder / "tables.xml").exists()
        and (folder / "manifest.json").exists()
    )


def write_xml(path: Path, element: etree._Element) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = etree.tostring(
        element,
        encoding="utf-8",
        xml_declaration=True,
    )
    path.write_bytes(xml_bytes)


def parse_xml_bytes(xml_bytes: bytes) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False, huge_tree=True)
    return etree.fromstring(xml_bytes, parser=parser)


def oai_error_message(root: etree._Element) -> str | None:
    for element in root.iter():
        if local_tag_name(element.tag) != "error":
            continue
        code = element.get("code") or ""
        text = " ".join("".join(element.itertext()).split())
        if code and text:
            return f"{code}: {text}"
        return text or code or "oai_error"
    return None


def find_article_element(root: etree._Element) -> etree._Element | None:
    if local_tag_name(root.tag) == "article":
        return root
    for element in root.iter():
        if local_tag_name(element.tag) == "article":
            return element
    return None


def unwrap_oai_article(oai_xml: str | bytes) -> etree._Element:
    """Return the JATS article from an OAI GetRecord response.

    Args:
        oai_xml (str | bytes): Raw OAI response.

    Returns:
        etree._Element: The ``article`` element, namespaces removed.

    Raises:
        ValueError: The response is an OAI error or contains no article.
    """
    xml_bytes = oai_xml.encode("utf-8") if isinstance(oai_xml, str) else oai_xml
    root = parse_xml_bytes(xml_bytes)
    error_message = oai_error_message(root)
    if error_message:
        raise ValueError(error_message)
    article = find_article_element(root)
    if article is None:
        raise ValueError("no_article")
    copied = etree.fromstring(etree.tostring(article))
    return strip_namespaces(copied)


def extract_license_text(article: etree._Element) -> str:
    for element in article.iter():
        if local_tag_name(element.tag) in {"license-p", "license"}:
            text = " ".join("".join(element.itertext()).split())
            if text:
                return text
    return ""


def iter_table_wraps(article: etree._Element) -> list[etree._Element]:
    wraps: list[etree._Element] = []
    for element in article.iter():
        if local_tag_name(element.tag) == "table-wrap":
            wraps.append(element)
    return wraps


def table_wrap_has_table(wrap: etree._Element) -> bool:
    for element in wrap.iter():
        if element is wrap:
            continue
        if local_tag_name(element.tag) == "table":
            return True
    return False


def write_tables_xml_from_article(
    article: etree._Element,
) -> tuple[str, int, int]:
    """Build a papers_data tables.xml from every table-wrap in the article.

    Args:
        article (etree._Element): Unwrapped JATS article.

    Returns:
        tuple[str, int, int]: XML text, wraps with a table, wraps without a table.
    """
    tables_root = etree.Element("tables")
    n_with_table = 0
    n_without_table = 0
    for wrap in iter_table_wraps(article):
        copied = etree.fromstring(etree.tostring(wrap))
        strip_namespaces(copied)
        tables_root.append(copied)
        if table_wrap_has_table(copied):
            n_with_table += 1
        else:
            n_without_table += 1
    xml_text = etree.tostring(
        tables_root,
        encoding="unicode",
        pretty_print=False,
    )
    return xml_text, n_with_table, n_without_table


def write_tables_xml_from_pubget(tables_xml_path: Path) -> tuple[str, int, int]:
    """Copy Pubget table-wrap elements into the papers_data tables.xml form.

    Args:
        tables_xml_path (Path): Pubget ``tables/tables.xml``.

    Returns:
        tuple[str, int, int]: XML text, wraps with a table, wraps without a table.
    """
    tree = etree.parse(str(tables_xml_path))
    root = tree.getroot()
    tables_root = etree.Element("tables")
    n_with_table = 0
    n_without_table = 0
    for extracted in root.iter():
        if local_tag_name(extracted.tag) != "extracted-table":
            continue
        wrap = None
        for element in extracted.iter():
            if local_tag_name(element.tag) == "table-wrap":
                wrap = element
                break
        if wrap is None:
            n_without_table += 1
            continue
        copied = etree.fromstring(etree.tostring(wrap))
        strip_namespaces(copied)
        if not copied.get("id"):
            table_id = ""
            for child in extracted:
                if local_tag_name(child.tag) == "table-id":
                    table_id = (child.text or "").strip()
                    break
            if table_id:
                copied.set("id", table_id)
        tables_root.append(copied)
        if table_wrap_has_table(copied):
            n_with_table += 1
        else:
            n_without_table += 1
    xml_text = etree.tostring(tables_root, encoding="unicode")
    return xml_text, n_with_table, n_without_table


def write_manifest(folder: Path, manifest: PaperManifest) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )


def load_manifest(folder: Path) -> PaperManifest:
    payload = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return PaperManifest.model_validate(payload)


def copy_pubget_paper(
    *,
    pmcid: str,
    article_xml: Path,
    tables_xml: Path,
    papers_root: Path,
) -> PaperManifest:
    """Copy one Pubget paper into papers_data/<pmcid>/ and leave the source files.

    Args:
        pmcid (str): Numeric PMCID.
        article_xml (Path): Existing Pubget article.xml.
        tables_xml (Path): Existing Pubget tables/tables.xml.
        papers_root (Path): Destination root, usually ``papers_data``.

    Returns:
        PaperManifest: Manifest written beside the copied files.
    """
    folder = paper_folder(papers_root, pmcid)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(article_xml, folder / "article.xml")
    tables_text, n_with_table, n_without_table = write_tables_xml_from_pubget(tables_xml)
    (folder / "tables.xml").write_text(tables_text, encoding="utf-8")
    pmid = extract_pmid_from_article(folder / "article.xml")
    manifest = PaperManifest(
        pmcid=pmcid,
        pmid=pmid,
        source="pubget",
        n_table_wraps_with_table=n_with_table,
        n_table_wraps_without_table=n_without_table,
        status="ok" if pmid is not None else "no_pmid",
    )
    write_manifest(folder, manifest)
    return manifest


def save_downloaded_paper(
    *,
    pmcid: str,
    oai_xml: bytes,
    papers_root: Path,
) -> PaperManifest:
    """Write one OAI article into papers_data/<pmcid>/.

    Args:
        pmcid (str): Numeric PMCID used as the folder name.
        oai_xml (bytes): Raw OAI response.
        papers_root (Path): Destination root.

    Returns:
        PaperManifest: Manifest for the saved paper.
    """
    folder = paper_folder(papers_root, pmcid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "oai.xml").write_bytes(oai_xml)
    article = unwrap_oai_article(oai_xml)
    write_xml(folder / "article.xml", article)
    tables_text, n_with_table, n_without_table = write_tables_xml_from_article(article)
    (folder / "tables.xml").write_text(tables_text, encoding="utf-8")
    pmid = extract_pmid_from_article(folder / "article.xml")
    manifest = PaperManifest(
        pmcid=pmcid,
        pmid=pmid,
        source="oai",
        license_text=extract_license_text(article),
        n_table_wraps_with_table=n_with_table,
        n_table_wraps_without_table=n_without_table,
        status="ok" if pmid is not None else "no_pmid",
    )
    write_manifest(folder, manifest)
    return manifest


def fetch_oai_record(pmcid: str, *, session: requests.Session | None = None) -> bytes:
    """Download one PMC OAI full-text record.

    Args:
        pmcid (str): Numeric PMCID.
        session (requests.Session | None): Optional reused HTTP session.

    Returns:
        bytes: Raw response body.
    """
    client = session or requests.Session()
    response = client.get(
        OAI_BASE_URL,
        params={
            "verb": "GetRecord",
            "identifier": f"oai:pubmedcentral.nih.gov:{pmcid}",
            "metadataPrefix": "pmc",
        },
        headers=OAI_HEADERS,
        timeout=120,
    )
    # PMC returns HTTP 400 with an OAI <error> when full text cannot be reused.
    if response.status_code == 400 and b"<error" in response.content:
        return response.content
    response.raise_for_status()
    return response.content


def append_progress(path: Path, record: FetchProgressRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def load_progress(path: Path) -> dict[str, FetchProgressRecord]:
    records: dict[str, FetchProgressRecord] = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = FetchProgressRecord.model_validate_json(line)
            records[record.pmcid] = record
    return records


def copy_indexed_pubget_papers(
    *,
    repo_root: Path,
    path_index: dict[str, dict[str, str]],
    papers_root: Path,
) -> tuple[int, list[str]]:
    """Copy every indexed Pubget paper into papers_data.

    Args:
        repo_root (Path): Repository root.
        path_index (dict): Current pmcid_paths.json contents.
        papers_root (Path): Destination root.

    Returns:
        tuple[int, list[str]]: Successful copies and PMCIDs that failed.
    """
    n_copied = 0
    failures: list[str] = []
    for pmcid, entry in sorted(path_index.items()):
        folder = paper_folder(papers_root, pmcid)
        if paper_folder_is_complete(folder):
            n_copied += 1
            continue
        article_rel = entry.get("article") or ""
        tables_rel = entry.get("tables") or ""
        article_xml = repo_root / article_rel
        tables_xml = repo_root / tables_rel
        if not article_xml.exists() or not tables_xml.exists():
            failures.append(pmcid)
            continue
        try:
            copy_pubget_paper(
                pmcid=pmcid,
                article_xml=article_xml,
                tables_xml=tables_xml,
                papers_root=papers_root,
            )
        except (OSError, etree.XMLSyntaxError, ValueError):
            failures.append(pmcid)
            continue
        n_copied += 1
    return n_copied, failures


def download_missing_papers(
    *,
    missing_ids: list[str],
    papers_root: Path,
    progress_path: Path,
    sleep_s: float = 1.0 / OAI_REQUESTS_PER_SECOND,
) -> dict[str, int]:
    """Download every missing PMCID, resuming from the progress log.

    Args:
        missing_ids (list[str]): PMCIDs to fetch.
        papers_root (Path): Destination root.
        progress_path (Path): JSONL resume log.
        sleep_s (float): Delay between requests. Default stays within 3 rps.

    Returns:
        dict[str, int]: Counts of full text, OAI errors, and request failures.
    """
    progress = load_progress(progress_path)
    counts = {"n_full_text": 0, "n_oai_error": 0, "n_request_failed": 0, "n_no_pmid": 0}
    session = requests.Session()
    for index, pmcid in enumerate(missing_ids, start=1):
        folder = paper_folder(papers_root, pmcid)
        if paper_folder_is_complete(folder):
            manifest = load_manifest(folder)
            counts["n_full_text"] += 1
            if manifest.pmid is None:
                counts["n_no_pmid"] += 1
            continue
        previous = progress.get(pmcid)
        if previous is not None and previous.status in PERMANENT_FETCH_STATUSES:
            if previous.status == "oai_error":
                counts["n_oai_error"] += 1
            else:
                counts["n_request_failed"] += 1
            continue
        try:
            oai_xml = fetch_oai_record(pmcid, session=session)
            manifest = save_downloaded_paper(
                pmcid=pmcid,
                oai_xml=oai_xml,
                papers_root=papers_root,
            )
        except requests.RequestException as exc:
            append_progress(
                progress_path,
                FetchProgressRecord(pmcid=pmcid, status="request_failed", detail=str(exc)),
            )
            counts["n_request_failed"] += 1
            time.sleep(sleep_s)
            continue
        except ValueError as exc:
            detail = str(exc)
            status = "no_article" if detail == "no_article" else "oai_error"
            append_progress(
                progress_path,
                FetchProgressRecord(pmcid=pmcid, status=status, detail=detail),
            )
            if status == "oai_error":
                counts["n_oai_error"] += 1
            else:
                counts["n_request_failed"] += 1
            time.sleep(sleep_s)
            continue
        append_progress(
            progress_path,
            FetchProgressRecord(pmcid=pmcid, status="ok", detail=manifest.status),
        )
        counts["n_full_text"] += 1
        if manifest.pmid is None:
            counts["n_no_pmid"] += 1
        if index == 1 or index % 50 == 0 or index == len(missing_ids):
            print(
                f"downloaded {index}/{len(missing_ids)} "
                f"full_text={counts['n_full_text']} "
                f"oai_error={counts['n_oai_error']} "
                f"request_failed={counts['n_request_failed']}",
                flush=True,
            )
        time.sleep(sleep_s)
    return counts


def build_papers_data_index(
    papers_root: Path,
    *,
    repo_root: Path,
) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    if not papers_root.exists():
        return index
    for folder in sorted(papers_root.iterdir()):
        if not folder.is_dir() or not folder.name.isdigit():
            continue
        article_xml = folder / "article.xml"
        tables_xml = folder / "tables.xml"
        if not article_xml.exists():
            continue
        index[folder.name] = {
            "article": str(article_xml.relative_to(repo_root)),
            "tables": str(tables_xml.relative_to(repo_root)) if tables_xml.exists() else "",
        }
    return index


def write_papers_data_mappings(
    *,
    papers_root: Path,
    repo_root: Path,
    paths_out: Path,
    pmid_map_out: Path,
) -> None:
    index = build_papers_data_index(papers_root, repo_root=repo_root)
    save_pmcid_paths(index, paths_out)
    rows = ["pmid\tpmcid\tstatus"]
    for pmcid, entry in index.items():
        article_xml = repo_root / entry["article"]
        pmid = extract_pmid_from_article(article_xml)
        if pmid is None:
            continue
        rows.append(f"{pmid}\t{pmcid}\tok")
    pmid_map_out.parent.mkdir(parents=True, exist_ok=True)
    pmid_map_out.write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_neuroquery_coords(
    coords_path: Path,
) -> dict[tuple[int, str], set[tuple[float, float, float]]]:
    expected: dict[tuple[int, str], set[tuple[float, float, float]]] = {}
    with coords_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["pmid"]), str(row["table_id"]))
            expected.setdefault(key, set()).add(
                (float(row["x"]), float(row["y"]), float(row["z"]))
            )
    return {key: as_coord_set(coords) for key, coords in expected.items()}


def table_ids_from_tables_xml(tables_xml: Path) -> list[str]:
    return [item["table_id"] for item in iter_extracted_tables(tables_xml)]


def verify_copied_table_ids(
    *,
    repo_root: Path,
    pubget_index: dict[str, dict[str, str]],
    papers_root: Path,
) -> int:
    mismatches = 0
    for pmcid, entry in pubget_index.items():
        old_tables = repo_root / (entry.get("tables") or "")
        new_tables = paper_folder(papers_root, pmcid) / "tables.xml"
        if not old_tables.exists() or not new_tables.exists():
            mismatches += 1
            continue
        if table_ids_from_tables_xml(old_tables) != table_ids_from_tables_xml(new_tables):
            mismatches += 1
    return mismatches


def verify_coordinates(
    *,
    papers_root: Path,
    expected_coords: dict[tuple[int, str], set[tuple[float, float, float]]],
    source: str | None = None,
) -> tuple[int, int, int]:
    """Compare parsed papers_data tables with NeuroQuery coordinates.

    Args:
        papers_root (Path): papers_data root.
        expected_coords (dict): NeuroQuery peaks keyed by PMID and table id.
        source (str | None): If set, count only manifests with this source.

    Returns:
        tuple[int, int, int]: Tables with cells, matching tables, verified blocks.
    """
    expected_by_pmid: dict[int, list[str]] = {}
    for pmid, table_id in expected_coords:
        expected_by_pmid.setdefault(pmid, []).append(table_id)

    n_tables_with_cells = 0
    n_matching = 0
    n_blocks = 0
    if not papers_root.exists():
        return 0, 0, 0
    for folder in papers_root.iterdir():
        if not paper_folder_is_complete(folder):
            continue
        manifest = load_manifest(folder)
        if source is not None and manifest.source != source:
            continue
        extracted = list(iter_extracted_tables(folder / "tables.xml"))
        n_tables_with_cells += len(extracted)
        if manifest.pmid is None:
            continue
        for table_id in expected_by_pmid.get(manifest.pmid, []):
            selected = select_extracted_table(extracted, table_id=table_id)
            if selected is None:
                continue
            parsed = parse_table_element(
                selected["table_element"],
                table_id=selected["table_id"],
                table_label=selected["table_label"],
                caption=selected["caption"],
                table_notes=selected.get("table_notes") or "",
            )
            result = reconcile(parsed, expected_coords[(manifest.pmid, table_id)])
            if result["status"] != "exact_match":
                continue
            n_matching += 1
            n_blocks += len(parsed.blocks)
    return n_tables_with_cells, n_matching, n_blocks


def append_fetch_counts_to_log(log_path: Path, summary: FetchSummary) -> None:
    """Append fetch counts under the v5 snapshot. Leave the snapshot numbers unchanged.

    Args:
        log_path (Path): docs/DATA_EXPERIMENT_LOG.md.
        summary (FetchSummary): Counts from the copy, download, and checks.
    """
    marker = "**PMC fetch after the v5 snapshot**"
    text = log_path.read_text(encoding="utf-8")
    block = "\n".join(
        [
            marker,
            "",
            "The v5 snapshot above is unchanged. These counts are the Pubget copy and the missing-paper download.",
            "",
            f"- Copied Pubget papers: {summary.n_copied_pubget}",
            f"- Copy failures: {summary.n_copy_failed}",
            f"- Requested missing PMCIDs: {summary.n_requested_missing}",
            f"- Request failures: {summary.n_request_failed}",
            f"- OAI errors: {summary.n_oai_error}",
            f"- Full-text articles saved: {summary.n_full_text}",
            f"- Papers with no PMID: {summary.n_no_pmid}",
            f"- Tables with cells: {summary.n_tables_with_cells}",
            f"- Matching coordinate tables: {summary.n_matching_coordinate_tables}",
            f"- Verified contrast blocks: {summary.n_verified_contrast_blocks}",
            f"- New downloaded tables with matching coordinates: {summary.n_new_matching_coordinate_tables}",
            f"- New downloaded verified contrast blocks: {summary.n_new_verified_contrast_blocks}",
            f"- Copied papers whose table ids changed: {summary.n_copied_table_id_mismatches}",
            "",
        ]
    )
    if marker in text:
        before, _separator, _after = text.partition(marker)
        log_path.write_text(before.rstrip() + "\n\n" + block, encoding="utf-8")
        return
    log_path.write_text(text.rstrip() + "\n\n" + block, encoding="utf-8")
