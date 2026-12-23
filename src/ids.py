"""PMID ↔ PMCID mapping and article path lookup."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_ARTICLES_ROOT = Path(
    "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050/articles"
)
PAPERS_DATA_ROOT_NAME = "papers_data"
PUBGET_COORDINATE_SPACE_CSV = Path(
    "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050"
    "/subset_allArticles_extractedData/coordinate_space.csv"
)


def uses_papers_data_layout(articles_root: Path | str) -> bool:
    """Return True when the articles root is the papers_data folder."""
    return Path(articles_root).name == PAPERS_DATA_ROOT_NAME


def mapping_paths_for_articles_root(
    repo_root: Path | str,
    articles_root: Path | str,
) -> tuple[Path, Path]:
    """Return the PMID mapping and path index for one articles root.

    Args:
        repo_root (Path | str): Repository root.
        articles_root (Path | str): Pubget articles folder or ``papers_data``.

    Returns:
        tuple[Path, Path]: Mapping TSV path and PMCID path-index JSON path.
    """
    root = Path(repo_root)
    if uses_papers_data_layout(articles_root):
        return (
            root / "data/mappings/papers_data_pmid_pmcid.tsv",
            root / "data/mappings/papers_data_paths.json",
        )
    return (
        root / "data/mappings/pmid_pmcid.tsv",
        root / "data/mappings/pmcid_paths.json",
    )


def normalize_pmcid(value: str | int | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper().replace("PMC", "")
    return text if text.isdigit() else None


def pmid_to_pmcid(
    pmids: list[int | str],
    *,
    tool: str = "graduation_project",
    email: str = "you@example.com",
    api_key: str | None = None,
    batch_size: int = 200,
    sleep_s: float = 0.4,
) -> dict[str, str]:
    """Map PMIDs to PMCIDs via NCBI ID Converter API."""
    mapping: dict[str, str] = {}
    pmid_strs = [str(p) for p in pmids]
    for i in range(0, len(pmid_strs), batch_size):
        batch = pmid_strs[i : i + batch_size]
        params: dict[str, str] = {
            "ids": ",".join(batch),
            "idtype": "pmid",
            "format": "json",
            "tool": tool,
            "email": email,
        }
        if api_key:
            params["api_key"] = api_key
        url = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        for record in response.json().get("records", []):
            pmid = str(record.get("pmid", ""))
            pmcid = normalize_pmcid(record.get("pmcid"))
            if pmid and pmcid:
                mapping[pmid] = pmcid
        time.sleep(sleep_s)
    return mapping


def extract_pmid_from_article(article_xml: Path | str) -> int | None:
    """Read PMID from a pubget article.xml."""
    from lxml import etree

    tree = etree.parse(str(article_xml))
    root = tree.getroot()
    for element in root.iter():
        tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag
        if tag != "article-id":
            continue
        pub_id_type = (element.get("pub-id-type") or "").lower()
        if pub_id_type in {"pmid", "pubmed"}:
            text = (element.text or "").strip()
            if text.isdigit():
                return int(text)
    return None


def pmcid_from_article_dir(article_dir: Path) -> str | None:
    """Return the numeric PMCID for a Pubget folder or a papers_data folder.

    Args:
        article_dir (Path): Directory that contains ``article.xml``.

    Returns:
        str | None: Numeric PMCID, or None when the folder name is not an id.
    """
    pubget_match = re.match(r"pmcid_(\d+)$", article_dir.name)
    if pubget_match:
        return pubget_match.group(1)
    if article_dir.name.isdigit():
        return article_dir.name
    return None


def tables_xml_for_article_dir(article_dir: Path) -> Path:
    """Return the tables file for a Pubget folder or a papers_data folder.

    Args:
        article_dir (Path): Directory that contains ``article.xml``.

    Returns:
        Path: ``tables/tables.xml`` when that Pubget file exists, otherwise
        the sibling ``tables.xml`` used by ``papers_data``.
    """
    pubget_tables = article_dir / "tables" / "tables.xml"
    if pubget_tables.exists():
        return pubget_tables
    papers_tables = article_dir / "tables.xml"
    if papers_tables.exists():
        return papers_tables
    return pubget_tables


def build_mapping_from_articles(
    articles_root: Path | str,
    mapping_path: Path,
) -> pd.DataFrame:
    """Offline PMID↔PMCID mapping by scanning downloaded article.xml files."""
    root = Path(articles_root)
    rows = []
    for article_xml in root.rglob("article.xml"):
        pmcid_text = pmcid_from_article_dir(article_xml.parent)
        if pmcid_text is None:
            continue
        pmcid = int(pmcid_text)
        pmid = extract_pmid_from_article(article_xml)
        rows.append(
            {
                "pmid": pmid if pmid is not None else pd.NA,
                "pmcid": pmcid,
                "status": "ok" if pmid is not None else "no_pmid_in_xml",
            }
        )
    df = pd.DataFrame(rows)
    # Keep rows with pmid for NeuroQuery joins; also keep pmcid-only for path index
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.dropna(subset=["pmid"]).copy()
    out["pmid"] = out["pmid"].astype(int)
    out["pmcid"] = out["pmcid"].astype(int)
    out.to_csv(mapping_path, sep="\t", index=False)
    return out


def load_or_build_pmid_pmcid(
    pmids: list[int],
    mapping_path: Path,
    *,
    force_refresh: bool = False,
    email: str = "you@example.com",
) -> pd.DataFrame:
    """Load cached mapping TSV or fetch missing PMIDs."""
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, str]] = {}
    if mapping_path.exists() and not force_refresh:
        df = pd.read_csv(mapping_path, sep="\t", dtype=str)
        for _, row in df.iterrows():
            existing[str(row["pmid"])] = {
                "pmid": str(row["pmid"]),
                "pmcid": str(row["pmcid"]) if pd.notna(row["pmcid"]) else "",
                "status": str(row.get("status", "ok")),
            }

    missing = [p for p in pmids if str(p) not in existing]
    if missing:
        logger.info("Fetching PMCID mapping for %d PMIDs", len(missing))
        fetched = pmid_to_pmcid(missing, email=email)
        for pmid in missing:
            pmcid = fetched.get(str(pmid), "")
            existing[str(pmid)] = {
                "pmid": str(pmid),
                "pmcid": pmcid,
                "status": "ok" if pmcid else "no_pmcid",
            }
        out = pd.DataFrame(list(existing.values()))
        out.to_csv(mapping_path, sep="\t", index=False)
    else:
        out = pd.DataFrame(list(existing.values()))

    out["pmid"] = out["pmid"].astype(int)
    out["pmcid"] = out["pmcid"].apply(
        lambda x: int(x) if str(x).isdigit() else pd.NA
    )
    return out


def build_pmcid_path_index(
    articles_root: Path | str = DEFAULT_ARTICLES_ROOT,
    *,
    relative_to: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Scan articles/ and map PMCID → article.xml / tables.xml paths."""
    root = Path(articles_root)
    base = relative_to or root.parent.parent.parent  # repo root heuristic
    index: dict[str, dict[str, str]] = {}
    for article_xml in root.rglob("article.xml"):
        article_dir = article_xml.parent
        pmcid = pmcid_from_article_dir(article_dir)
        if pmcid is None:
            continue
        tables_xml = tables_xml_for_article_dir(article_dir)
        try:
            article_rel = str(article_xml.relative_to(base))
        except ValueError:
            article_rel = str(article_xml)
        try:
            tables_rel = (
                str(tables_xml.relative_to(base)) if tables_xml.exists() else ""
            )
        except ValueError:
            tables_rel = str(tables_xml) if tables_xml.exists() else ""
        index[pmcid] = {"article": article_rel, "tables": tables_rel}
    return index


def save_pmcid_paths(index: dict[str, dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")


def load_pmcid_paths(path: Path) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_pmid_pmcid_map(path: Path) -> dict[int, int]:
    """Load pmid → pmcid from a TSV with columns pmid, pmcid."""
    df = pd.read_csv(path, sep="\t")
    out: dict[int, int] = {}
    for _, row in df.iterrows():
        try:
            out[int(row["pmid"])] = int(row["pmcid"])
        except (TypeError, ValueError, KeyError):
            continue
    return out


def resolve_tables_xml(
    pmid: int,
    *,
    repo_root: Path,
    pmid_pmcid_path: Path | None = None,
    pmcid_paths_path: Path | None = None,
) -> Path | None:
    """Resolve pubget tables.xml for a PMID (not quarantine)."""
    pmid_pmcid_path = pmid_pmcid_path or (repo_root / "data/mappings/pmid_pmcid.tsv")
    pmcid_paths_path = pmcid_paths_path or (
        repo_root / "data/mappings/pmcid_paths.json"
    )
    if not pmid_pmcid_path.exists() or not pmcid_paths_path.exists():
        return None
    pmcid = load_pmid_pmcid_map(pmid_pmcid_path).get(int(pmid))
    if pmcid is None:
        return None
    _article, tables = resolve_article_paths(
        pmcid, load_pmcid_paths(pmcid_paths_path), repo_root=repo_root
    )
    return tables


def resolve_article_paths(
    pmcid: int | str,
    path_index: dict[str, dict[str, str]],
    *,
    repo_root: Path,
) -> tuple[Path | None, Path | None]:
    entry = path_index.get(str(pmcid))
    if not entry:
        return None, None
    article = repo_root / entry["article"] if entry.get("article") else None
    tables = repo_root / entry["tables"] if entry.get("tables") else None
    if article and not article.exists():
        article = None
    if tables and not tables.exists():
        tables = None
    return article, tables
