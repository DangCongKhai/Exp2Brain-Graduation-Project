"""Open the article.xml and tables.xml for a given PMID in Firefox.

Usage:
    python scripts/open_paper.py <PMID>

The script looks up the PMCID from the local mapping, resolves the article
and table XML paths from the path index, and opens both in Firefox.
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

# Allow running from the repo root without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ids import load_pmcid_paths, load_pmid_pmcid_map, resolve_article_paths


def _open_in_browser(url: str) -> None:
    
    try:
        browser = webbrowser.get("firefox")
        browser.open(url)
        print(f"Opened: {url}")
    except webbrowser.Error:
        print(f"Could not open Firefox. URL: {url}")


def open_paper(pmid: int, repo_root: Path) -> None:
    pmid_pmcid_path = repo_root / "data/mappings/pmid_pmcid.tsv"
    pmcid_paths_path = repo_root / "data/mappings/pmcid_paths.json"

    if not pmid_pmcid_path.exists():
        sys.exit(f"Mapping file not found: {pmid_pmcid_path}")
    if not pmcid_paths_path.exists():
        sys.exit(f"Path index not found: {pmcid_paths_path}")

    pmid_pmcid_map = load_pmid_pmcid_map(pmid_pmcid_path)
    pmcid = pmid_pmcid_map.get(pmid)
    if pmcid is None:
        sys.exit(f"PMID {pmid} not found in {pmid_pmcid_path}")

    path_index = load_pmcid_paths(pmcid_paths_path)
    article, tables = resolve_article_paths(pmcid, path_index, repo_root=repo_root)

    if article is None and tables is None:
        sys.exit(f"No files found for PMID {pmid} (PMCID {pmcid})")

    if article:
        paper_url = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/"
        print("Opening paper url: ", paper_url)
        _open_in_browser(paper_url)
    else:
        print(f"article.xml not found for PMCID {pmcid}")

    if tables:
        tables_url = f"file://{os.path.abspath(tables)}"
        print("Opening table url: ", paper_url)
        _open_in_browser(tables_url)
    else:
        print(f"tables.xml not found for PMCID {pmcid}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Open article.xml and tables.xml for a PMID in Firefox."
    )
    parser.add_argument("pmid", type=int, help="PubMed ID to look up")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repo root (default: parent directory of scripts/)",
    )
    args = parser.parse_args()
    print("Opening paper and table")
    open_paper(args.pmid, args.repo_root)


if __name__ == "__main__":
    main()
