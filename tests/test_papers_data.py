"""Tests for the papers_data PMCID layout, copy, and OAI unwrap."""

from __future__ import annotations

from pathlib import Path

from src.ids import (
    build_mapping_from_articles,
    build_pmcid_path_index,
    mapping_paths_for_articles_root,
)
from src.pipeline import _construct_coordinate_space_path
from src.papers_data import (
    copy_pubget_paper,
    missing_pmcids,
    unwrap_oai_article,
    write_tables_xml_from_article,
)
from src.tables.parse_blocks import iter_extracted_tables


PUBGET_TABLES_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<extracted-tables-set>
  <extracted-table>
    <table-id>T1</table-id>
    <table-label>Table 1</table-label>
    <table-caption>Speech contrast</table-caption>
    <original-table>
      <table-wrap id="T1">
        <label>Table 1</label>
        <caption><p>Speech contrast</p></caption>
        <table><tr><td>-59, -33, 9</td></tr></table>
      </table-wrap>
    </original-table>
  </extracted-table>
</extracted-tables-set>
"""

ARTICLE_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front>
    <article-meta>
      <article-id pub-id-type="pmid">15953396</article-id>
      <article-id pub-id-type="pmcid">PMC1143777</article-id>
    </article-meta>
  </front>
  <body>
    <table-wrap id="T1">
      <label>Table 1</label>
      <caption><p>Speech contrast</p></caption>
      <table><tr><td>-59, -33, 9</td></tr></table>
    </table-wrap>
  </body>
</article>
"""

OAI_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <GetRecord>
    <record>
      <metadata>
        <article xmlns="https://jats.nlm.nih.gov/ns/archiving/1.3/">
          <front>
            <article-meta>
              <article-id pub-id-type="pmid">15953396</article-id>
            </article-meta>
          </front>
          <body>
            <table-wrap id="T1">
              <label>Table 1</label>
              <caption><p>Speech contrast</p></caption>
              <table><tr><td>1</td></tr></table>
            </table-wrap>
          </body>
        </article>
      </metadata>
    </record>
  </GetRecord>
</OAI-PMH>
"""


def test_missing_pmcids_keeps_request_order_and_skips_local_ids():
    requested = ["PMC4987434", "1143777", "4454415"]
    local = {"1143777"}
    assert missing_pmcids(requested, local) == ["4987434", "4454415"]


def test_copy_pubget_paper_writes_pmcid_folder_and_keeps_source(tmp_path):
    source_dir = tmp_path / "pubget" / "pmcid_1143777"
    source_dir.mkdir(parents=True)
    (source_dir / "article.xml").write_text(ARTICLE_XML, encoding="utf-8")
    tables_dir = source_dir / "tables"
    tables_dir.mkdir()
    (tables_dir / "tables.xml").write_text(PUBGET_TABLES_XML, encoding="utf-8")

    destination_root = tmp_path / "papers_data"
    manifest = copy_pubget_paper(
        pmcid="1143777",
        article_xml=source_dir / "article.xml",
        tables_xml=tables_dir / "tables.xml",
        papers_root=destination_root,
    )

    copied = destination_root / "1143777"
    assert (copied / "article.xml").exists()
    assert (copied / "tables.xml").exists()
    assert (source_dir / "article.xml").exists()
    assert (tables_dir / "tables.xml").exists()
    assert manifest.pmcid == "1143777"
    assert manifest.pmid == 15953396
    assert manifest.source == "pubget"
    table_ids = [item["table_id"] for item in iter_extracted_tables(copied / "tables.xml")]
    assert table_ids == ["T1"]


def test_unwrap_oai_article_reports_cannot_disseminate():
    oai_error = """\
<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <error code="cannotDisseminateFormat">The document is unsupported for the given prefix.</error>
</OAI-PMH>
"""
    try:
        unwrap_oai_article(oai_error)
    except ValueError as exc:
        assert "cannotDisseminateFormat" in str(exc)
    else:
        raise AssertionError("expected an OAI error")


def test_unwrap_oai_article_reads_namespaced_record():
    article = unwrap_oai_article(OAI_XML)
    tables_xml, n_with_table, n_without_table = write_tables_xml_from_article(article)
    assert n_with_table == 1
    assert n_without_table == 0
    assert "table-wrap" in tables_xml
    assert "T1" in tables_xml


def test_path_index_reads_papers_data_and_pubget_layouts(tmp_path):
    papers_root = tmp_path / "papers_data"
    paper_dir = papers_root / "1143777"
    paper_dir.mkdir(parents=True)
    (paper_dir / "article.xml").write_text(ARTICLE_XML, encoding="utf-8")
    (paper_dir / "tables.xml").write_text(
        "<tables><table-wrap id='T1'><table><tr><td>1</td></tr></table></table-wrap></tables>",
        encoding="utf-8",
    )

    pubget_root = tmp_path / "articles"
    pubget_dir = pubget_root / "8a8" / "pmcid_1143777"
    pubget_dir.mkdir(parents=True)
    (pubget_dir / "article.xml").write_text(ARTICLE_XML, encoding="utf-8")
    pubget_tables = pubget_dir / "tables"
    pubget_tables.mkdir()
    (pubget_tables / "tables.xml").write_text(PUBGET_TABLES_XML, encoding="utf-8")

    papers_index = build_pmcid_path_index(papers_root, relative_to=tmp_path)
    pubget_index = build_pmcid_path_index(pubget_root, relative_to=tmp_path)
    assert papers_index["1143777"]["article"] == "papers_data/1143777/article.xml"
    assert papers_index["1143777"]["tables"] == "papers_data/1143777/tables.xml"
    assert pubget_index["1143777"]["tables"].endswith("tables/tables.xml")

    mapping = build_mapping_from_articles(papers_root, tmp_path / "papers_map.tsv")
    assert int(mapping.iloc[0]["pmid"]) == 15953396
    assert int(mapping.iloc[0]["pmcid"]) == 1143777


def test_papers_data_root_uses_separate_mapping_files(tmp_path):
    mapping_path, paths_path = mapping_paths_for_articles_root(
        tmp_path, tmp_path / "papers_data"
    )
    assert mapping_path == tmp_path / "data/mappings/papers_data_pmid_pmcid.tsv"
    assert paths_path == tmp_path / "data/mappings/papers_data_paths.json"

    old_mapping, old_paths = mapping_paths_for_articles_root(
        tmp_path,
        tmp_path / "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050/articles",
    )
    assert old_mapping == tmp_path / "data/mappings/pmid_pmcid.tsv"
    assert old_paths == tmp_path / "data/mappings/pmcid_paths.json"


def test_papers_data_keeps_pubget_coordinate_space_csv(tmp_path):
    args = type("Args", (), {"coord_space_csv": None, "articles_root": tmp_path / "papers_data"})()
    csv_path = _construct_coordinate_space_path(tmp_path, args)
    assert csv_path == (
        tmp_path
        / "pubget_data/pmcidList_ed75c94342822f9a8aeca70888f6c050"
        / "subset_allArticles_extractedData"
        / "coordinate_space.csv"
    )
