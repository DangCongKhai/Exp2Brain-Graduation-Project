"""Article keywords and test-first keyword-holdout splits."""

from src.pipeline import assign_splits
from src.text.extract_methods import extract_keywords, kept_keywords


def test_extract_keywords_drops_method_noise(tmp_path):
    xml_path = tmp_path / "article.xml"
    xml_path.write_text(
        """
        <article>
          <kwd-group>
            <kwd>looming</kwd>
            <kwd>fMRI</kwd>
            <kwd>blindsight</kwd>
            <kwd>Magnetic Resonance Imaging</kwd>
          </kwd-group>
        </article>
        """,
        encoding="utf-8",
    )
    keywords = extract_keywords(xml_path)
    assert keywords == [
        "looming",
        "fmri",
        "blindsight",
        "magnetic resonance imaging",
    ]
    assert kept_keywords(keywords) == ["looming", "blindsight"]


def _block(pmid: int, block_id: str) -> dict:
    return {
        "pmid": pmid,
        "pmcid": pmid,
        "table_id": "T1",
        "block_id": block_id,
        "table_mode": "single_map",
        "block_labels": {},
        "coordinates": [[0, 0, 0]],
        "n_coordinates": 1,
    }


def test_assign_splits_drops_papers_sharing_test_keywords(monkeypatch):
    monkeypatch.setattr(
        "src.pipeline.random.Random.shuffle", lambda self, sequence: None
    )
    records = (
        [_block(1, f"a{index}") for index in range(3)]
        + [_block(2, f"b{index}") for index in range(3)]
        + [_block(3, "c0")]
        + [_block(4, f"d{index}") for index in range(2)]
        + [_block(5, "e0")]
    )
    kept = {
        1: ["looming"],
        2: ["looming"],
        3: ["n-back"],
        4: ["stroop"],
        5: [],
    }
    assigned, stats = assign_splits(
        records,
        seed=0,
        test_ratio=0.30,
        val_ratio=0.50,
        kept_keywords_by_pmid=kept,
    )
    by_pmid = {int(record["pmid"]): record["split"] for record in assigned}
    assert by_pmid[1] == "test"
    assert 2 not in by_pmid
    assert by_pmid[3] == "val"
    assert by_pmid[4] == "val"
    assert by_pmid[5] == "train"
    assert stats["n_pmids_dropped_keyword_overlap"] == 1
    assert stats["n_blocks_dropped_keyword_overlap"] == 3
