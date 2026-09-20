"""Article keywords and test-first keyword-holdout splits."""

import json

from src.pipeline import assign_splits, build_parser
from src.text.extract_methods import (
    cache_methods,
    coord_space_excerpt_from_chunks,
    extract_keywords,
    kept_keywords,
    methods_excerpt_from_chunks,
)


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


_TOY_METHODS_CHUNKS = [
    {
        "title": "Participants",
        "text": "Twenty adults were scanned.",
    },
    {
        "title": "Stimuli",
        "text": "Faces and shapes.",
    },
    {
        "title": "Image acquisition",
        "text": "EPI images were acquired on a 3T scanner.",
    },
]


def test_rewrite_excerpt_drops_participants_keeps_stimuli():
    excerpt = methods_excerpt_from_chunks(_TOY_METHODS_CHUNKS)
    assert "Stimuli" in excerpt
    assert "Faces and shapes" in excerpt
    assert "Participants" not in excerpt
    assert "Twenty adults" not in excerpt


def test_coord_space_excerpt_drops_stimuli_and_participants():
    excerpt = coord_space_excerpt_from_chunks(_TOY_METHODS_CHUNKS)
    assert "Image acquisition" in excerpt
    assert "EPI images" in excerpt
    assert "Stimuli" not in excerpt
    assert "Participants" not in excerpt


def test_stale_methods_cache_without_coord_space_excerpt_reextracts(tmp_path):
    article_path = tmp_path / "article.xml"
    article_path.write_text(
        """
        <article>
          <front><article-meta>
            <title-group><article-title>Toy fMRI study</article-title></title-group>
            <abstract><p>Abstract text.</p></abstract>
          </article-meta></front>
          <body>
            <sec sec-type="methods">
              <title>Methods</title>
              <sec><title>Participants</title><p>Twenty adults.</p></sec>
              <sec><title>Stimuli</title><p>Faces and shapes.</p></sec>
              <sec><title>Image acquisition</title><p>EPI on a 3T scanner.</p></sec>
            </sec>
          </body>
        </article>
        """,
        encoding="utf-8",
    )
    cache_dir = tmp_path / "methods_cache"
    cache_dir.mkdir()
    stale_path = cache_dir / "1.json"
    stale_path.write_text(
        json.dumps(
            {
                "title": "stale",
                "abstract": "",
                "methods_chunks": [],
                "methods_excerpt": "Participants: stale participants.",
            }
        ),
        encoding="utf-8",
    )
    data = cache_methods(article_path, cache_dir, 1)
    assert "coord_space_excerpt" in data
    assert "Participants" not in data["methods_excerpt"]
    assert "Stimuli" in data["methods_excerpt"]
    assert "Image acquisition" in data["coord_space_excerpt"]
    assert "Stimuli" not in data["coord_space_excerpt"]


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
        keyword_split=True,
    )
    by_pmid = {int(record["pmid"]): record["split"] for record in assigned}
    assert by_pmid[1] == "test"
    assert 2 not in by_pmid
    assert by_pmid[3] == "val"
    assert by_pmid[4] == "val"
    assert by_pmid[5] == "train"
    assert stats["n_pmids_dropped_keyword_overlap"] == 1
    assert stats["n_blocks_dropped_keyword_overlap"] == 3
    assert stats["keyword_split"] is True


def test_assign_splits_random_keeps_keyword_overlap(monkeypatch):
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
        keyword_split=False,
    )
    by_pmid = {int(record["pmid"]): record["split"] for record in assigned}
    assert by_pmid[1] == "test"
    assert by_pmid[2] == "val"
    assert by_pmid[3] == "val"
    assert by_pmid[4] == "train"
    assert by_pmid[5] == "train"
    assert stats["n_pmids_dropped_keyword_overlap"] == 0
    assert stats["n_blocks_dropped_keyword_overlap"] == 0
    assert stats["keyword_split"] is False
    assert len(assigned) == len(records)


def test_keyword_split_flag_on_parser():
    default = build_parser().parse_args(["--step", "export"])
    assert default.keyword_split is False
    enabled = build_parser().parse_args(["--step", "export", "--keyword-split"])
    assert enabled.keyword_split is True
    disabled = build_parser().parse_args(
        ["--step", "export", "--no-keyword-split"]
    )
    assert disabled.keyword_split is False

