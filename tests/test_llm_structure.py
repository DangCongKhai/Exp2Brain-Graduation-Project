"""Tests for LLM table-structure JSON → parse hint and Gemini rewriter."""

import json

from lxml import etree

from src.schemas import (
    BlockLabels,
    BlockTextBundle,
    PaperTextBundle,
    TableMode,
    TableSectionRole,
    TableStructureHint,
)
from src.tables.llm_structure import hint_from_llm_json, sanitize_structure_hint
from src.tables.parse_blocks import parse_table_element
from src.text.llm_rewrite import LLMRewriter, get_rewriter


def test_hint_from_llm_json_valid():
    hint = hint_from_llm_json(
        {
            "mode": "label_spans_col",
            "comparison_cols": [],
            "xyz_groups": [[3, 4, 5], [6, 7, 8]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Won>Lost"},
                {"row": 13, "role": "alias", "label": "(SF-W>AF-W)"},
                {"row": 20, "role": "note", "label": "No activations found"},
            ],
        }
    )
    assert hint is not None
    assert hint.mode == TableMode.LABEL_SPANS_COL
    assert hint.has_comparison_cols is True
    assert hint.comparison_cols == []
    assert [tuple(group) for group in hint.xyz_groups] == [(3, 4, 5), (6, 7, 8)]
    assert hint.section_rows[0].role == TableSectionRole.OUTER
    assert hint.section_rows[1].role == TableSectionRole.ALIAS
    assert all(s.role != TableSectionRole.NOTE for s in hint.section_rows)
    assert hint.source == "llm"


def test_hint_from_llm_json_rejects_empty():
    assert hint_from_llm_json({}) is None
    assert hint_from_llm_json({"mode": "not_a_mode"}) is None


def test_structure_cache_option_a_roundtrip(tmp_path):
    from src.schemas import TableMode, TableSectionRole, TableStructureHint
    from src.tables.llm_structure import (
        hint_from_cache_entry,
        hint_to_cache_entry,
        load_structure_cache,
        save_structure_cache,
        structure_cache_fingerprint,
        structure_cache_key,
    )

    model = "test-model"
    fingerprint = structure_cache_fingerprint(model=model)
    other_fp = structure_cache_fingerprint(model="other-model")
    assert fingerprint != other_fp

    hint = TableStructureHint(
        mode=TableMode.LABEL_SPANS_COL,
        comparison_cols=[],
        has_comparison_cols=True,
        xyz_groups=[(4, 5, 6)],
        section_rows=[],
        source="llm",
    )
    key = structure_cache_key(17389911, "pone-0000320-t003")
    path = tmp_path / "llm_structure_cache.json"
    save_structure_cache(
        path,
        fingerprint=fingerprint,
        model=model,
        tables={key: hint_to_cache_entry(hint)},
    )

    loaded = load_structure_cache(path, fingerprint=fingerprint)
    assert key in loaded.tables
    restored = hint_from_cache_entry(loaded.tables[key])
    assert restored is not None
    assert restored.mode == TableMode.LABEL_SPANS_COL
    assert restored.has_comparison_cols is True
    assert restored.comparison_cols == []
    assert [tuple(group) for group in restored.xyz_groups] == [(4, 5, 6)]
    assert loaded.misses == []

    empty = load_structure_cache(path, fingerprint=other_fp)
    assert empty.tables == {}
    assert empty.misses == []


def test_coerce_to_response_format_soft_fallback():
    from src.ai.base import coerce_to_response_format
    from src.schemas import TextStructured

    valid = coerce_to_response_format(
        {
            "text": "Viewing faces versus shapes.",
            "task": "faces vs shapes",
            "subjects": "adults",
        },
        TextStructured,
    )
    assert valid["task"] == "faces vs shapes"
    assert valid["text"] == "Viewing faces versus shapes."

    partial = coerce_to_response_format(
        {"task": "only one field"},
        TextStructured,
    )
    assert partial["task"] == "only one field"


def test_rate_limit_retry_succeeds_after_transient_429(monkeypatch):
    from src.ai.base import call_with_rate_limit_retry, is_rate_limit_error

    class RateLimitError(Exception):
        status_code = 429

    assert is_rate_limit_error(RateLimitError("rate limit"))
    assert not is_rate_limit_error(ValueError("bad request"))

    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RateLimitError("429 Too Many Requests")
        return "ok"

    monkeypatch.setattr("src.ai.base.time.sleep", sleeps.append)
    assert call_with_rate_limit_retry(flaky, initial_backoff_seconds=1.0) == "ok"
    assert calls["n"] == 3
    assert len(sleeps) == 2


def test_hint_without_comparison_cols_key_does_not_override():
    hint = hint_from_llm_json({"mode": "two_level", "xyz_groups": [[1, 2, 3]]})
    assert hint is not None
    assert hint.has_comparison_cols is False


def test_hint_from_llm_json_parses_comparison_cols_and_labels():
    hint = hint_from_llm_json(
        {
            "mode": "label_spans_row",
            "comparison_cols": [0, 1],
            "xyz_groups": [[4, 5, 6]],
            "comparison_labels": [
                {"row": 0, "label": "1-back Pre > Post"},
                {"row": 3, "label": "Post > Pre"},
            ],
        }
    )
    assert hint is not None
    assert hint.has_comparison_cols is True
    assert hint.comparison_cols == [0, 1]
    assert [(item.row, item.label) for item in hint.comparison_labels] == [
        (0, "1-back Pre > Post"),
        (3, "Post > Pre"),
    ]


class _FakeGemini:
    def generate_json(
        self,
        *,
        system_prompt,
        user_prompt,
        temperature=0.1,
        response_format=None,
    ):
        payload = json.loads(user_prompt)
        if "paper_context" in payload:
            return {
                "blocks": [
                    {
                        "block_id": "faces_shapes",
                        "text": "Participants judged emotional faces versus shapes.",
                    }
                ],
            }
        return {
            "subjects": "healthy adults",
            "experiments": [
                {
                    "name": "main",
                    "task": "Participants judged emotional faces versus shapes.",
                    "stimuli": "faces and shapes",
                }
            ],
        }


def test_llm_rewriter_uses_injected_client():
    rewriter = LLMRewriter(client=_FakeGemini())
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="Emotion localizer",
            methods_excerpt="Participants viewed faces and shapes.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="t1",
                    block_id="faces_shapes",
                    block_labels=BlockLabels(outer="faces > shapes"),
                    caption="Peak activations",
                )
            ],
        )
    )
    structured = by_key["t1::faces_shapes"]
    assert "faces" in structured.task.lower()
    assert "faces" in structured.text.lower()


def test_structure_hint_overrides_heuristic_mode():
    table = etree.fromstring(
        """
        <table>
          <thead><tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr></thead>
          <tbody>
            <tr><td colspan="4">Won&gt;Lost</td></tr>
            <tr><td>insula</td><td>32</td><td>10</td><td>-8</td></tr>
          </tbody>
        </table>
        """
    )
    heuristic = parse_table_element(table, table_id="t1")
    assert heuristic.mode == TableMode.LABEL_SPANS_COL
    hinted = parse_table_element(
        table,
        table_id="t1",
        structure_hint=TableStructureHint(
            mode=TableMode.SINGLE_MAP,
            has_comparison_cols=True,
            comparison_cols=[],
            source="llm",
        ),
    )
    assert hinted.mode == TableMode.SINGLE_MAP
    assert hinted.structure_source == "llm"
    assert hinted.comparison_cols == []
    assert len(hinted.blocks) == 1
    assert hinted.blocks[0].block_id == "default"


_PMC5537409_TABLE3 = """
<table>
  <thead>
    <tr>
      <th>Region</th><th>Hemisphere</th><th>x</th><th>y</th><th>z</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="5">Slow-5 depressed &gt; non-depressed</td></tr>
    <tr><td rowspan="2">SMC</td><td rowspan="2">Right</td><td>9</td><td>-9</td><td>63</td></tr>
    <tr><td>3</td><td>-6</td><td>45</td></tr>
    <tr><td colspan="5">Slow-5 regression PHQ-9</td></tr>
    <tr><td colspan="5">None</td></tr>
    <tr><td colspan="5">Slow-4 depressed &gt; non-depressed</td></tr>
    <tr><td colspan="5">None</td></tr>
    <tr><td colspan="5">Slow-4 regression PHQ-9</td></tr>
    <tr><td>Insula</td><td>Left</td><td>-33</td><td>-15</td><td>6</td></tr>
  </tbody>
</table>
"""


def test_sanitize_drops_none_and_empty_peak_banners():
    table = etree.fromstring(_PMC5537409_TABLE3)
    raw = hint_from_llm_json(
        {
            "mode": "label_spans_col",
            "comparison_cols": [],
            "xyz_groups": [[2, 3, 4]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Slow-5 depressed > non-depressed"},
                {"row": 3, "role": "outer", "label": "Slow-5 regression PHQ-9"},
                {"row": 4, "role": "note", "label": "None"},
                {"row": 5, "role": "outer", "label": "Slow-4 depressed > non-depressed"},
                {"row": 6, "role": "note", "label": "None"},
                {"row": 7, "role": "outer", "label": "Slow-4 regression PHQ-9"},
            ],
        }
    )
    assert raw is not None
    hint = sanitize_structure_hint(raw, table)
    assert hint is not None
    assert hint.mode == TableMode.LABEL_SPANS_COL
    assert hint.comparison_cols == []
    labels = [s.label for s in hint.section_rows]
    assert labels == [
        "Slow-5 depressed > non-depressed",
        "Slow-4 regression PHQ-9",
    ]
    assert all(s.role == TableSectionRole.OUTER for s in hint.section_rows)


def test_sanitize_drops_xyz_groups_outside_the_table():
    table = etree.fromstring(
        """
        <table>
          <thead><tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr></thead>
          <tbody>
            <tr><td colspan="4">patients &gt; controls</td></tr>
            <tr><td>Insula</td><td>-36</td><td>21</td><td>6</td></tr>
          </tbody>
        </table>
        """
    )
    raw = hint_from_llm_json(
        {
            "mode": "label_spans_col",
            "comparison_cols": [],
            "xyz_groups": [[-1, 0, 1], [1, 2, 3], [8, 9, 10]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "patients > controls"},
            ],
        }
    )
    hint = sanitize_structure_hint(raw, table)
    assert hint is not None
    assert [tuple(group) for group in hint.xyz_groups] == [(1, 2, 3)]


def test_sanitize_rejects_two_level_without_inner():
    table = etree.fromstring(
        """
        <table>
          <thead><tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr></thead>
          <tbody>
            <tr><td colspan="4">zfALFF depressed &gt; non-depressed</td></tr>
            <tr><td>DLPFC</td><td>-36</td><td>21</td><td>45</td></tr>
            <tr><td colspan="4">zfALFF regression PHQ-9</td></tr>
            <tr><td>Insula</td><td>-36</td><td>-15</td><td>-6</td></tr>
          </tbody>
        </table>
        """
    )
    raw = hint_from_llm_json(
        {
            "mode": "two_level",
            "comparison_cols": [],
            "xyz_groups": [[1, 2, 3]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "zfALFF depressed > non-depressed"},
                {"row": 2, "role": "outer", "label": "zfALFF regression PHQ-9"},
            ],
        }
    )
    assert sanitize_structure_hint(raw, table) is None


def test_sanitize_rejects_region_as_comparison_cols():
    table = etree.fromstring(_PMC5537409_TABLE3)
    raw = hint_from_llm_json(
        {
            "mode": "label_spans_row",
            "comparison_cols": [0],
            "xyz_groups": [[2, 3, 4]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Slow-5 depressed > non-depressed"},
            ],
        }
    )
    assert sanitize_structure_hint(raw, table) is None


def test_get_json_client_rejects_unknown_provider():
    from src.ai import get_json_client

    try:
        get_json_client("foo")
    except ValueError as exc:
        assert "gemini" in str(exc) or "locally" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_get_rewriter_maps_openai_to_llm():
    assert isinstance(get_rewriter("locally"), LLMRewriter)
    # openai is the OpenAI-compatible / LM Studio alias for locally
    assert isinstance(get_rewriter("openai"), LLMRewriter)


def test_sanitize_rejects_inner_only_two_level_after_dropping_chrome():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Anatomical region</th><th>L/R</th><th>x</th><th>y</th><th>z</th>
              <th>MNI (x,y,z)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td colspan="6">(A) ANTERIOR DEFAULT MODE NETWORK (aDMN)</td></tr>
            <tr><td colspan="6">SR &lt; HC</td></tr>
            <tr><td>ACC</td><td>R</td><td></td><td></td><td></td><td>9, 42, -3</td></tr>
            <tr><td colspan="6">(B) SALIENCE NETWORK (SN)</td></tr>
            <tr><td colspan="6">SR &lt; HC</td></tr>
            <tr><td>Insula</td><td>R</td><td></td><td></td><td></td><td>36, 18, 0</td></tr>
          </tbody>
        </table>
        """
    )
    raw = hint_from_llm_json(
        {
            "mode": "two_level",
            "comparison_cols": [],
            "xyz_groups": [[5, 5, 5]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "(A) ANTERIOR DEFAULT MODE NETWORK (aDMN)"},
                {"row": 1, "role": "inner", "label": "SR < HC"},
                {"row": 3, "role": "outer", "label": "(B) SALIENCE NETWORK (SN)"},
                {"row": 4, "role": "inner", "label": "SR < HC"},
            ],
        }
    )
    assert sanitize_structure_hint(raw, table) is None


def test_sanitize_keeps_valid_two_level():
    table = etree.fromstring(
        """
        <table>
          <thead><tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr></thead>
          <tbody>
            <tr><td colspan="4">Controls &gt; ASD</td></tr>
            <tr><td colspan="4">Dev &gt; Sta</td></tr>
            <tr><td>insula</td><td>32</td><td>10</td><td>-8</td></tr>
            <tr><td colspan="4">Sta &gt; Dev</td></tr>
            <tr><td>ACC</td><td>4</td><td>20</td><td>30</td></tr>
          </tbody>
        </table>
        """
    )
    raw = hint_from_llm_json(
        {
            "mode": "two_level",
            "comparison_cols": [],
            "xyz_groups": [[1, 2, 3]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Controls > ASD"},
                {"row": 1, "role": "inner", "label": "Dev > Sta"},
                {"row": 3, "role": "inner", "label": "Sta > Dev"},
            ],
        }
    )
    hint = sanitize_structure_hint(raw, table)
    assert hint is not None
    assert hint.mode == TableMode.TWO_LEVEL
    assert [s.role for s in hint.section_rows] == [
        TableSectionRole.OUTER,
        TableSectionRole.INNER,
        TableSectionRole.INNER,
    ]


def test_sanitize_clears_section_rows_for_headers_label():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Area</th><th>Brain region</th>
              <th>22q11DS X</th><th>22q11DS Y</th><th>22q11DS Z</th>
              <th>Control X</th><th>Control Y</th><th>Control Z</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Frontal</td><td>DLPFC</td>
              <td>10</td><td>20</td><td>30</td>
              <td>11</td><td>21</td><td>31</td>
            </tr>
          </tbody>
        </table>
        """
    )
    raw = hint_from_llm_json(
        {
            "mode": "headers_label",
            "comparison_cols": [],
            "xyz_groups": [[2, 3, 4], [5, 6, 7]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Frontal"},
            ],
        }
    )
    hint = sanitize_structure_hint(raw, table)
    assert hint is not None
    assert hint.mode == TableMode.HEADERS_LABEL
    assert hint.section_rows == []
    assert hint.comparison_cols == []


def test_sanitize_rejects_laterality_as_comparison_cols():
    table = etree.fromstring(
        """
        <table>
          <thead>
            <tr>
              <th>Brain regions</th><th>L/R</th><th>x</th><th>y</th><th>z</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>insula</td><td>R</td><td>32</td><td>10</td><td>-8</td></tr>
          </tbody>
        </table>
        """
    )
    raw = hint_from_llm_json(
        {
            "mode": "label_spans_row",
            "comparison_cols": [1],
            "xyz_groups": [[2, 3, 4]],
            "section_rows": [],
        }
    )
    assert sanitize_structure_hint(raw, table) is None


def test_structure_cache_roundtrip_includes_misses(tmp_path):
    from src.tables.llm_structure import (
        load_structure_cache,
        save_structure_cache,
        structure_cache_fingerprint,
        structure_cache_key,
    )

    model = "test-model"
    fingerprint = structure_cache_fingerprint(model=model)
    miss_key = structure_cache_key(23730284, "T4")
    path = tmp_path / "llm_structure_cache.json"
    save_structure_cache(
        path,
        fingerprint=fingerprint,
        model=model,
        tables={},
        misses=[miss_key],
    )
    loaded = load_structure_cache(path, fingerprint=fingerprint)
    assert loaded.tables == {}
    assert loaded.misses == [miss_key]
    assert miss_key not in load_structure_cache(
        path, fingerprint=structure_cache_fingerprint(model="other")
    ).misses


def test_should_ask_structure_llm_gates():
    from src.tables.llm_structure import should_ask_structure_llm

    assert should_ask_structure_llm(
        status="mismatch",
        xyz_groups=[(5, 5, 5)],
        cache_key="1:T1",
        misses=[],
    )
    assert not should_ask_structure_llm(
        status="exact_match",
        xyz_groups=[(5, 5, 5)],
        cache_key="1:T1",
        misses=[],
    )
    assert not should_ask_structure_llm(
        status="no_coords_parsed",
        xyz_groups=[],
        cache_key="1:T1",
        misses=[],
    )
    assert not should_ask_structure_llm(
        status="mismatch",
        xyz_groups=[(5, 5, 5)],
        cache_key="1:T1",
        misses=["1:T1"],
    )


def test_write_quarantine_includes_structure_hint(tmp_path):
    import json

    from src.tables.llm_structure import hint_from_llm_json, hint_to_cache_entry
    from src.tables.validate import write_quarantine

    hint = hint_from_llm_json(
        {
            "mode": "label_spans_col",
            "comparison_cols": [],
            "xyz_groups": [[4, 5, 6]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "A > B"},
            ],
            "comparison_labels": [
                {"row": 2, "label": "Pre > Post"},
            ],
        }
    )
    out = write_quarantine(
        tmp_path,
        pmid=17389911,
        table_id="pone-0000320-t003",
        tables_xml=None,
        parsed=None,
        result={
            "status": "mismatch",
            "missing": [],
            "extra": [],
            "expected": set(),
            "parsed": set(),
            "mode": "single_map",
            "xyz_groups": [[4, 5, 6]],
            "comparison_cols": [],
            "n_blocks": 1,
        },
        cache_key="17389911:pone-0000320-t003",
        structure_source="llm",
        structure_hint=hint_to_cache_entry(hint) if hint is not None else None,
    )
    debug = json.loads((out / "parse_debug.json").read_text(encoding="utf-8"))
    assert debug["cache_key"] == "17389911:pone-0000320-t003"
    assert debug["structure_source"] == "llm"
    assert debug["structure_hint"]["mode"] == "label_spans_col"
    assert debug["structure_hint"]["xyz_groups"] == [[4, 5, 6]]
    assert debug["structure_hint"]["section_rows"][0]["label"] == "A > B"
    assert debug["structure_hint"]["comparison_labels"][0]["label"] == "Pre > Post"


def test_write_quarantine_records_missing_structure_hint(tmp_path):
    import json

    from src.tables.validate import write_quarantine

    out = write_quarantine(
        tmp_path,
        pmid=1,
        table_id="T1",
        tables_xml=None,
        parsed=None,
        result={
            "status": "mismatch",
            "missing": [],
            "extra": [],
            "expected": set(),
            "parsed": set(),
            "mode": "single_map",
            "xyz_groups": [[1, 2, 3]],
            "comparison_cols": [],
            "n_blocks": 0,
        },
        cache_key="1:T1",
        structure_source="llm_none",
        structure_hint=None,
    )
    debug = json.loads((out / "parse_debug.json").read_text(encoding="utf-8"))
    assert debug["cache_key"] == "1:T1"
    assert debug["structure_source"] == "llm_none"
    assert debug["structure_hint"] is None
