"""Tests for LLM table-structure JSON → parse hint and Gemini rewriter."""

from lxml import etree

from src.schemas import (
    BlockLabels,
    BlockTextBundle,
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
            "mode": "contrast_spans_col",
            "comparison_col": None,
            "xyz_groups": [[3, 4, 5], [6, 7, 8]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Won>Lost"},
                {"row": 13, "role": "alias", "label": "(SF-W>AF-W)"},
                {"row": 20, "role": "note", "label": "No activations found"},
            ],
        }
    )
    assert hint is not None
    assert hint.mode == TableMode.CONTRAST_SPANS_COL
    assert hint.has_comparison_col is True
    assert hint.comparison_col is None
    assert hint.xyz_groups == [(3, 4, 5), (6, 7, 8)]
    assert hint.section_rows[0].role == TableSectionRole.OUTER
    assert hint.section_rows[1].role == TableSectionRole.ALIAS
    assert all(s.role != TableSectionRole.NOTE for s in hint.section_rows)
    assert hint.source == "llm"


def test_hint_from_llm_json_rejects_empty():
    assert hint_from_llm_json({}) is None
    assert hint_from_llm_json({"mode": "not_a_mode"}) is None


def test_coerce_to_response_format_soft_fallback():
    from src.ai.base import coerce_to_response_format
    from src.schemas import TextStructured

    valid = coerce_to_response_format(
        {
            "task_description": "faces vs shapes",
            "contrast_description": "faces > shapes",
            "modalities": ["fMRI"],
            "population": "adults",
        },
        TextStructured,
    )
    assert valid["task_description"] == "faces vs shapes"

    partial = coerce_to_response_format(
        {"task_description": "only one field"},
        TextStructured,
    )
    # Soft fallback: keep raw dict when validation fails
    assert partial == {"task_description": "only one field"}


def test_hint_without_comparison_col_key_does_not_override():
    hint = hint_from_llm_json({"mode": "two_level", "xyz_groups": [[1, 2, 3]]})
    assert hint is not None
    assert hint.has_comparison_col is False


class _FakeGemini:
    def generate_json(
        self,
        *,
        system_prompt,
        user_prompt,
        temperature=0.1,
        response_format=None,
    ):
        return {
            "task_description": "Participants judged emotional faces versus shapes.",
            "contrast_description": "faces > shapes",
            "modalities": ["fMRI"],
            "population": "healthy adults",
        }


def test_llm_rewriter_uses_injected_client():
    rewriter = LLMRewriter(client=_FakeGemini())
    structured = rewriter.rewrite(
        BlockTextBundle(
            pmid=1,
            pmcid=1,
            table_id="t1",
            block_id="faces_shapes",
            block_labels=BlockLabels(outer="faces > shapes"),
            caption="Peak activations",
            methods_excerpt="Participants viewed faces and shapes.",
            title="Emotion localizer",
        )
    )
    assert "faces" in structured.task_description.lower()
    assert structured.contrast_description == "faces > shapes"
    assert structured.population == "healthy adults"


def test_get_rewriter_heuristic_default():
    from src.text.llm_rewrite import HeuristicRewriter

    assert isinstance(get_rewriter("heuristic"), HeuristicRewriter)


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
    assert heuristic.mode == TableMode.CONTRAST_SPANS_COL
    hinted = parse_table_element(
        table,
        table_id="t1",
        structure_hint=TableStructureHint(
            mode=TableMode.SINGLE_CONTRAST,
            has_comparison_col=True,
            comparison_col=None,
            source="llm",
        ),
    )
    assert hinted.mode == TableMode.SINGLE_CONTRAST
    assert hinted.structure_source == "llm"
    assert hinted.comparison_col is None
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
            "mode": "contrast_spans_row",
            "comparison_col": None,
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
    assert hint.mode == TableMode.CONTRAST_SPANS_COL
    assert hint.comparison_col is None
    labels = [s.label for s in hint.section_rows]
    assert labels == [
        "Slow-5 depressed > non-depressed",
        "Slow-4 regression PHQ-9",
    ]
    assert all(s.role == TableSectionRole.OUTER for s in hint.section_rows)


def test_sanitize_coerces_peer_banners_out_of_two_level():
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
            "comparison_col": None,
            "xyz_groups": [[1, 2, 3]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "zfALFF depressed > non-depressed"},
                {"row": 2, "role": "outer", "label": "zfALFF regression PHQ-9"},
            ],
        }
    )
    hint = sanitize_structure_hint(raw, table)
    assert hint is not None
    assert hint.mode == TableMode.CONTRAST_SPANS_COL
    assert len(hint.section_rows) == 2


def test_sanitize_rejects_region_as_comparison_col():
    table = etree.fromstring(_PMC5537409_TABLE3)
    raw = hint_from_llm_json(
        {
            "mode": "contrast_spans_row",
            "comparison_col": 0,
            "xyz_groups": [[2, 3, 4]],
            "section_rows": [
                {"row": 0, "role": "outer", "label": "Slow-5 depressed > non-depressed"},
            ],
        }
    )
    hint = sanitize_structure_hint(raw, table)
    assert hint is not None
    assert hint.comparison_col is None
    assert hint.has_comparison_col is True
    assert hint.mode == TableMode.CONTRAST_SPANS_COL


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
