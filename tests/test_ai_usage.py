"""Token usage helpers for structure and rewrite LLM calls."""

from types import SimpleNamespace

from lxml import etree

from src.ai.base import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    TokenUsage,
    UsageMeter,
    token_usage_from_gemini_response,
    token_usage_from_openai_response,
)
from src.ai.local import LocalJSONClient
from src.schemas import TableStructureLLMResponse
from src.tables.llm_structure import extract_table_structure


def test_openai_and_gemini_usage_extractors():
    openai_response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14)
    )
    openai_usage = token_usage_from_openai_response(
        openai_response, model="google/gemma-3-4b"
    )
    assert openai_usage.model_dump() == {
        "n_calls": 1,
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
        "model": "google/gemma-3-4b",
    }

    gemini_response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=8,
            candidates_token_count=3,
            total_token_count=11,
        )
    )
    gemini_usage = token_usage_from_gemini_response(
        gemini_response, model="gemini-3.1-flash-lite"
    )
    assert gemini_usage.prompt_tokens == 8
    assert gemini_usage.completion_tokens == 3
    assert gemini_usage.total_tokens == 11


def test_default_max_output_tokens_is_2048():
    assert DEFAULT_MAX_OUTPUT_TOKENS == 2048


def test_local_generate_json_sends_max_tokens(monkeypatch):
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"ok": true}')
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=1, completion_tokens=1, total_tokens=2
                ),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    client = LocalJSONClient(api_key="x", base_url="http://localhost:1234/v1")
    client.generate_json(system_prompt="s", user_prompt='{"q": 1}')
    assert captured["max_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS


def test_usage_meter_accumulates_jobs():
    meter = UsageMeter()
    meter.add(
        TokenUsage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            n_calls=1,
            model="m",
        ),
        job="structure",
    )
    meter.add(
        TokenUsage(
            prompt_tokens=5,
            completion_tokens=1,
            total_tokens=6,
            n_calls=1,
            model="m",
        ),
        job="structure",
    )
    meter.add(None, job="rewrite")
    assert meter.job("structure")["n_calls"] == 2
    assert meter.job("structure")["prompt_tokens"] == 15
    assert meter.job("rewrite")["n_calls"] == 0


class _StructureClient:
    model = "test-model"
    last_usage = TokenUsage(
        prompt_tokens=3, completion_tokens=1, total_tokens=4, n_calls=1, model="test-model"
    )

    def generate_json(self, **kwargs):
        return TableStructureLLMResponse(
            mode="single_map",
            comparison_cols=[],
            xyz_groups=[[1, 2, 3]],
            section_rows=[],
            comparison_labels=[],
        ).model_dump(mode="json")


def test_extract_table_structure_meters_real_calls_only():
    table = etree.fromstring(
        """
        <table>
          <thead><tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr></thead>
          <tbody><tr><td>insula</td><td>1</td><td>2</td><td>3</td></tr></tbody>
        </table>
        """
    )
    meter = UsageMeter()
    hint = extract_table_structure(
        table, caption="t", client=_StructureClient(), usage_meter=meter
    )
    assert hint is not None
    assert meter.job("structure")["n_calls"] == 1
    assert meter.job("structure")["prompt_tokens"] == 3


def test_step_export_merges_parse_and_text_metrics(tmp_path, monkeypatch):
    import argparse
    import json

    from src.inventory import write_jsonl
    from src.pipeline import step_export

    monkeypatch.setattr(
        "src.pipeline.random.Random.shuffle", lambda self, sequence: None
    )
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    write_jsonl(
        [
            {
                "pmid": 1,
                "pmcid": 1,
                "table_id": "T1",
                "block_id": "a",
                "table_mode": "single_map",
                "block_labels": {},
                "coordinates": [[0.0, 0.0, 0.0]],
                "n_coordinates": 1,
                "text": "Experimental contrast: a > b",
                "text_structured": {},
                "text_sources": {},
            },
            {
                "pmid": 2,
                "pmcid": 2,
                "table_id": "T1",
                "block_id": "b",
                "table_mode": "single_map",
                "block_labels": {},
                "coordinates": [[1.0, 1.0, 1.0]],
                "n_coordinates": 1,
                "text": "Experimental contrast: c > d",
                "text_structured": {},
                "text_sources": {},
            },
            {
                "pmid": 3,
                "pmcid": 3,
                "table_id": "T1",
                "block_id": "c",
                "table_mode": "single_map",
                "block_labels": {},
                "coordinates": [[2.0, 2.0, 2.0]],
                "n_coordinates": 1,
                "text": "Experimental contrast: e > f",
                "text_structured": {},
                "text_sources": {},
            },
        ],
        processed / "blocks_with_text.jsonl",
    )
    write_jsonl(
        [
            {
                "pmid": 1,
                "pmcid": 1,
                "keywords": ["looming", "fmri"],
                "kept_keywords": ["looming"],
            },
            {
                "pmid": 2,
                "pmcid": 2,
                "keywords": ["n-back"],
                "kept_keywords": ["n-back"],
            },
            {
                "pmid": 3,
                "pmcid": 3,
                "keywords": ["stroop"],
                "kept_keywords": ["stroop"],
            },
        ],
        processed / "paper_keywords.jsonl",
    )
    parse_metrics = {
        "n_tables": 3,
        "n_llm_structure_cache_hits": 1,
        "llm_structure": {
            "n_calls": 2,
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "model": "google/gemma-3-4b",
        },
    }
    text_metrics = {
        "n_papers": 3,
        "n_task_title_rejected": 0,
        "llm_rewrite": {
            "n_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "model": "",
        },
    }
    (processed / "parse_metrics.json").write_text(
        json.dumps(parse_metrics), encoding="utf-8"
    )
    (processed / "text_metrics.json").write_text(
        json.dumps(text_metrics), encoding="utf-8"
    )
    step_export(
        argparse.Namespace(
            repo_root=tmp_path,
            seed=0,
            test_ratio=0.10,
            val_ratio=0.15,
            keyword_split=False,
        )
    )
    summary = json.loads(
        (processed / "dataset_summary.json").read_text(encoding="utf-8")
    )
    assert summary["n_blocks"] == 3
    assert summary["n_pmids"] == 3
    assert summary["parse_metrics"]["llm_structure"]["n_calls"] == 2
    assert summary["text_metrics"]["llm_rewrite"]["n_calls"] == 0
    assert summary["splits"]["test"] == 1
    assert summary["splits"]["val"] == 1
    assert summary["splits"]["train"] == 1
    assert summary["keyword_split"] is False
    exported = json.loads(
        (processed / "experiment_blocks.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert exported["keywords"] == ["looming", "fmri"]
