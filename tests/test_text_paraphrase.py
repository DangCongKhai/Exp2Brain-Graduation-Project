"""Paraphrase filtering, cache reuse, and export of text variants."""

import json
from pathlib import Path

import pandas as pd

from src.ai.base import TokenUsage
from src.inventory import write_jsonl
from src.pipeline import build_parser, step_export, step_paraphrase
from src.schemas import BlockLabels
from src.text.paraphrase import (
    filter_paraphrase_variants,
    paraphrase_blocks_cached,
    paraphrase_cache_fingerprint,
)
from src.text.relation import build_block_relation


class FakeParaphraseClient:
    def __init__(self, variants: list[str], *, fail_once: bool = False) -> None:
        self.model = "fake-model"
        self.variants = variants
        self.fail_once = fail_once
        self.calls = 0
        self.last_usage = TokenUsage(
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            n_calls=1,
            model="fake-model",
        )
        self.last_parse_ok = True
        self.last_schema_ok = True

    def generate_json(self, **_kwargs) -> dict:
        self.calls += 1
        if self.fail_once and self.calls == 1:
            self.last_parse_ok = False
            self.last_schema_ok = False
            return {"variants": []}
        self.last_parse_ok = True
        self.last_schema_ok = True
        return {"variants": list(self.variants)}


def test_filter_paraphrase_variants_drops_duplicates_and_outliers():
    original = "alpha beta gamma delta epsilon zeta"
    near_duplicate = "alpha beta gamma delta epsilon zeta theta"
    kept, _counts = filter_paraphrase_variants(
        original,
        [
            "",
            original.upper(),
            near_duplicate,
            "short",
            " ".join(["word"] * 51),
            "the contrast compares condition one against condition two",
        ],
    )
    assert kept[0] == original
    assert kept[1:] == [
        "the contrast compares condition one against condition two"
    ]


def test_filter_paraphrase_variants_allows_fewer_than_five():
    original = "faces were greater than houses during the task"
    kept, _counts = filter_paraphrase_variants(
        original,
        ["objects were greater than scenes during the matching task"],
    )
    assert len(kept) == 2


def test_paraphrase_cache_hits_and_invalidates(tmp_path):
    original = "faces were greater than houses during the one back task"
    variants = [
        "during the one back task faces produced greater activation than houses",
        "the one back task compared faces against houses with faces greater",
        "query faces greater than houses one back task contrast",
        "activation for faces was greater than houses in the one back task",
    ]
    client = FakeParaphraseClient(variants)
    rows = [
        {
            "pmid": 7,
            "table_id": "t1",
            "block_id": "contrast",
            "text": original,
            "block_labels": {"outer": "faces > houses"},
        }
    ]
    fingerprint = paraphrase_cache_fingerprint(provider="locally", model="fake-model")
    first_rows, first_stats = paraphrase_blocks_cached(
        rows,
        cache_dir=tmp_path,
        provider="locally",
        fingerprint=fingerprint,
        client_factory=lambda: client,
    )
    assert first_stats.n_generated == 1
    assert first_stats.n_cache_hits == 0
    assert first_rows[0]["text_variants"][0] == original
    assert len(first_rows[0]["text_variants"]) == 5

    second_rows, second_stats = paraphrase_blocks_cached(
        rows,
        cache_dir=tmp_path,
        provider="locally",
        fingerprint=fingerprint,
        client_factory=lambda: client,
    )
    assert second_stats.n_cache_hits == 1
    assert second_stats.n_generated == 0
    assert second_rows[0]["text_variants"] == first_rows[0]["text_variants"]
    assert client.calls == 1

    changed = [dict(rows[0]), {"pmid": 7, "table_id": "t1", "block_id": "other", "text": original}]
    changed[0]["text"] = original + " and extra condition"
    _changed_rows, changed_stats = paraphrase_blocks_cached(
        changed,
        cache_dir=tmp_path,
        provider="locally",
        fingerprint=fingerprint,
        client_factory=lambda: client,
    )
    assert changed_stats.n_generated == 2
    assert changed_stats.n_cache_hits == 0

    _fresh_rows, fresh_stats = paraphrase_blocks_cached(
        rows,
        cache_dir=tmp_path,
        provider="locally",
        fingerprint=fingerprint + "-new",
        client_factory=lambda: client,
    )
    assert fresh_stats.n_generated == 1
    assert fresh_stats.n_cache_hits == 0


def test_request_retries_once_after_a_schema_failure(tmp_path):
    original = "faces were greater than houses during the one back task"
    variants = [
        "during the one back task faces produced greater activation than houses",
        "the one back task compared faces against houses with faces greater",
        "query faces greater than houses one back task contrast",
        "activation for faces was greater than houses in the one back task",
    ]
    client = FakeParaphraseClient(variants, fail_once=True)
    _rows, stats = paraphrase_blocks_cached(
        [{"pmid": 3, "table_id": "t", "block_id": "b", "text": original}],
        cache_dir=tmp_path,
        provider="locally",
        fingerprint="fp",
        client_factory=lambda: client,
    )
    assert client.calls == 2
    assert stats.n_generated == 1


def test_step_paraphrase_limit_preserves_untouched_rows(tmp_path, monkeypatch):
    original = "faces were greater than houses during the one back task"
    variants = [
        "during the one back task faces produced greater activation than houses",
        "the one back task compared faces against houses with faces greater",
        "query faces greater than houses one back task contrast",
        "activation for faces was greater than houses in the one back task",
    ]
    client = FakeParaphraseClient(variants)
    monkeypatch.setattr("src.pipeline.get_json_client", lambda _provider: client)
    monkeypatch.setattr("src.text.paraphrase.get_json_client", lambda _provider: client)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    first = {
        "pmid": 1,
        "pmcid": 1,
        "table_id": "t1",
        "block_id": "a",
        "text": original,
    }
    second = {
        "pmid": 2,
        "pmcid": 2,
        "table_id": "t2",
        "block_id": "b",
        "text": "houses were greater than faces during the one back task",
    }
    write_jsonl([first, second], processed / "blocks_with_text.jsonl")
    args = build_parser().parse_args(
        ["--step", "paraphrase", "--repo-root", str(tmp_path), "--limit", "1"]
    )
    step_paraphrase(args)
    saved = [
        json.loads(line)
        for line in (processed / "blocks_with_text.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(saved) == 2
    assert saved[0]["text_variants"][0] == original
    assert "text_variants" not in saved[1]
    assert not (processed / "blocks_with_text.jsonl.tmp").exists()
    metrics = json.loads(
        (processed / "paraphrase_metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["n_blocks"] == 1
    assert metrics["n_generated"] == 1


def test_step_export_keeps_text_variants(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.pipeline.random.Random.shuffle", lambda self, sequence: None
    )
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    original = "faces were greater than houses during the one back task"
    variants = [
        original,
        "during the one back task faces produced greater activation than houses",
    ]
    write_jsonl(
        [
            {
                "pmid": 26790868,
                "pmcid": 1,
                "table_id": "t2",
                "block_id": "faces",
                "table_mode": "single_map",
                "block_labels": {"outer": "Faces > Houses"},
                "coordinates": [[1, 2, 3]],
                "n_coordinates": 1,
                "coordinate_space": "MNI",
                "caption": "MNI coordinates refer to the peak activated voxels.",
                "table_notes": "",
                "validation_status": "exact_match",
                "text": original,
                "text_variants": variants,
                "text_structured": {"text": original},
                "text_sources": {},
            }
        ],
        processed / "blocks_with_text.jsonl",
    )
    args = build_parser().parse_args(
        ["--step", "export", "--repo-root", str(tmp_path)]
    )
    step_export(args)
    exported = json.loads(
        (processed / "experiment_blocks.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert exported["text_variants"] == variants
    frame = pd.read_parquet(processed / "experiment_blocks.parquet")
    assert json.loads(frame.loc[0, "text_variants"]) == variants


def _choice_relation():
    return build_block_relation(
        BlockLabels(outer="active choice > passive choice"), ""
    )


def _variant(text: str, left: str, right: str, task: str = "balloon analog risk task") -> dict:
    return {
        "text": text,
        "left_phrase": left,
        "right_phrase": right,
        "task_phrase": task,
    }


def test_filter_keeps_up_to_ten_relation_safe_variants():
    original = "Active choice greater than passive choice in the balloon analog risk task."
    raw = [
        _variant(
            "Active choice greater than passive choice in the balloon analog risk "
            f"task marker{index}a marker{index}b marker{index}c.",
            "active choice",
            "passive choice",
        )
        for index in range(12)
    ]
    kept, counts = filter_paraphrase_variants(
        original,
        raw,
        relation=_choice_relation(),
        task_name="balloon analog risk task",
    )
    assert len(kept) == 11
    assert counts.n_dropped_relation == 0


def test_filter_drops_flipped_direction_and_length_outliers():
    original = "Active choice greater than passive choice in the balloon analog risk task."
    flipped = _variant(
        "During scanning today passive choice was greater than active choice overall.",
        "active choice",
        "passive choice",
        "scanning",
    )
    short = _variant("Active.", "", "", "")
    long_text = " ".join(
        ["Active", "choice", "greater", "than", "passive", "choice"] + ["pad"] * 45
    )
    long = _variant(long_text, "active choice", "passive choice")
    kept, counts = filter_paraphrase_variants(
        original,
        [flipped, short, long],
        relation=_choice_relation(),
        task_name="balloon analog risk task",
    )
    assert kept == [original]
    assert counts.n_dropped_relation == 1


def test_filter_keeps_six_survivors_and_two_task_free_variants():
    original = "Active choice greater than passive choice in the balloon analog risk task."
    task_named = [
        _variant(
            "Passive choice lower than active choice in the balloon analog risk task "
            f"wording{index}.",
            "active choice",
            "passive choice",
        )
        for index in range(4)
    ]
    task_free = [
        _variant(
            f"Active choice minus passive choice sample{index}a sample{index}b.",
            "active choice",
            "passive choice",
            "",
        )
        for index in range(3)
    ]
    kept, _counts = filter_paraphrase_variants(
        original,
        task_named + task_free,
        relation=_choice_relation(),
        task_name="balloon analog risk task",
    )
    assert len(kept) == 7
    assert sum(1 for item in kept if "balloon" not in item.lower()) == 2


def test_filter_accepts_a_synonym_that_keeps_the_operator():
    original = "Congruent versus incongruent trials in the flanker task."
    relation = build_block_relation(
        BlockLabels(outer="congruent versus incongruent"), ""
    )
    kept, counts = filter_paraphrase_variants(
        original,
        [
            _variant(
                "Compatible versus incompatible trials in the flanker task.",
                "compatible",
                "incompatible",
                "flanker task",
            )
        ],
        relation=relation,
        task_name="flanker task",
    )
    assert len(kept) == 2
    assert counts.n_synonym_variants == 1


def test_filter_drops_a_missing_phrase_and_a_hidden_swap():
    original = "Active choice greater than passive choice in the balloon analog risk task."
    missing = _variant(
        "Active choice greater than passive choice while people played the balloon analog risk task today.",
        "voluntary choice",
        "passive choice",
    )
    swapped = _variant(
        "Overall the passive choice was greater than the active choice during the balloon analog risk task.",
        "passive choice",
        "active choice",
    )
    kept, counts = filter_paraphrase_variants(
        original,
        [missing, swapped],
        relation=_choice_relation(),
        task_name="balloon analog risk task",
    )
    assert kept == [original]
    assert counts.n_dropped_phrase == 2


def test_filter_keeps_only_four_synonym_variants():
    original = "Active choice greater than passive choice in the balloon analog risk task."
    left_phrases = [
        "voluntary selection",
        "self directed pick",
        "chosen response",
        "deliberate option",
        "intended action",
    ]
    raw = [
        _variant(
            f"{phrase} greater than passive choice in the balloon analog risk task.",
            phrase,
            "passive choice",
        )
        for phrase in left_phrases
    ]
    kept, counts = filter_paraphrase_variants(
        original,
        raw,
        relation=_choice_relation(),
        task_name="balloon analog risk task",
    )
    assert len(kept) == 5
    assert counts.n_synonym_variants == 4


def test_filter_drops_task_free_variants_for_generic_and_main_effect_blocks():
    generic = build_block_relation(BlockLabels(outer="task > rest"), "")
    generic_kept, generic_counts = filter_paraphrase_variants(
        "Task greater than rest in the n-back task.",
        [
            _variant(
                "Task greater than rest during scanning.",
                "task",
                "rest",
                "",
            )
        ],
        relation=generic,
        task_name="n-back",
    )
    assert generic_kept == ["Task greater than rest in the n-back task."]
    assert generic_counts.n_dropped_phrase == 1
    main_effect = build_block_relation(
        BlockLabels(outer="Main effect of group"), ""
    )
    main_kept, main_counts = filter_paraphrase_variants(
        "Main effect of group in the stop signal task.",
        [
            {
                "text": "Main effect of group during inhibition.",
                "left_phrase": "group",
                "right_phrase": "",
                "task_phrase": "",
            }
        ],
        relation=main_effect,
        task_name="stop signal task",
    )
    assert main_kept == ["Main effect of group in the stop signal task."]
    assert main_counts.n_dropped_phrase == 1


def test_filter_keeps_two_word_and_long_variants():
    unspecified = build_block_relation(
        BlockLabels(outer="Self-generated thought"), ""
    )
    original = "Self-generated thought in the ALE meta-analysis."
    kept, _counts = filter_paraphrase_variants(
        original,
        [
            {
                "text": "Self-generated thought.",
                "left_phrase": "",
                "right_phrase": "",
                "task_phrase": "",
            },
            {
                "text": "Face image",
                "left_phrase": "",
                "right_phrase": "",
                "task_phrase": "",
            },
            {
                "text": "Meta-analysis results",
                "left_phrase": "",
                "right_phrase": "",
                "task_phrase": "meta-analysis",
            },
        ],
        relation=unspecified,
        task_name="ALE meta-analysis",
    )
    assert kept == [original, "Meta-analysis results"]

    directional_original = (
        "Active choice greater than passive choice in the balloon analog risk task."
    )
    long_text = (
        "Active choice greater than passive choice in the balloon analog risk task "
        + " ".join(f"detail{index}" for index in range(18))
    )
    long_kept, _long_counts = filter_paraphrase_variants(
        directional_original,
        [_variant(long_text, "active choice", "passive choice")],
        relation=_choice_relation(),
        task_name="balloon analog risk task",
    )
    assert long_kept[1] == " ".join(long_text.split())
