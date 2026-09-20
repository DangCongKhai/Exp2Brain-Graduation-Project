"""Structured experiment-text rewrite and flattening."""

import json

from src.ai.base import TokenUsage, UsageMeter
from src.schemas import (
    BlockLabels,
    BlockTextBundle,
    PaperContextLLMResponse,
    PaperTextBundle,
    TableRewriteLLMResponse,
    TextStructured,
    join_rewrite_text,
)
from src.pipeline import _salvage_region_leakage, build_parser
from src.text.llm_rewrite import (
    HeuristicRewriter,
    LLMRewriter,
    _PAPER_INSTRUCTIONS,
    _TABLE_INSTRUCTIONS,
    cached_rewrite_paper,
    clean_contrast_caption,
    flatten_text,
    get_rewriter,
    has_caption_chrome,
    quality_ok,
    reject_title_as_task,
    rewrite_cache_fingerprint,
    rewrite_cached_papers,
    task_copies_title,
)

_TN_TITLE = (
    "Looming sounds as warning signals: the survival advantage of "
    "evolutionarily ancient neural pathways"
)


def test_paper_and_text_schemas_omit_subjects():
    assert "subjects" not in PaperContextLLMResponse.model_fields
    assert "subjects" not in TextStructured.model_fields
    assert '"subjects"' not in _PAPER_INSTRUCTIONS.lower()
    lowered = _PAPER_INSTRUCTIONS.lower()
    assert "experiments" in lowered
    assert "abbreviations" in lowered
    assert "who was scanned" not in lowered


def test_paper_context_parses_abbreviations_and_ignores_subjects():
    parsed = PaperContextLLMResponse.model_validate(
        {
            "subjects": "healthy adults",
            "experiments": [
                {"task": "n-back", "stimuli": "letters"},
            ],
            "abbreviations": {
                "AD": "Alzheimer's disease",
                "CN": "cognitively normal",
            },
        }
    )
    assert parsed.abbreviations == {
        "AD": "Alzheimer's disease",
        "CN": "cognitively normal",
    }
    assert "subjects" not in parsed.model_dump()
    empty = PaperContextLLMResponse.model_validate({"experiments": []})
    assert empty.abbreviations == {}


def test_table_rewrite_schema_accepts_block_text():
    parsed = TableRewriteLLMResponse.model_validate(
        {
            "experiment_id": "should-be-ignored",
            "blocks": [
                {
                    "block_id": "a",
                    "text": (
                        "Listening to music with the contrast between "
                        "normal and abnormal sound."
                    ),
                    "experimental_effect": "ignored",
                }
            ],
        }
    )
    assert "experiment_id" not in TableRewriteLLMResponse.model_fields
    assert parsed.blocks[0].block_id == "a"
    assert "Listening to music" in parsed.blocks[0].text
    assert parsed.blocks[0].model_dump() == {
        "block_id": "a",
        "text": (
            "Listening to music with the contrast between "
            "normal and abnormal sound."
        ),
    }


def test_flatten_text_is_raw_sentence():
    text = flatten_text(
        TextStructured(
            text=(
                "Listening to music with the contrast between "
                "normal sound and abnormal sound."
            ),
            task="listening to music",
            stimuli="normal sound, abnormal sound",
        )
    )
    assert text == (
        "Listening to music with the contrast between "
        "normal sound and abnormal sound."
    )
    assert "Task:" not in text
    assert "Subjects:" not in text


def test_heuristic_uses_kept_label_not_methods_dump():
    rewriter = HeuristicRewriter()
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="Emotion localizer",
            methods_excerpt=(
                "Scanning used a 3T system. The amygdala and frontal cortex "
                "were used as ROIs."
            ),
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="faces",
                    block_labels=BlockLabels(outer="faces > shapes"),
                    caption="Peak activations",
                )
            ],
        )
    )
    structured = by_key["T1::faces"]
    assert structured.task == ""
    assert "faces > shapes" in structured.text
    assert "amygdala" not in flatten_text(structured).lower()
    assert "3T" not in flatten_text(structured)
    assert structured.stimuli == ""


def test_heuristic_falls_back_to_caption_when_labels_are_empty():
    rewriter = HeuristicRewriter()
    structured = rewriter.rewrite(
        BlockTextBundle(
            pmid=1,
            pmcid=1,
            table_id="T1",
            block_id="default",
            block_labels=BlockLabels(),
            caption="All movement conditions versus Rest.",
        )
    )
    assert "versus Rest" in structured.text
    assert structured.task == ""


def test_heuristic_rewrite_paper_shares_task_across_blocks():
    rewriter = HeuristicRewriter()
    paper = PaperTextBundle(
        pmid=1,
        pmcid=1,
        title="Certainty during color and motion",
        methods_excerpt="Participants rated certainty after color or motion trials.",
        blocks=[
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T2",
                block_id="default",
                block_labels=BlockLabels(),
                caption="Certainty ratings in color trials.",
            ),
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T3",
                block_id="default",
                block_labels=BlockLabels(),
                caption="Certainty ratings in motion trials.",
            ),
        ],
    )
    by_key = rewriter.rewrite_paper(paper)
    assert by_key["T2::default"].task == by_key["T3::default"].task
    assert "color trials" in by_key["T2::default"].text
    assert "motion trials" in by_key["T3::default"].text


class _FakePaperClient:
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
            table_id = payload.get("table_id")
            effect = (
                "correlation with certainty in color trials"
                if table_id == "T2"
                else "correlation with certainty in motion trials"
            )
            return {
                "blocks": [
                    {
                        "block_id": "default",
                        "text": (
                            "Certainty ratings after perceptual decisions "
                            f"with color and motion displays, contrast {effect}."
                        ),
                    }
                ],
            }
        return {
            "subjects": "healthy adults",
            "experiments": [
                {
                    "name": "main",
                    "task": "Certainty ratings after perceptual decisions",
                    "stimuli": "color and motion displays",
                }
            ],
        }


def test_llm_rewrite_paper_returns_per_block_contrasts():
    rewriter = LLMRewriter(client=_FakePaperClient())
    paper = PaperTextBundle(
        pmid=1,
        pmcid=1,
        title="Certainty",
        methods_excerpt="Participants rated certainty.",
        blocks=[
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T2",
                block_id="default",
                block_labels=BlockLabels(),
                caption="color trials",
            ),
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T3",
                block_id="default",
                block_labels=BlockLabels(),
                caption="motion trials",
            ),
        ],
    )
    by_key = rewriter.rewrite_paper(paper)
    assert by_key["T2::default"].task == "Certainty ratings after perceptual decisions"
    assert "color" in by_key["T2::default"].text
    assert "motion" in by_key["T3::default"].text


def test_join_rewrite_text_flattens_lists():
    assert join_rewrite_text(
        ["Patient TN (cortically blind)", "Control participants"]
    ) == "Patient TN (cortically blind), Control participants"
    assert join_rewrite_text("looming-receding") == "looming-receding"


def test_llm_rewrite_joins_list_stimuli():
    class _ListClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming > receding.",
                        }
                    ],
                }
            return {
                "subjects": [
                    "Patient TN (cortically blind)",
                    "Control participants",
                ],
                "stimuli": [
                    "Flickering circles (20 Hz)",
                    "Static circles",
                ],
                "experiments": [
                    {
                        "name": "main",
                        "task": "looming-receding",
                        "stimuli": [
                            "Flickering circles (20 Hz)",
                            "Static circles",
                        ],
                    }
                ],
            }

    rewriter = LLMRewriter(client=_ListClient())
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title=_TN_TITLE,
            methods_excerpt="Patient TN heard looming and receding sounds.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="looming > receding",
                )
            ],
        )
    )
    structured = by_key["T1::default"]
    assert structured.stimuli == "Flickering circles (20 Hz), Static circles"


def test_llm_payload_includes_article_title():
    captured = {}

    class _CaptureClient:
        def generate_json(self, *, system_prompt, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            fmt = kwargs.get("response_format")
            if "paper_context" in payload:
                captured["table"] = payload
                captured["table_format"] = fmt
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming > receding.",
                        }
                    ],
                }
            captured["paper"] = payload
            captured["paper_format"] = fmt
            return {
                "subjects": "Patient TN",
                "experiments": [
                    {
                        "name": "main",
                        "task": "auditory looming",
                        "stimuli": "looming and receding sounds",
                    }
                ],
            }

    rewriter = LLMRewriter(client=_CaptureClient())
    rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=26557059,
            pmcid=4614319,
            title=_TN_TITLE,
            methods_excerpt="Patient TN heard looming and receding sounds.",
            blocks=[
                BlockTextBundle(
                    pmid=26557059,
                    pmcid=4614319,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="Summary of results for the contrast looming—receding in Patient TN.",
                )
            ],
        )
    )
    assert captured["paper"]["article_title"] == _TN_TITLE
    assert captured["paper"]["methods_excerpt"]
    assert "blocks" not in captured["paper"]
    assert captured["paper_format"] is PaperContextLLMResponse
    assert captured["table_format"] is TableRewriteLLMResponse
    assert "methods_excerpt" not in captured["table"]
    assert captured["table"]["caption"] == (
        "Summary of results for the contrast looming—receding in Patient TN."
    )
    assert captured["table"]["paper_context"]["experiments"]
    assert captured["table"]["paper_context"]["abbreviations"] == {}
    assert "subjects" not in captured["table"]["paper_context"]
    assert captured["table"]["table_notes"] == ""
    table_instructions = captured["table"]["instructions"]
    assert "query-like sentence" in table_instructions.lower()
    assert "do not invent stimuli" in table_instructions.lower()
    assert "locations of clusters" in table_instructions.lower()
    assert "task" not in captured["table_format"].model_fields
    assert "experiment_id" not in captured["table_format"].model_fields


def test_call1_abbreviations_reach_call2_without_table_notes():
    captured = {}

    class _CaptureClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                captured["table"] = payload
                return {
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "n-back with the contrast AD vs CN.",
                        }
                    ],
                }
            captured["paper"] = payload
            return {
                "subjects": "ignored",
                "experiments": [
                    {"task": "n-back", "stimuli": "letters"},
                ],
                "abbreviations": {
                    "AD": "Alzheimer's disease",
                    "CN": "cognitively normal",
                },
            }

    rewriter = LLMRewriter(client=_CaptureClient())
    rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="n-back in AD",
            methods_excerpt="Patients with AD and CN completed an n-back.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(inner="AD vs CN"),
                    table_notes="AD = Alzheimer's disease; CN = cognitively normal.",
                ),
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T2",
                    block_id="default",
                    block_labels=BlockLabels(),
                    table_notes="AD = Alzheimer's disease; CN = cognitively normal.",
                ),
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T2",
                    block_id="other",
                    block_labels=BlockLabels(),
                    table_notes="HC = healthy controls.",
                ),
            ],
        )
    )
    assert "table_notes" not in captured["paper"]
    assert captured["table"]["table_notes"] == (
        "AD = Alzheimer's disease; CN = cognitively normal."
    )
    assert captured["table"]["paper_context"]["abbreviations"] == {
        "AD": "Alzheimer's disease",
        "CN": "cognitively normal",
    }
    assert rewriter.last_call1["abbreviations"]["AD"] == "Alzheimer's disease"
    assert "paper_context.abbreviations" in captured["table"]["instructions"]


def test_llm_uses_call2_text_not_labels():
    class _TypedClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "faces",
                            "text": "Judging emotional faces versus shapes.",
                        }
                    ],
                }
            return {
                "subjects": "healthy adults",
                "experiments": [
                    {
                        "name": "main",
                        "task": "faces vs shapes",
                        "stimuli": "face and shape blocks",
                    }
                ],
            }

    rewriter = LLMRewriter(client=_TypedClient())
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
                    table_id="T1",
                    block_id="faces",
                    block_labels=BlockLabels(outer="faces > shapes"),
                    caption="Peak activations",
                )
            ],
        )
    )
    assert by_key["T1::faces"].text == "Judging emotional faces versus shapes."
    assert by_key["T1::faces"].task == "faces vs shapes"


def test_missing_block_id_falls_back_to_heuristic():
    class _WrongIdClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "not-the-leaf",
                            "text": "This sentence belongs to a different id.",
                        }
                    ],
                }
            return {
                "subjects": "healthy adults",
                "experiments": [
                    {
                        "name": "main",
                        "task": "faces vs shapes",
                        "stimuli": "face and shape blocks",
                    }
                ],
            }

    rewriter = LLMRewriter(client=_WrongIdClient())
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
                    table_id="T1",
                    block_id="faces",
                    block_labels=BlockLabels(outer="faces > shapes"),
                    caption="Peak activations",
                )
            ],
        )
    )
    assert "This sentence belongs to a different id." not in by_key["T1::faces"].text
    assert "faces > shapes" in by_key["T1::faces"].text
    assert by_key["T1::faces"].task == "faces vs shapes"


def test_llm_task_equal_to_title_is_cleared():
    class _TitleClient:
        last_usage = TokenUsage(
            prompt_tokens=4, completion_tokens=2, total_tokens=6, n_calls=1, model="m"
        )

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming > receding.",
                        }
                    ],
                }
            return {
                "subjects": "",
                "experiments": [
                    {"name": "main", "task": _TN_TITLE, "stimuli": ""}
                ],
            }

    meter = UsageMeter()
    rewriter = LLMRewriter(client=_TitleClient())
    rewriter.usage_meter = meter
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title=_TN_TITLE,
            methods_excerpt="Looming sounds.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="looming > receding",
                )
            ],
        )
    )
    assert by_key["T1::default"].task == ""
    assert rewriter.n_task_title_rejected == 1
    assert rewriter.n_task_retries == 1
    assert meter.job("rewrite_paper")["n_calls"] == 2
    assert meter.job("rewrite_paper")["prompt_tokens"] == 8
    assert meter.job("rewrite_table")["n_calls"] == 1


def test_llm_retries_when_task_is_empty_then_fills_it():
    class _EmptyThenTaskClient:
        paper_calls = 0
        last_paper_instructions = ""

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming > receding.",
                        }
                    ],
                }
            self.paper_calls += 1
            self.last_paper_instructions = payload["instructions"]
            task = "" if self.paper_calls == 1 else "looming-receding"
            return {
                "subjects": "Patient TN",
                "experiments": [
                    {
                        "name": "main",
                        "task": task,
                        "stimuli": "looming and receding sounds",
                    }
                ],
            }

    client = _EmptyThenTaskClient()
    rewriter = LLMRewriter(client=client)
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title=_TN_TITLE,
            methods_excerpt="Patient TN heard looming and receding sounds.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="looming > receding",
                )
            ],
        )
    )
    assert client.paper_calls == 2
    assert rewriter.n_task_retries == 1
    assert by_key["T1::default"].task == "looming-receding"
    assert "task is required" in client.last_paper_instructions.lower()


def test_llm_retries_when_task_copies_title_then_fills_paradigm():
    class _TitleThenParadigmClient:
        paper_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming > receding.",
                        }
                    ],
                }
            self.paper_calls += 1
            task = _TN_TITLE if self.paper_calls == 1 else "auditory looming"
            return {
                "subjects": "Patient TN",
                "experiments": [
                    {"name": "main", "task": task, "stimuli": "looming sounds"}
                ],
            }

    rewriter = LLMRewriter(client=_TitleThenParadigmClient())
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title=_TN_TITLE,
            methods_excerpt="Patient TN heard looming sounds.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="looming > receding",
                )
            ],
        )
    )
    assert by_key["T1::default"].task == "auditory looming"
    assert rewriter.n_task_retries == 1
    assert rewriter.n_task_title_rejected == 0


def test_llm_two_experiments_table_picks_experiment_two():
    class _TwoExpClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "subjects": "24 healthy adults",
                    "experiments": [
                        {
                            "name": "experiment 1",
                            "task": "mental rotation",
                            "stimuli": "3D figures",
                        },
                        {
                            "name": "experiment 2",
                            "task": "n-back",
                            "stimuli": "letter sequences",
                        },
                    ],
                }
            return {
                "experiment_name": "experiment 2",
                "blocks": [
                    {
                        "block_id": "default",
                        "text": "n-back with letter sequences, contrast 2-back > 0-back.",
                    }
                ],
            }

    by_key = LLMRewriter(client=_TwoExpClient()).rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="Two experiments",
            methods_excerpt="Experiment 1 mental rotation. Experiment 2 n-back.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T3",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="2-back vs 0-back, Experiment 2",
                )
            ],
        )
    )
    structured = by_key["T3::default"]
    assert structured.task == ""
    assert structured.stimuli == ""
    assert "n-back" in structured.text
    assert "2-back" in structured.text
    assert "mental rotation" not in structured.text


def test_llm_one_experiment_omitted_name_inherits():
    class _OmitNameClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "subjects": "adults",
                    "experiments": [
                        {"name": "main", "task": "n-back", "stimuli": "letters"}
                    ],
                }
            return {
                "experiment_name": "",
                "blocks": [
                    {
                        "block_id": "default",
                        "text": "n-back with letter sequences, contrast 2-back > 0-back.",
                    }
                ],
            }

    by_key = LLMRewriter(client=_OmitNameClient()).rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="Working memory",
            methods_excerpt="n-back.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="2-back > 0-back",
                )
            ],
        )
    )
    assert by_key["T1::default"].task == "n-back"


def test_llm_retries_when_block_text_missing():
    class _EmptyThenTextClient:
        table_calls = 0
        last_table_instructions = ""

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "subjects": "adults",
                    "experiments": [
                        {
                            "name": "experiment 1",
                            "task": "mental rotation",
                            "stimuli": "",
                        },
                        {"name": "experiment 2", "task": "n-back", "stimuli": ""},
                    ],
                }
            self.table_calls += 1
            self.last_table_instructions = payload["instructions"]
            text = (
                ""
                if self.table_calls == 1
                else "n-back with the contrast between 2-back > 0-back."
            )
            return {
                "blocks": [{"block_id": "default", "text": text}],
            }

    client = _EmptyThenTextClient()
    rewriter = LLMRewriter(client=client)
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="Two experiments",
            methods_excerpt="Two tasks.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T3",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="Experiment 2",
                )
            ],
        )
    )
    assert client.table_calls == 2
    assert rewriter.n_table_name_retries == 1
    assert "every listed block_id" in client.last_table_instructions.lower()
    assert by_key["T3::default"].task == ""
    assert "2-back" in by_key["T3::default"].text


def test_llm_retries_caption_chrome_then_uses_clean_sentence():
    class _ChromeThenCleanClient:
        table_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "subjects": "622 healthy adults",
                    "experiments": [
                        {
                            "task": "Creative cognition meta-analysis",
                            "stimuli": "",
                        }
                    ],
                }
            self.table_calls += 1
            text = (
                "Locations of clusters with significant ALE values for "
                "unusual generation tasks."
                if self.table_calls == 1
                else (
                    "Creative cognition ALE meta-analysis of unusual "
                    "generation tasks."
                )
            )
            return {"blocks": [{"block_id": "default", "text": text}]}

    client = _ChromeThenCleanClient()
    rewriter = LLMRewriter(client=client)
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=23966927,
            pmcid=1,
            title="Creative cognition",
            methods_excerpt="ALE of creative cognition.",
            blocks=[
                BlockTextBundle(
                    pmid=23966927,
                    pmcid=1,
                    table_id="T4",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption=(
                        "Locations of clusters with significant ALE values "
                        "for unusual generation tasks."
                    ),
                )
            ],
        )
    )
    assert client.table_calls == 2
    assert rewriter.n_table_name_retries == 1
    assert "clusters" not in by_key["T4::default"].text.lower()
    assert "unusual generation" in by_key["T4::default"].text.lower()


def test_llm_same_table_two_blocks_one_table_call_caption_once():
    class _SameTableClient:
        table_calls = 0
        table_payload = None

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "subjects": "adults",
                    "experiments": [
                        {"name": "main", "task": "n-back", "stimuli": ""}
                    ],
                }
            self.table_calls += 1
            self.table_payload = payload
            return {
                "experiment_name": "main",
                "blocks": [
                    {
                        "block_id": "a",
                        "text": "n-back with letter sequences, contrast 2-back > 0-back.",
                    },
                    {
                        "block_id": "b",
                        "text": "n-back with letter sequences, contrast 1-back > 0-back.",
                    },
                ],
            }

    client = _SameTableClient()
    caption = "Working memory contrasts, full caption kept"
    rewriter = LLMRewriter(client=client)
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="WM",
            methods_excerpt="n-back.",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="a",
                    block_labels=BlockLabels(outer="2-back > 0-back"),
                    caption=caption,
                ),
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="b",
                    block_labels=BlockLabels(outer="1-back > 0-back"),
                    caption=caption,
                ),
            ],
        )
    )
    assert client.table_calls == 1
    assert rewriter.n_table_rewrites == 1
    assert client.table_payload["caption"] == caption
    assert json.dumps(client.table_payload).count(caption) == 1
    assert len(client.table_payload["blocks"]) == 2
    assert "caption" not in client.table_payload["blocks"][0]
    assert "2-back" in by_key["T1::a"].text
    assert "1-back" in by_key["T1::b"].text
    assert by_key["T1::a"].task == "n-back"


def test_task_copies_title_does_not_blank_short_task_inside_title():
    assert task_copies_title(_TN_TITLE, _TN_TITLE)
    assert task_copies_title(f"Task: {_TN_TITLE}", _TN_TITLE)
    assert not task_copies_title(
        "Certainty ratings after perceptual decisions",
        "Certainty",
    )
    assert not task_copies_title(
        "n-back",
        "Working memory n-back in prefrontal cortex of older adults",
    )
    structured = TextStructured(task="n-back")
    assert not reject_title_as_task(
        structured,
        "Working memory n-back in prefrontal cortex of older adults",
    )
    assert structured.task == "n-back"


def test_clean_contrast_caption_tn_t1_and_main_effect():
    assert (
        clean_contrast_caption(
            "Summary of results for the contrast looming—receding in Patient TN."
        )
        == "looming > receding"
    )
    cleaned_main = clean_contrast_caption(
        "Summary of results for the main effect of motion condition "
        "(looming, receding, stationary) in Patient TN."
    )
    assert cleaned_main.startswith("main effect of motion condition")
    assert ">" not in cleaned_main
    assert "looming > receding" not in cleaned_main


def test_heuristic_tn_fixture_does_not_copy_title():
    rewriter = HeuristicRewriter()
    paper = PaperTextBundle(
        pmid=26557059,
        pmcid=4614319,
        title=_TN_TITLE,
        methods_excerpt="Patient TN heard looming and receding sounds.",
        blocks=[
            BlockTextBundle(
                pmid=26557059,
                pmcid=4614319,
                table_id="T1",
                block_id="default",
                block_labels=BlockLabels(),
                caption="Summary of results for the contrast looming—receding in Patient TN.",
            ),
            BlockTextBundle(
                pmid=26557059,
                pmcid=4614319,
                table_id="T2A",
                block_id="default",
                block_labels=BlockLabels(),
                caption=(
                    "Summary of results for the main effect of motion condition "
                    "in Patient TN."
                ),
            ),
            BlockTextBundle(
                pmid=26557059,
                pmcid=4614319,
                table_id="T2B",
                block_id="default",
                block_labels=BlockLabels(),
                caption=(
                    "Summary of results for the main effect of motion condition "
                    "in the control group."
                ),
            ),
        ],
    )
    by_key = rewriter.rewrite_paper(paper)
    assert by_key["T1::default"].task == ""
    assert "looming > receding" in by_key["T1::default"].text
    assert "main effect of motion condition" in by_key["T2A::default"].text
    assert "main effect of motion condition" in by_key["T2B::default"].text
    assert by_key["T1::default"].task != _TN_TITLE


def test_get_rewriter_heuristic_default():
    assert isinstance(get_rewriter("heuristic"), HeuristicRewriter)


def test_chrome_stripped_labels_flatten_from_caption():
    rewriter = HeuristicRewriter()
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=1,
            pmcid=1,
            title="Motor study",
            blocks=[
                BlockTextBundle(
                    pmid=1,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(outer=None, inner=None),
                    caption="All movement conditions versus Rest.",
                )
            ],
        )
    )
    text = flatten_text(by_key["T1::default"])
    assert "SMA" not in text
    assert "SII" not in text
    assert "All movement conditions versus Rest" in text
    assert "Task:" not in text
    assert "Motor study" not in text


def test_quality_ok_rejects_missing_task_when_required():
    structured = TextStructured(text="", task="")
    ok, reason = quality_ok(structured, set(), require_task=True)
    assert ok is False
    assert reason == "missing_task"


def test_quality_ok_keeps_effect_only_when_task_not_required():
    structured = TextStructured(
        text="fMRI experiment with the contrast between faces > shapes.",
        task="",
    )
    ok, reason = quality_ok(structured, set(), require_task=False)
    assert ok is True
    assert reason == "ok"


def test_quality_ok_accepts_short_paradigm_name():
    structured = TextStructured(
        text="n-back with the contrast between 2-back > 0-back.",
        task="n-back",
    )
    ok, reason = quality_ok(structured, set(), require_task=True)
    assert ok is True
    assert reason == "ok"


def test_quality_ok_rejects_empty_flatten():
    ok, reason = quality_ok(TextStructured(), set(), require_task=False)
    assert ok is False
    assert reason == "empty"


def test_quality_ok_rejects_region_leakage():
    structured = TextStructured(
        text="n-back with the contrast between faces > shapes in amygdala.",
        task="n-back",
    )
    ok, reason = quality_ok(structured, {"amygdala"}, require_task=True)
    assert ok is False
    assert reason == "region_leakage"


def test_has_caption_chrome_flags_ale_cluster_prose():
    assert has_caption_chrome(
        "Locations of clusters with significant ALE values for "
        "the creative cognition meta-analysis."
    )
    assert has_caption_chrome(
        "The table displays locations of clusters with significant ALE values."
    )
    assert not has_caption_chrome(
        "Creative cognition ALE meta-analysis with the contrast between "
        "combination and generation tasks."
    )


def test_quality_ok_rejects_caption_chrome():
    structured = TextStructured(
        text=(
            "Locations of clusters with significant ALE values for "
            "the creative cognition meta-analysis."
        ),
        task="Creative cognition meta-analysis",
    )
    ok, reason = quality_ok(structured, set(), require_task=True)
    assert ok is False
    assert reason == "caption_chrome"


def test_clean_contrast_caption_strips_ale_cluster_furniture():
    assert (
        clean_contrast_caption(
            "Locations of clusters with significant ALE values for "
            "unusual generation tasks."
        )
        == "unusual generation tasks"
    )
    assert (
        clean_contrast_caption(
            "The table displays locations of clusters with significant ALE "
            "values for the creative cognition meta-analysis."
        )
        == "the creative cognition meta-analysis"
    )


def test_salvage_clears_leaking_slots_without_inventing_task():
    structured = TextStructured(
        text="faces in the amygdala with the contrast between faces > shapes.",
        task="faces in the amygdala",
        stimuli="faces shown in the amygdala localizer",
    )
    salvaged = _salvage_region_leakage(structured, {"amygdala"})
    assert salvaged.task == ""
    assert salvaged.stimuli == ""
    assert "amygdala" not in salvaged.text.lower()
    assert "fMRI experiment" in salvaged.text


def _certainty_paper() -> PaperTextBundle:
    return PaperTextBundle(
        pmid=1,
        pmcid=1,
        title="Certainty",
        methods_excerpt="Participants rated certainty.",
        blocks=[
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T2",
                block_id="default",
                block_labels=BlockLabels(),
                caption="color trials",
            ),
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T3",
                block_id="default",
                block_labels=BlockLabels(),
                caption="motion trials",
            ),
        ],
    )


class _CountingPaperClient(_FakePaperClient):
    def __init__(self) -> None:
        self.n_calls = 0

    def generate_json(self, **kwargs):
        self.n_calls += 1
        return super().generate_json(**kwargs)


def test_rewrite_cache_fingerprint_changes_with_model():
    gemini_a = rewrite_cache_fingerprint(rewriter_kind="gemini", model="a")
    gemini_b = rewrite_cache_fingerprint(rewriter_kind="gemini", model="b")
    heuristic = rewrite_cache_fingerprint(rewriter_kind="heuristic", model="")
    assert gemini_a != gemini_b
    assert gemini_a != heuristic


def test_cached_rewrite_paper_saves_and_resumes(tmp_path):
    client = _CountingPaperClient()
    rewriter = LLMRewriter(client=client)
    paper = _certainty_paper()
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    first, first_hit = cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    assert first_hit is False
    assert client.n_calls > 0
    calls_after_first = client.n_calls
    second, second_hit = cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    assert second_hit is True
    assert client.n_calls == calls_after_first
    assert second["T2::default"].task == first["T2::default"].task
    assert "color" in second["T2::default"].text


def test_cached_rewrite_paper_force_skips_cache(tmp_path):
    client = _CountingPaperClient()
    rewriter = LLMRewriter(client=client)
    paper = _certainty_paper()
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    calls_after_first = client.n_calls
    rewritten, cache_hit = cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
        force=True,
    )
    assert cache_hit is False
    assert client.n_calls > calls_after_first
    assert rewritten["T2::default"].task


def test_cached_rewrite_paper_fingerprint_mismatch_rewrites(tmp_path):
    client = _CountingPaperClient()
    rewriter = LLMRewriter(client=client)
    paper = _certainty_paper()
    cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=rewrite_cache_fingerprint(rewriter_kind="locally", model="old"),
    )
    calls_after_first = client.n_calls
    _, cache_hit = cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=rewrite_cache_fingerprint(rewriter_kind="locally", model="new"),
    )
    assert cache_hit is False
    assert client.n_calls > calls_after_first


def test_cached_rewrite_paper_input_change_rewrites(tmp_path):
    client = _CountingPaperClient()
    rewriter = LLMRewriter(client=client)
    paper = _certainty_paper()
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    calls_after_first = client.n_calls
    changed = paper.model_copy(update={"title": "A different paper title"})
    _, cache_hit = cached_rewrite_paper(
        rewriter,
        changed,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    assert cache_hit is False
    assert client.n_calls > calls_after_first


def test_force_rewrite_flag_on_parser():
    args = build_parser().parse_args(["--step", "text", "--force-rewrite"])
    assert args.force_rewrite is True
    default = build_parser().parse_args(["--step", "text"])
    assert default.force_rewrite is False


def test_paper_instructions_keep_acronyms_without_subjects_field():
    lowered = _PAPER_INSTRUCTIONS.lower()
    assert '"subjects"' not in lowered
    assert "keep the acronym" in lowered or "keep the abbreviation" in lowered
    assert "experiments" in lowered
    assert "table_notes" not in lowered
    assert "table notes" not in lowered


def test_table_instructions_natural_sentence():
    lowered = _TABLE_INSTRUCTIONS.lower()
    assert "query-like sentence" in lowered
    assert "do not invent" in lowered
    assert "do not mention subjects" in lowered
    assert "table_notes" in lowered or "table notes" in lowered
    assert "experiment_id" not in lowered
    assert "locations of clusters" in lowered
    assert "ale" in lowered


def test_extra_subjects_in_call1_json_are_ignored():
    class _VerboseSubjectsClient:
        def __init__(self) -> None:
            self.n_paper_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Viewing faces versus shapes.",
                        }
                    ],
                }
            self.n_paper_calls += 1
            return {
                "subjects": (
                    "19 healthy participants with normal weight "
                    "(BMI 18–25 kg/m2), between 20–40 years old, "
                    "right-handed, non-smoking, with stable weight "
                    "and no current alcohol consumption of >28 units "
                    "per week"
                ),
                "experiments": [
                    {
                        "name": "main",
                        "task": "forced choice task",
                        "stimuli": "food images",
                    }
                ],
            }

    client = _VerboseSubjectsClient()
    rewriter = LLMRewriter(client=client)
    paper = PaperTextBundle(
        pmid=1,
        pmcid=1,
        title="Food choice",
        methods_excerpt="Healthy adults chose between foods.",
        blocks=[
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T1",
                block_id="default",
                block_labels=BlockLabels(),
                caption="food > non-food",
            )
        ],
    )
    by_key = rewriter.rewrite_paper(paper)
    assert client.n_paper_calls == 1
    assert "right-handed" not in by_key["T1::default"].text
    assert "subjects" not in by_key["T1::default"].model_dump()


def test_cached_rewrite_paper_stores_call1_and_call2(tmp_path):
    client = _CountingPaperClient()
    rewriter = LLMRewriter(client=client)
    paper = _certainty_paper()
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    payload = json.loads((tmp_path / "1.json").read_text(encoding="utf-8"))
    assert payload["call1"]["experiments"][0]["task"]
    assert "subjects" not in payload["call1"]
    assert "T2" in payload["call2"]
    assert payload["call2"]["T2"]["blocks"]
    assert payload["call2"]["T3"]["blocks"]
    calls_after_first = client.n_calls
    _, cache_hit = cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    assert cache_hit is True
    assert client.n_calls == calls_after_first


def test_table_payload_includes_table_notes():
    captured = {}

    class _CaptureClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                captured["table"] = payload
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Resting-state fMRI with the contrast between CPI < HC.",
                        }
                    ],
                }
            return {
                "subjects": "CPI patients and healthy controls",
                "experiments": [
                    {
                        "name": "main",
                        "task": "resting-state fMRI",
                        "stimuli": "",
                    }
                ],
            }

    notes = "CPI = chronic primary insomnia; HC = healthy controls."
    rewriter = LLMRewriter(client=_CaptureClient())
    rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=2,
            pmcid=2,
            title="Insomnia",
            methods_excerpt="Resting-state ALFF in CPI and HC.",
            blocks=[
                BlockTextBundle(
                    pmid=2,
                    pmcid=2,
                    table_id="t0010",
                    block_id="default",
                    block_labels=BlockLabels(),
                    caption="ALFF differences",
                    table_notes=notes,
                )
            ],
        )
    )
    assert captured["table"]["table_notes"] == notes


def test_cached_rewrite_paper_input_hash_includes_table_notes(tmp_path):
    client = _CountingPaperClient()
    rewriter = LLMRewriter(client=client)
    paper = _certainty_paper()
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    cached_rewrite_paper(
        rewriter,
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    calls_after_first = client.n_calls
    changed_blocks = [
        block.model_copy(update={"table_notes": "CPI = chronic primary insomnia"})
        for block in paper.blocks
    ]
    changed = paper.model_copy(update={"blocks": changed_blocks})
    _, cache_hit = cached_rewrite_paper(
        rewriter,
        changed,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    assert cache_hit is False
    assert client.n_calls > calls_after_first


def test_rewrite_workers_flag_on_parser():
    args = build_parser().parse_args(
        ["--step", "text", "--rewrite-workers", "2"]
    )
    assert args.rewrite_workers == 2
    default = build_parser().parse_args(["--step", "text"])
    assert default.rewrite_workers == 1


def test_rewrite_cached_papers_caps_inflight_workers(tmp_path):
    import threading
    import time

    lock = threading.Lock()
    inflight = 0
    max_inflight = 0

    class _SlowRewriter:
        n_task_title_rejected = 0
        n_task_retries = 0
        n_table_rewrites = 0
        n_table_name_retries = 0

        def rewrite_paper(self, paper):
            nonlocal inflight, max_inflight
            with lock:
                inflight += 1
                max_inflight = max(max_inflight, inflight)
            time.sleep(0.05)
            with lock:
                inflight -= 1
            return {
                f"{block.table_id}::{block.block_id}": TextStructured(
                    task="n-back"
                )
                for block in paper.blocks
            }

    papers = [
        PaperTextBundle(
            pmid=pmid,
            pmcid=pmid,
            blocks=[
                BlockTextBundle(
                    pmid=pmid,
                    pmcid=pmid,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(),
                )
            ],
        )
        for pmid in (10, 11, 12)
    ]
    results = rewrite_cached_papers(
        papers,
        rewriter=_SlowRewriter(),
        cache_dir=tmp_path,
        fingerprint="test",
        max_workers=2,
    )
    assert len(results) == 3
    assert max_inflight == 2
    assert {item.pmid for item in results} == {10, 11, 12}

