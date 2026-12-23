"""Structured experiment-text rewrite and flattening."""

import json

from src.ai.base import TokenUsage, UsageMeter
from src.schemas import (
    BlockLabels,
    BlockTextBundle,
    EffectType,
    PaperContextLLMResponse,
    PaperTextBundle,
    TableRewriteLLMResponse,
    TextStructured,
    construct_abbreviations,
    join_rewrite_text,
)
from src.pipeline import build_parser
from src.text.llm_rewrite import (
    HeuristicRewriter,
    LLMRewriter,
    REWRITE_MAX_RETRIES,
    TEXT_ORIGIN_HEURISTIC_EMPTY,
    TEXT_ORIGIN_LLM,
    _PAPER_INSTRUCTIONS,
    _REWRITE_SYSTEM,
    _TABLE_INSTRUCTIONS,
    _TABLE_TEXT_RETRY_REMINDER,
    _TASK_RETRY_REMINDER,
    cached_rewrite_paper,
    clean_contrast_caption,
    flatten_text,
    get_rewriter,
    has_caption_chrome,
    has_region_leakage,
    load_anatomy_lexicon,
    quality_ok,
    reject_title_as_task,
    rewrite_cache_fingerprint,
    rewrite_cached_papers,
    rewrite_temperature,
    task_copies_title,
)

_TN_TITLE = (
    "Looming sounds as warning signals: the survival advantage of "
    "evolutionarily ancient neural pathways"
)


def test_flatten_text_uses_named_slots():
    text = flatten_text(
        TextStructured(
            task="Auditory oddball",
            subjects="Healthy controls and ASD participants",
            stimuli="Standard tones, deviant tones",
            experimental_effect="Deviant > Standard",
            group_comparison="Controls > ASD",
        )
    )
    assert "Task: Auditory oddball" in text
    assert "Subjects: Healthy controls and ASD participants" in text
    assert "Stimuli: Standard tones, deviant tones" in text
    assert "Experimental effect: Deviant > Standard" in text
    assert "Group comparison: Controls > ASD" in text


def test_flatten_text_omits_empty_slots():
    text = flatten_text(
        TextStructured(
            task="N-back",
            experimental_effect="2-back > 0-back",
        )
    )
    assert text == "Task: N-back\nExperimental effect: 2-back > 0-back"
    assert "Subjects:" not in text
    assert "Stimuli:" not in text
    assert "Group comparison:" not in text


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
    assert structured.experimental_effect == "faces > shapes"
    assert structured.effect_type == EffectType.CONTRAST
    assert "amygdala" not in flatten_text(structured).lower()
    assert structured.subjects == ""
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
    assert structured.experimental_effect == "All movement conditions versus Rest"
    assert structured.effect_type == EffectType.VS_BASELINE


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
    assert by_key["T2::default"].experimental_effect == (
        "Certainty ratings in color trials"
    )
    assert by_key["T3::default"].experimental_effect == (
        "Certainty ratings in motion trials"
    )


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
                "experiment_name": "main",
                "blocks": [
                    {
                        "block_id": "default",
                        "experimental_effect": effect,
                        "group_comparison": "",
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
    assert by_key["T2::default"].subjects == "healthy adults"
    assert "color" in by_key["T2::default"].experimental_effect
    assert "motion" in by_key["T3::default"].experimental_effect


def test_join_rewrite_text_flattens_lists():
    assert join_rewrite_text(
        ["Patient TN (cortically blind)", "Control participants"]
    ) == "Patient TN (cortically blind), Control participants"
    assert join_rewrite_text("looming-receding") == "looming-receding"


def test_llm_rewrite_joins_list_subjects_and_stimuli():
    class _ListClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "default",
                            "experimental_effect": "looming > receding",
                            "effect_type": "contrast",
                            "group_comparison": "",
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
    assert "[" not in structured.subjects
    assert structured.subjects == (
        "Patient TN (cortically blind), Control participants"
    )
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
                            "experimental_effect": "looming > receding",
                            "effect_type": "contrast",
                            "group_comparison": "",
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
    assert captured["table"]["table_notes"] == ""
    table_instructions = captured["table"]["instructions"]
    assert "correlation, regression, parametric" in table_instructions
    assert "task" not in captured["table_format"].model_fields


def test_llm_uses_call2_text_not_labels():
    class _TypedClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "faces",
                            "experimental_effect": "faces > shapes",
                            "effect_type": "interaction",
                            "group_comparison": "",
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
    assert by_key["T1::faces"].effect_type == EffectType.INTERACTION


def test_llm_omitted_effect_type_is_other_not_heuristic():
    class _NoTypeClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "experiment_name": "main",
                    "blocks": [
                        {
                            "block_id": "faces",
                            "experimental_effect": "faces > shapes",
                            "group_comparison": "",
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

    rewriter = LLMRewriter(client=_NoTypeClient())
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
    assert by_key["T1::faces"].effect_type == EffectType.OTHER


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
                            "experimental_effect": "looming > receding",
                            "group_comparison": "",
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
    assert rewriter.n_task_retries == REWRITE_MAX_RETRIES
    assert meter.job("rewrite_paper")["n_calls"] == 1 + REWRITE_MAX_RETRIES
    assert meter.job("rewrite_paper")["prompt_tokens"] == 4 * (1 + REWRITE_MAX_RETRIES)
    assert meter.job("rewrite_table")["n_calls"] == 1 + REWRITE_MAX_RETRIES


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
                            "experimental_effect": "looming > receding",
                            "effect_type": "contrast",
                            "group_comparison": "",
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
                            "experimental_effect": "looming > receding",
                            "group_comparison": "",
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


def test_llm_retries_paper_context_up_to_three_times_when_task_stays_empty():
    class _AlwaysEmptyTaskClient:
        def __init__(self) -> None:
            self.paper_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming and receding.",
                        }
                    ]
                }
            self.paper_calls += 1
            return {"experiments": [{"task": "", "stimuli": ""}]}

    client = _AlwaysEmptyTaskClient()
    rewriter = LLMRewriter(client=client)
    rewriter.rewrite_paper(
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
                    block_labels=BlockLabels(outer="looming > receding"),
                )
            ],
        )
    )
    assert rewriter.n_task_retries == REWRITE_MAX_RETRIES
    assert client.paper_calls == 1 + REWRITE_MAX_RETRIES


def test_llm_retries_table_text_up_to_three_times_when_sentence_stays_empty():
    class _EmptyTableTextClient:
        def __init__(self) -> None:
            self.table_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {"task": "auditory looming", "stimuli": "looming sounds"}
                    ]
                }
            self.table_calls += 1
            return {"blocks": [{"block_id": "default", "text": ""}]}

    client = _EmptyTableTextClient()
    rewriter = LLMRewriter(client=client)
    rewriter.rewrite_paper(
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
                    block_labels=BlockLabels(outer="looming > receding"),
                    caption="looming > receding",
                )
            ],
        )
    )
    assert rewriter.n_table_name_retries == REWRITE_MAX_RETRIES
    assert rewriter.n_table_rewrites == 1 + REWRITE_MAX_RETRIES
    assert client.table_calls == 1 + REWRITE_MAX_RETRIES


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
                        "experimental_effect": "2-back > 0-back",
                        "effect_type": "contrast",
                        "group_comparison": "",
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
    assert structured.task == "n-back"
    assert structured.stimuli == "letter sequences"
    assert structured.experimental_effect == "2-back > 0-back"
    assert "mental rotation" not in structured.task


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
                        "experimental_effect": "2-back > 0-back",
                        "effect_type": "contrast",
                        "group_comparison": "",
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


def test_llm_two_experiments_missing_name_leaves_task_empty():
    class _MissingNameClient:
        table_calls = 0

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
            return {
                "experiment_name": "",
                "blocks": [
                    {
                        "block_id": "default",
                        "experimental_effect": "2-back > 0-back",
                        "effect_type": "contrast",
                        "group_comparison": "",
                    }
                ],
            }

    client = _MissingNameClient()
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
    assert client.table_calls == 1 + REWRITE_MAX_RETRIES
    assert rewriter.n_table_name_retries == REWRITE_MAX_RETRIES
    assert by_key["T3::default"].task == ""
    assert by_key["T3::default"].experimental_effect == "2-back > 0-back"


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
                        "experimental_effect": "2-back > 0-back",
                        "effect_type": "contrast",
                        "group_comparison": "",
                    },
                    {
                        "block_id": "b",
                        "experimental_effect": "1-back > 0-back",
                        "effect_type": "contrast",
                        "group_comparison": "",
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
    assert by_key["T1::a"].experimental_effect == "2-back > 0-back"
    assert by_key["T1::b"].experimental_effect == "1-back > 0-back"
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
    assert by_key["T1::default"].experimental_effect == "looming > receding"
    assert by_key["T1::default"].effect_type == EffectType.CONTRAST
    assert by_key["T2A::default"].experimental_effect == (
        "main effect of motion condition"
    )
    assert by_key["T2A::default"].effect_type == EffectType.MAIN_EFFECT
    assert by_key["T2B::default"].experimental_effect == (
        "main effect of motion condition"
    )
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
    structured = TextStructured(
        task="",
        experimental_effect="faces > shapes",
    )
    ok, reason = quality_ok(structured, set(), require_task=True)
    assert ok is False
    assert reason == "missing_task"


def test_quality_ok_keeps_effect_only_when_task_not_required():
    structured = TextStructured(
        task="",
        experimental_effect="faces > shapes",
    )
    ok, reason = quality_ok(structured, set(), require_task=False)
    assert ok is True
    assert reason == "ok"


def test_quality_ok_accepts_short_paradigm_name():
    structured = TextStructured(
        task="n-back",
        experimental_effect="2-back > 0-back",
    )
    ok, reason = quality_ok(structured, set(), require_task=True)
    assert ok is True
    assert reason == "ok"


def test_quality_ok_flags_caption_chrome():
    structured = TextStructured(
        text="The table displays looming versus receding sounds.",
        task="auditory looming",
    )
    assert has_caption_chrome(structured.text)
    ok, reason = quality_ok(structured, set(), require_task=True)
    assert ok is False
    assert reason == "caption_chrome"


def test_quality_ok_rejects_empty_flatten():
    ok, reason = quality_ok(TextStructured(), set(), require_task=False)
    assert ok is False
    assert reason == "empty"


def test_quality_ok_rejects_region_leakage():
    structured = TextStructured(
        task="n-back",
        experimental_effect="faces > shapes in amygdala",
    )
    ok, reason = quality_ok(structured, {"amygdala"}, require_task=True)
    assert ok is False
    assert reason == "region_leakage"


def test_salvage_clears_leaking_slots_without_inventing_task():
    from src.pipeline import _salvage_region_leakage

    structured = TextStructured(
        task="faces in the amygdala",
        subjects="healthy adults",
        stimuli="faces shown in the amygdala localizer",
        experimental_effect="faces > shapes",
    )
    salvaged = _salvage_region_leakage(structured, {"amygdala"})
    assert salvaged.task == ""
    assert salvaged.stimuli == ""
    assert salvaged.subjects == "healthy adults"
    assert salvaged.experimental_effect == "faces > shapes"
    assert "fMRI experiment" not in salvaged.task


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
    assert second["T2::default"].text == first["T2::default"].text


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
    assert default.rewriter == "locally"


def test_heuristic_cached_rewrite_does_not_write_cache(tmp_path):
    rewriter = HeuristicRewriter()
    rewritten, cache_hit = cached_rewrite_paper(
        rewriter,
        _certainty_paper(),
        cache_dir=tmp_path,
        fingerprint=rewrite_cache_fingerprint(rewriter_kind="heuristic", model=""),
        force=True,
    )
    assert cache_hit is False
    assert rewritten
    assert list(tmp_path.glob("*.json")) == []


def test_heuristic_does_not_overwrite_existing_llm_cache(tmp_path):
    client = _CountingPaperClient()
    paper = _certainty_paper()
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    cached_rewrite_paper(
        LLMRewriter(client=client),
        paper,
        cache_dir=tmp_path,
        fingerprint=fingerprint,
    )
    cache_path = tmp_path / "1.json"
    before = cache_path.read_bytes()
    cached_rewrite_paper(
        HeuristicRewriter(),
        paper,
        cache_dir=tmp_path,
        fingerprint=rewrite_cache_fingerprint(rewriter_kind="heuristic", model=""),
        force=True,
    )
    assert cache_path.read_bytes() == before


def test_table_payload_rotates_task_frames_within_a_table():
    captured: dict = {}

    class _FrameClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                captured["table"] = payload
                return {
                    "blocks": [
                        {
                            "block_id": block["block_id"],
                            "text": (
                                "For the n-back task, activation was greater "
                                "for load than for rest."
                            ),
                        }
                        for block in payload["blocks"]
                    ]
                }
            return {
                "experiments": [
                    {"task": "n-back", "stimuli": "letters"},
                ]
            }

    LLMRewriter(client=_FrameClient()).rewrite_paper(
        PaperTextBundle(
            pmid=3,
            pmcid=3,
            title="Working memory",
            methods_excerpt="Participants performed an n-back task.",
            blocks=[
                BlockTextBundle(
                    pmid=3,
                    pmcid=3,
                    table_id="T1",
                    block_id=block_id,
                    block_labels=BlockLabels(outer=label),
                    caption="n-back contrasts",
                )
                for block_id, label in (
                    ("two_back", "2-back > 1-back"),
                    ("three_back", "3-back > 2-back"),
                    ("four_back", "4-back > rest"),
                )
            ],
        )
    )
    frames = [block["task_frame"] for block in captured["table"]["blocks"]]
    assert len(frames) == 3
    assert len(set(frames)) == 3
    assert set(frames) <= {
        "{clause} in the {task}.",
        "{clause} during the {task}.",
        "{clause} for the {task}.",
        "In the {task}, {clause}.",
    }
    assert "task_frame" in _TABLE_INSTRUCTIONS
    assert "must_include" in _TABLE_INSTRUCTIONS
    good_examples = _TABLE_INSTRUCTIONS.split("GOOD:", 1)[1]
    first_example = good_examples.strip().splitlines()[0]
    assert first_example.startswith("- Greater-than:")
    assert not first_example.startswith('- "During')


def test_table_payload_assigns_word_constraints_per_relation():
    captured: dict = {}

    class _ClauseClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                captured["table"] = payload
                return {
                    "blocks": [
                        {
                            "block_id": block["block_id"],
                            "text": (
                                "In the antisaccade task, activation differed "
                                "across the reported conditions."
                            ),
                        }
                        for block in payload["blocks"]
                    ]
                }
            return {
                "experiments": [
                    {"task": "antisaccade", "stimuli": "peripheral squares"},
                ]
            }

    LLMRewriter(client=_ClauseClient()).rewrite_paper(
        PaperTextBundle(
            pmid=4,
            pmcid=4,
            title="Error processing",
            methods_excerpt="Participants performed an antisaccade task.",
            blocks=[
                BlockTextBundle(
                    pmid=4,
                    pmcid=4,
                    table_id="t0015",
                    block_id="error_correct",
                    block_labels=BlockLabels(outer="Error > correct"),
                    caption="Error-related activation",
                ),
                BlockTextBundle(
                    pmid=4,
                    pmcid=4,
                    table_id="t0015",
                    block_id="active_passive",
                    block_labels=BlockLabels(outer="ACTIVE versus PASSIVE"),
                    caption="Error-related activation",
                ),
                BlockTextBundle(
                    pmid=4,
                    pmcid=4,
                    table_id="t0015",
                    block_id="main_group",
                    block_labels=BlockLabels(outer="Main effect of group"),
                    caption="Error-related activation",
                ),
            ],
        )
    )
    by_id = {block["block_id"]: block for block in captured["table"]["blocks"]}
    assert "required_clause" not in by_id["error_correct"]
    assert by_id["error_correct"]["must_include"] == []
    assert by_id["active_passive"]["must_include"] == [
        ["versus", "vs", "compared"]
    ]
    assert by_id["active_passive"]["must_not_include"] == []
    assert by_id["main_group"]["must_include"] == [["main effect"]]


def test_paper_instructions_extract_abbreviations_from_given_context():
    lowered = _PAPER_INSTRUCTIONS.lower()
    assert "# role & task" in lowered
    assert "# output format" in lowered
    assert "title" in lowered
    assert "abstract" in lowered
    assert "methods only" not in lowered
    assert "fmri" in lowered
    assert "mri" in lowered
    assert "mni" in lowered
    assert "inclusion criteria" in lowered
    assert "keep the acronym" in lowered or "keep the abbreviation" in lowered


def test_table_instructions_limit_length_and_expand_abbreviations():
    lowered = _TABLE_INSTRUCTIONS.lower()
    assert "# role & task" in lowered
    assert "# output format" in lowered
    assert "# critical constraints" in lowered
    assert "# content integration rules" in lowered
    assert "# guardrails" in lowered
    assert "# examples" in lowered
    assert "at least 5 words" in lowered
    assert "25 words" not in lowered
    assert "activation was" in lowered
    assert "expand" in lowered
    assert "fluent" in lowered
    assert "map identity" in lowered
    assert "keep the acronym" in lowered or "keep the abbreviation" in lowered
    assert "table_notes" in lowered or "table notes" in lowered


def test_construct_abbreviations_drops_generic_imaging_terms():
    kept = construct_abbreviations(
        {
            "AD": "Alzheimer's disease",
            "fMRI": "functional magnetic resonance imaging",
            "MRI": "magnetic resonance imaging",
            "MNI": "Montreal Neurological Institute",
            "CN": "cognitively normal",
            "PET": "positron emission tomography",
            "EEG": "electroencephalography",
            "BA": "Brodmann area",
            "ROI": "region of interest",
        }
    )
    assert kept == {
        "AD": "Alzheimer's disease",
        "CN": "cognitively normal",
    }


def test_long_subjects_are_kept_without_retry():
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
                            "experimental_effect": "faces > shapes",
                            "effect_type": "contrast",
                            "group_comparison": "",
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


def test_rewrite_temperature_schedule():
    assert rewrite_temperature(0) == 0.1
    assert rewrite_temperature(1) == 0.2
    assert rewrite_temperature(2) == 0.3
    assert rewrite_temperature(3) == 0.3
    assert rewrite_temperature(9) == 0.3


def test_hemisphere_is_region_leakage():
    lexicon = load_anatomy_lexicon(None)
    assert has_region_leakage(
        "Route Learning versus SOP showing activation in the right hemisphere.",
        lexicon,
    )
    assert has_region_leakage(
        "contrast showing activation in the left hemispheres.",
        lexicon,
    )
    assert not has_region_leakage(
        "JRD pointing task with the contrast between JRD and SOP.",
        lexicon,
    )


def test_llm_retries_paper_context_sends_previous_response_and_temps():
    class _EmptyThenTaskClient:
        def __init__(self) -> None:
            self.temps: list[float] = []
            self.payloads: list[dict] = []

        def generate_json(self, *, user_prompt, temperature=0.0, **kwargs):
            payload = json.loads(user_prompt)
            self.temps.append(temperature)
            self.payloads.append(payload)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming and receding.",
                        }
                    ]
                }
            if len([item for item in self.payloads if "paper_context" not in item]) == 1:
                return {"experiments": []}
            return {
                "experiments": [
                    {"task": "auditory looming", "stimuli": "looming sounds"}
                ]
            }

    client = _EmptyThenTaskClient()
    rewriter = LLMRewriter(client=client)
    rewriter.rewrite_paper(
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
                    block_labels=BlockLabels(outer="looming > receding"),
                )
            ],
        )
    )
    paper_payloads = [
        payload for payload in client.payloads if "paper_context" not in payload
    ]
    assert client.temps[0] == rewrite_temperature(0)
    assert client.temps[1] == rewrite_temperature(1)
    assert paper_payloads[1]["previous_response"] == {"experiments": []}
    assert paper_payloads[1]["attempt"] == 1
    assert rewriter.n_task_retries == 1
    assert rewriter.last_call1["experiments"][0]["task"] == "auditory looming"


def test_llm_retries_parse_failure_sends_raw_text_in_previous_response():
    class _ParseFailThenTaskClient:
        last_raw_text = ""
        last_parse_ok = True
        last_parse_error = ""
        last_schema_ok = True

        def __init__(self) -> None:
            self.payloads: list[dict] = []

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            self.payloads.append(payload)
            if "paper_context" in payload:
                self.last_raw_text = '{"blocks":[{"block_id":"default","text":"ok"}]}'
                self.last_parse_ok = True
                self.last_parse_error = ""
                self.last_schema_ok = True
                return {
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming and receding.",
                        }
                    ]
                }
            paper_calls = len(
                [item for item in self.payloads if "paper_context" not in item]
            )
            if paper_calls == 1:
                self.last_raw_text = "Sure, here is {broken"
                self.last_parse_ok = False
                self.last_parse_error = "json_decode"
                self.last_schema_ok = True
                return {}
            self.last_raw_text = '{"experiments":[{"task":"auditory looming"}]}'
            self.last_parse_ok = True
            self.last_parse_error = ""
            self.last_schema_ok = True
            return {
                "experiments": [
                    {"task": "auditory looming", "stimuli": "looming sounds"}
                ]
            }

    client = _ParseFailThenTaskClient()
    rewriter = LLMRewriter(client=client)
    rewriter.rewrite_paper(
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
                    block_labels=BlockLabels(outer="looming > receding"),
                )
            ],
        )
    )
    paper_payloads = [
        payload for payload in client.payloads if "paper_context" not in payload
    ]
    previous = paper_payloads[1]["previous_response"]
    assert previous["parse_ok"] is False
    assert previous["parse_error"] == "json_decode"
    assert previous["raw_text"] == "Sure, here is {broken"
    assert rewriter.n_task_retries == 1
    assert rewriter.last_call1["experiments"][0]["task"] == "auditory looming"


def test_llm_retries_malformed_paper_context_then_fills_task():
    class _MalformedThenTaskClient:
        def __init__(self) -> None:
            self.payloads: list[dict] = []

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            self.payloads.append(payload)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming and receding.",
                        }
                    ]
                }
            paper_calls = len(
                [item for item in self.payloads if "paper_context" not in item]
            )
            if paper_calls == 1:
                return {"experiments": "not-a-list"}
            return {
                "experiments": [
                    {"task": "auditory looming", "stimuli": "looming sounds"}
                ]
            }

    client = _MalformedThenTaskClient()
    rewriter = LLMRewriter(client=client)
    rewriter.rewrite_paper(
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
                    block_labels=BlockLabels(outer="looming > receding"),
                )
            ],
        )
    )
    paper_payloads = [
        payload for payload in client.payloads if "paper_context" not in payload
    ]
    assert rewriter.n_task_retries == 1
    assert paper_payloads[1]["previous_response"] == {"experiments": "not-a-list"}
    assert rewriter.last_call1["experiments"][0]["task"] == "auditory looming"


def test_llm_empty_paper_context_after_three_retries_stays_empty():
    class _AlwaysEmptyClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "default",
                            "text": "Auditory looming with the contrast between looming and receding.",
                        }
                    ]
                }
            return {}

    rewriter = LLMRewriter(client=_AlwaysEmptyClient())
    rewriter.rewrite_paper(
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
                    block_labels=BlockLabels(outer="looming > receding"),
                )
            ],
        )
    )
    assert rewriter.n_task_retries == REWRITE_MAX_RETRIES
    assert rewriter.last_call1["experiments"] == []


def test_llm_keeps_table_text_when_it_names_a_region():
    class _InsulaContrastClient:
        def __init__(self) -> None:
            self.table_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {
                            "task": "resting-state functional connectivity",
                            "stimuli": "",
                        }
                    ]
                }
            self.table_calls += 1
            return {
                "blocks": [
                    {
                        "block_id": "default",
                        "text": (
                            "Resting-state functional connectivity with the "
                            "contrast between outer and inner insula subregions."
                        ),
                    }
                ]
            }

    client = _InsulaContrastClient()
    rewriter = LLMRewriter(client=client)
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=28701932,
            pmcid=1,
            title="Insula subregion connectivity",
            methods_excerpt="Resting-state functional connectivity of insula seeds.",
            blocks=[
                BlockTextBundle(
                    pmid=28701932,
                    pmcid=1,
                    table_id="T1",
                    block_id="default",
                    block_labels=BlockLabels(outer="outer vs inner"),
                    caption="The name and coordinates of insula subregions.",
                )
            ],
        )
    )
    assert rewriter.n_table_name_retries == 1
    assert client.table_calls == 2
    assert "insula" in by_key["T1::default"].text.lower()
    assert "coordinates" not in by_key["T1::default"].text.lower()


def test_llm_does_not_replace_region_named_table_text_with_heuristic():
    class _CortexStimuliClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {
                            "task": "TMS motor mapping",
                            "stimuli": (
                                "transcranial magnetic stimulation of spared "
                                "regions of the left motor cortex"
                            ),
                        }
                    ]
                }
            return {
                "blocks": [
                    {
                        "block_id": "nq_table_fallback",
                        "text": (
                            "TMS motor mapping with transcranial magnetic "
                            "stimulation of spared regions of the left motor cortex."
                        ),
                    }
                ]
            }

    rewriter = LLMRewriter(client=_CortexStimuliClient())
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=22682434,
            pmcid=1,
            title="Cortical stimulation after stroke",
            methods_excerpt="TMS of spared motor cortex.",
            blocks=[
                BlockTextBundle(
                    pmid=22682434,
                    pmcid=1,
                    table_id="T3",
                    block_id="nq_table_fallback",
                    block_labels=BlockLabels(),
                    caption=(
                        "MNI coordinates and T value for the peak location "
                        "in a particular anatomical cluster."
                    ),
                )
            ],
        )
    )
    assert rewriter.n_table_name_retries == 0
    assert "motor cortex" in by_key["T3::nq_table_fallback"].text
    assert "cluster" not in by_key["T3::nq_table_fallback"].text.lower()
    assert rewriter.last_text_origins["T3::nq_table_fallback"] == TEXT_ORIGIN_LLM


def test_llm_keeps_caption_chrome_sentence_and_marks_llm_origin():
    class _ChromeClient:
        def __init__(self) -> None:
            self.table_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {"task": "auditory looming", "stimuli": "looming sounds"}
                    ]
                }
            self.table_calls += 1
            return {
                "blocks": [
                    {
                        "block_id": "default",
                        "text": (
                            "The table displays looming versus receding sounds."
                        ),
                    }
                ]
            }

    client = _ChromeClient()
    rewriter = LLMRewriter(client=client)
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
                    block_labels=BlockLabels(outer="looming > receding"),
                    caption="The table displays looming versus receding.",
                )
            ],
        )
    )
    assert rewriter.n_table_name_retries == 1
    assert client.table_calls == 2
    assert by_key["T1::default"].text.startswith("The table displays")
    assert rewriter.last_relation_mismatches[0]["block_id"] == "default"
    assert rewriter.last_text_origins["T1::default"] == TEXT_ORIGIN_LLM
    ok, reason = quality_ok(by_key["T1::default"], set(), require_task=True)
    assert ok is False
    assert reason == "caption_chrome"


def test_llm_marks_heuristic_empty_when_call2_has_no_sentence():
    class _EmptyTableClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {"task": "auditory looming", "stimuli": "looming sounds"}
                    ]
                }
            return {"blocks": [{"block_id": "default", "text": ""}]}

    rewriter = LLMRewriter(client=_EmptyTableClient())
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
                    block_labels=BlockLabels(outer="looming > receding"),
                )
            ],
        )
    )
    assert rewriter.n_table_name_retries == REWRITE_MAX_RETRIES
    assert "looming" in by_key["T1::default"].text.lower()
    assert (
        rewriter.last_text_origins["T1::default"] == TEXT_ORIGIN_HEURISTIC_EMPTY
    )
    assert by_key["T1::default"].fallback_text


def test_direction_flip_is_kept_and_logged_after_one_retry():
    class _FlippedClient:
        def __init__(self) -> None:
            self.table_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {"task": "creative cognition", "stimuli": ""}
                    ]
                }
            self.table_calls += 1
            return {
                "blocks": [
                    {
                        "block_id": "combo",
                        "text": (
                            "Generation greater than combination in the "
                            "creative cognition task."
                        ),
                    }
                ]
            }

    client = _FlippedClient()
    rewriter = LLMRewriter(client=client)
    by_key = rewriter.rewrite_paper(
        PaperTextBundle(
            pmid=9,
            pmcid=9,
            title="Creative cognition",
            methods_excerpt="Participants generated and combined ideas.",
            blocks=[
                BlockTextBundle(
                    pmid=9,
                    pmcid=9,
                    table_id="T1",
                    block_id="combo",
                    block_labels=BlockLabels(outer="combination > generation"),
                    caption="Combination greater than generation.",
                )
            ],
        )
    )
    stored = by_key["T1::combo"]
    assert client.table_calls == 2
    assert stored.text.startswith("Generation greater than combination")
    assert rewriter.last_text_origins["T1::combo"] == TEXT_ORIGIN_LLM
    assert rewriter.last_fidelity_failures == []
    assert rewriter.last_relation_mismatches[0]["block_id"] == "combo"
    assert rewriter.last_relation_mismatches[0]["reason"] == "direction_flipped"


def test_cached_rewrite_paper_stores_text_origins(tmp_path):
    class _OriginClient:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" not in payload:
                return {
                    "experiments": [
                        {"task": "auditory looming", "stimuli": ""}
                    ]
                }
            return {
                "blocks": [
                    {
                        "block_id": "default",
                        "text": (
                            "Auditory looming with the contrast between "
                            "looming and receding."
                        ),
                    }
                ]
            }

    rewriter = LLMRewriter(client=_OriginClient())
    paper = PaperTextBundle(
        pmid=9,
        pmcid=9,
        title=_TN_TITLE,
        methods_excerpt="Patient TN heard looming sounds.",
        blocks=[
            BlockTextBundle(
                pmid=9,
                pmcid=9,
                table_id="T1",
                block_id="default",
                block_labels=BlockLabels(outer="looming > receding"),
            )
        ],
    )
    fingerprint = rewrite_cache_fingerprint(rewriter_kind="locally", model="")
    cached_rewrite_paper(
        rewriter, paper, cache_dir=tmp_path, fingerprint=fingerprint
    )
    payload = json.loads((tmp_path / "9.json").read_text(encoding="utf-8"))
    assert "text" in payload["blocks"]["T1::default"]
    assert "rewrite_origin" not in payload["blocks"]["T1::default"]
    assert payload["text_origins"]["T1::default"] == TEXT_ORIGIN_LLM
    rewriter.last_text_origins = {}
    _, cache_hit = cached_rewrite_paper(
        rewriter, paper, cache_dir=tmp_path, fingerprint=fingerprint
    )
    assert cache_hit is True
    assert rewriter.last_text_origins["T1::default"] == TEXT_ORIGIN_LLM


def test_rewrite_cache_fingerprint_excludes_retry_reminders():
    # Changing reminders must not bust cache.
    fingerprint_payload = "\n".join(
        [
            _REWRITE_SYSTEM,
            _PAPER_INSTRUCTIONS,
            _TABLE_INSTRUCTIONS,
            "locally",
            "",
        ]
    )
    assert _TASK_RETRY_REMINDER not in fingerprint_payload
    assert _TABLE_TEXT_RETRY_REMINDER not in fingerprint_payload
    assert "_fidelity_reminder" not in fingerprint_payload

