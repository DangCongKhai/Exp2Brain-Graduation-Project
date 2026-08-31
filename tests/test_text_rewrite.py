"""Structured experiment-text rewrite and flattening."""

import json

from src.ai.base import TokenUsage, UsageMeter
from src.schemas import (
    BlockLabels,
    BlockTextBundle,
    EffectType,
    PaperRewriteLLMResponse,
    PaperTextBundle,
    TextStructured,
    join_rewrite_text,
)
from src.text.llm_rewrite import (
    HeuristicRewriter,
    LLMRewriter,
    clean_contrast_caption,
    flatten_text,
    get_rewriter,
    reject_title_as_task,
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
        return {
            "task": "Certainty ratings after perceptual decisions",
            "subjects": "healthy adults",
            "stimuli": "color and motion displays",
            "modalities": ["fMRI"],
            "blocks": [
                {
                    "table_id": "T2",
                    "block_id": "default",
                    "experimental_effect": "correlation with certainty in color trials",
                    "group_comparison": "",
                },
                {
                    "table_id": "T3",
                    "block_id": "default",
                    "experimental_effect": "correlation with certainty in motion trials",
                    "group_comparison": "",
                },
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
        def generate_json(self, **kwargs):
            return {
                "task": "looming-receding",
                "subjects": [
                    "Patient TN (cortically blind)",
                    "Control participants",
                ],
                "stimuli": [
                    "Flickering circles (20 Hz)",
                    "Static circles",
                ],
                "modalities": ["fMRI"],
                "blocks": [
                    {
                        "table_id": "T1",
                        "block_id": "default",
                        "experimental_effect": "looming > receding",
                        "effect_type": "contrast",
                        "group_comparison": "",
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
            captured["payload"] = json.loads(user_prompt)
            captured["response_format"] = kwargs.get("response_format")
            return {
                "task": "auditory looming",
                "subjects": "Patient TN",
                "stimuli": "looming and receding sounds",
                "modalities": ["fMRI"],
                "blocks": [
                    {
                        "table_id": "T1",
                        "block_id": "default",
                        "experimental_effect": "looming > receding",
                        "effect_type": "contrast",
                        "group_comparison": "",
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
    assert captured["payload"]["article_title"] == _TN_TITLE
    assert captured["payload"]["methods_excerpt"]
    assert captured["response_format"] is PaperRewriteLLMResponse
    instructions = captured["payload"]["instructions"]
    assert "Set effect_type yourself from the block labels and caption" in instructions
    assert "parametric modulator" in instructions


def test_llm_keeps_model_effect_type_when_label_looks_like_contrast():
    class _TypedClient:
        def generate_json(self, **kwargs):
            return {
                "task": "faces vs shapes",
                "subjects": "healthy adults",
                "stimuli": "face and shape blocks",
                "modalities": ["fMRI"],
                "blocks": [
                    {
                        "table_id": "T1",
                        "block_id": "faces",
                        "experimental_effect": "faces > shapes",
                        "effect_type": "interaction",
                        "group_comparison": "",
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
        def generate_json(self, **kwargs):
            return {
                "task": "faces vs shapes",
                "subjects": "healthy adults",
                "stimuli": "face and shape blocks",
                "modalities": ["fMRI"],
                "blocks": [
                    {
                        "table_id": "T1",
                        "block_id": "faces",
                        "experimental_effect": "faces > shapes",
                        "group_comparison": "",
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

        def generate_json(self, **kwargs):
            return {
                "task": _TN_TITLE,
                "subjects": "",
                "stimuli": "",
                "modalities": ["fMRI"],
                "blocks": [
                    {
                        "table_id": "T1",
                        "block_id": "default",
                        "experimental_effect": "looming > receding",
                        "group_comparison": "",
                    }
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
    assert meter.job("rewrite")["n_calls"] == 1
    assert meter.job("rewrite")["prompt_tokens"] == 4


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
