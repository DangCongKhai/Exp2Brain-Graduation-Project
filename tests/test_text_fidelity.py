"""Golden checks for relation records, fidelity, abbreviations, and roles."""

import json

from src.pipeline import build_parser, step_export
from src.schemas import BlockLabels, BlockTextBundle, PaperTextBundle, RelationKind, construct_abbreviations
from src.tables.label_patterns import spaced_condition_contrast
from src.tables.llm_structure import _INSTRUCTIONS
from src.tables.target_role import classify_target_role, partition_by_target_role
from src.text.llm_rewrite import (
    LLMRewriter,
    TEXT_ORIGIN_LITERAL,
    TEXT_ORIGIN_LLM,
    _TABLE_INSTRUCTIONS,
    _abbreviations_found_in_source,
)
from src.text.relation import (
    _TASK_FRAMES,
    _parse_contrast,
    assigned_task_frame,
    build_block_relation,
    literal_relation_sentence,
    relation_fidelity,
    relation_preserved,
    relation_word_constraints,
    required_relation_clause,
)


def test_direction_records_keep_opposite_operators():
    greater = build_block_relation(
        BlockLabels(outer="MAIN EFFECT OF CHOICE CONDITION: ACTIVE > PASSIVE"),
        "Choice condition effects.",
    )
    lesser = build_block_relation(
        BlockLabels(outer="MAIN EFFECT OF CHOICE CONDITION: ACTIVE < PASSIVE"),
        "Choice condition effects.",
    )
    assert greater.relation_kind == RelationKind.DIRECTIONAL_CONTRAST
    assert greater.left == "ACTIVE"
    assert greater.operator == ">"
    assert greater.right == "PASSIVE"
    assert lesser.operator == "<"
    bad = (
        "Balloon Analog Risk Task with the contrast between "
        "active and passive choice conditions."
    )
    assert relation_fidelity(bad, greater)[0]
    assert relation_fidelity(bad, lesser)[0]
    versus = build_block_relation(
        BlockLabels(outer="ACTIVE versus PASSIVE"),
        "",
    )
    assert relation_fidelity(
        "During the task, activation was greater for active than for passive.",
        versus,
    ) == (True, "ok")
    assert relation_fidelity(
        "Balloon Analog Risk Task, active choice greater than passive choice.",
        greater,
    )[0]
    assert relation_fidelity(
        "Balloon Analog Risk Task, active choice less than passive choice.",
        lesser,
    )[0]


def test_association_caption_is_not_a_contrast():
    relation = build_block_relation(
        BlockLabels(),
        "BOLD regions correlating with higher anxiety and catastrophizing scores.",
    )
    assert relation.relation_kind == RelationKind.ASSOCIATION
    assert relation.covariates == ["anxiety", "catastrophizing"]
    bad = (
        "Picture Imagination Task with the contrast between "
        "higher anxiety and catastrophizing scores."
    )
    assert relation_fidelity(bad, relation) == (True, "ok")
    assert relation_fidelity(
        "Picture imagination, BOLD activity associated with anxiety "
        "and catastrophizing scores.",
        relation,
    )[0]


def test_anova_main_effect_stays_distinct_from_pairwise():
    anova = build_block_relation(
        BlockLabels(),
        "3 × 3 ANOVA main effects of group and condition (0-back, 1-back, 2-back).",
    )
    pairwise = build_block_relation(
        BlockLabels(outer="0-back >2-back"),
        "Pairwise condition effects.",
    )
    assert anova.relation_kind == RelationKind.MAIN_EFFECT
    assert anova.factor == "group and condition"
    assert pairwise.relation_kind == RelationKind.DIRECTIONAL_CONTRAST
    assert pairwise.left == "0-back"
    assert pairwise.right == "2-back"
    shared = "Working memory with the contrast between 0-back and 2-back."
    assert relation_fidelity(shared, anova) == (True, "ok")
    assert relation_fidelity(
        "Working memory, main effect of group and condition.",
        anova,
    )[0]


def test_ppi_keeps_the_seed_and_activation_does_not():
    activation = build_block_relation(
        BlockLabels(outer="stop error > stop success"),
        "Activation during stop error compared to stop success.",
    )
    connectivity = build_block_relation(
        BlockLabels(outer="stop error > stop success"),
        "Psychophysiological interaction with the thalamus cluster "
        "during stop error compared to stop success.",
    )
    assert activation.map_kind.value == "activation"
    assert connectivity.map_kind.value == "connectivity"
    assert connectivity.seed == "thalamus"
    shared = "Stop signal task, stop error greater than stop success."
    assert relation_fidelity(shared, activation)[0]
    assert relation_fidelity(shared, connectivity) == (True, "ok")
    assert relation_fidelity(
        "Stop signal task, connectivity was higher for stop errors "
        "than for stop successes.",
        connectivity,
    )[0]


def test_versus_with_greater_wording_is_kept_without_literal_fallback():
    class _Client:
        table_calls = 0

        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                self.table_calls += 1
                assert "relation" in payload["blocks"][0]
                return {
                    "blocks": [
                        {
                            "block_id": "active_passive",
                            "text": (
                                "During the balloon analog risk task, activation "
                                "was greater for active choice than for passive choice."
                            ),
                        }
                    ]
                }
            return {
                "experiments": [
                    {"task": "Balloon Analog Risk Task", "stimuli": ""}
                ],
                "abbreviations": {},
            }

    client = _Client()
    rewriter = LLMRewriter(client=client)
    paper = PaperTextBundle(
        pmid=24904338,
        pmcid=1,
        title="Choice",
        abstract_excerpt="Participants chose.",
        blocks=[
            BlockTextBundle(
                pmid=24904338,
                pmcid=1,
                table_id="T3",
                block_id="active_passive",
                block_labels=BlockLabels(outer="ACTIVE versus PASSIVE"),
                caption="Active versus passive choice.",
            )
        ],
    )
    assigned = rewriter.rewrite_paper(paper)
    stored = assigned["T3::active_passive"]
    assert stored.text.startswith("During the balloon analog risk task")
    assert stored.fallback_text == ""
    assert rewriter.last_fidelity_failures == []
    assert client.table_calls == 2
    assert rewriter.last_relation_mismatches[0]["reason"] == "vs_gained_direction"
    assert rewriter.last_relation_mismatches[0]["block_id"] == "active_passive"
    assert rewriter.last_text_origins["T3::active_passive"] == TEXT_ORIGIN_LLM


def test_repeated_sentences_for_different_relations_are_replaced():
    class _Client:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": block["block_id"],
                            "text": (
                                "Balloon Analog Risk Task with the contrast "
                                "between active and passive choice conditions."
                            ),
                        }
                        for block in payload["blocks"]
                    ]
                }
            return {
                "experiments": [
                    {"task": "Balloon Analog Risk Task", "stimuli": ""}
                ],
                "abbreviations": {},
            }

    paper = PaperTextBundle(
        pmid=24904338,
        pmcid=1,
        title="Choice",
        blocks=[
            BlockTextBundle(
                pmid=24904338,
                pmcid=1,
                table_id="T3",
                block_id="greater",
                block_labels=BlockLabels(outer="ACTIVE > PASSIVE"),
            ),
            BlockTextBundle(
                pmid=24904338,
                pmcid=1,
                table_id="T4",
                block_id="lesser",
                block_labels=BlockLabels(outer="ACTIVE < PASSIVE"),
            ),
        ],
    )
    assigned = LLMRewriter(client=_Client()).rewrite_paper(paper)
    assert assigned["T3::greater"].text == assigned["T4::lesser"].text
    assert relation_fidelity(
        assigned["T3::greater"].fallback_text,
        build_block_relation(BlockLabels(outer="ACTIVE > PASSIVE"), ""),
    )[0]
    assert relation_fidelity(
        assigned["T4::lesser"].fallback_text,
        build_block_relation(BlockLabels(outer="ACTIVE < PASSIVE"), ""),
    )[0]
    assert assigned["T3::greater"].fallback_text != assigned["T4::lesser"].fallback_text


def test_call1_abbreviations_keep_only_words_present_in_the_source():
    abstract = (
        "We enrolled 29 male patients with major depressive disorder (MDDm) "
        "and female patients with major depressive disorder (MDDf)."
    )
    rejected = _abbreviations_found_in_source(
        {
            "MDDm": "melancholic depression",
            "HCm": "healthy controls male",
        },
        abstract,
    )
    assert rejected == {}
    accepted = _abbreviations_found_in_source(
        {"MDDm": "male patients with major depressive disorder"},
        abstract,
    )
    assert accepted["MDDm"] == "male patients with major depressive disorder"
    relation = build_block_relation(BlockLabels(outer="MDDm > HCm"), "")
    invented = "Resting state, melancholic depression greater than healthy controls."
    assert relation_fidelity(
        invented,
        relation,
        abbreviations=accepted,
        label_text="MDDm > HCm",
    ) == (True, "ok")
    kept = (
        "Resting state, male patients with major depressive disorder "
        "greater than HCm."
    )
    assert relation_fidelity(
        kept, relation, abbreviations=accepted, label_text="MDDm > HCm"
    )[0]
    title_case = build_block_relation(
        BlockLabels(outer="Interoception > Exteroception"), ""
    )
    assert relation_fidelity(
        "Interoceptive sensations were greater than exteroceptive sensations.",
        title_case,
        abbreviations={
            "Interoception": "not in the paper",
            "Exteroception": "also absent",
        },
        label_text="Interoception > Exteroception",
    ) == (True, "ok")


def test_contrast_sides_drop_hemisphere_glue_and_p_values():
    hemisphere = build_block_relation(
        BlockLabels(outer="action > control RH"), ""
    )
    assert hemisphere.left == "action"
    assert hemisphere.right == "control"
    glued = build_block_relation(
        BlockLabels(outer="Action main effectaction > control"), ""
    )
    assert glued.left == "action"
    assert glued.right == "control"
    effect = build_block_relation(
        BlockLabels(),
        "main effect of group, p < 0.05",
    )
    assert effect.factor == "group"
    sentence = literal_relation_sentence("n-back", effect)
    assert relation_fidelity(sentence, effect)[0]
    assert "p <" not in sentence


def test_expanded_acronym_satisfies_the_contrast_side():
    relation = build_block_relation(BlockLabels(outer="HC > CD"), "")
    sentence = (
        "During structural brain imaging, grey matter volume was greater "
        "in healthy controls than in the female conduct disorder group."
    )
    abbreviations = {
        "HC": "healthy control",
        "CD": "conduct disorder",
    }
    assert relation_fidelity(
        sentence,
        relation,
        abbreviations=abbreviations,
        label_text="HC > CD",
    ) == (True, "ok")


def test_fidelity_does_not_require_abbreviations_in_the_sentence():
    relation = build_block_relation(BlockLabels(outer="ASD > TD"), "")
    sentence = (
        "During the social task, activation was greater for autism spectrum "
        "disorder than for typical development."
    )
    ok, reason = relation_fidelity(
        sentence,
        relation,
        abbreviations={
            "ASD": "autism spectrum disorder",
            "TD": "typical development",
        },
        label_text="ASD > TD",
    )
    assert ok, reason
    assert "asd" not in sentence.lower()
    without_expansion = (
        "During the social task, activation was greater for the clinical "
        "group than for the comparison group."
    )
    assert relation_fidelity(
        without_expansion,
        relation,
        abbreviations={
            "ASD": "autism spectrum disorder",
            "TD": "typical development",
        },
        label_text="ASD > TD",
    ) == (True, "ok")


def test_versus_written_as_greater_still_fails():
    relation = build_block_relation(
        BlockLabels(),
        "Summary of group activation contrasts of interictal migraine vs. control within the NCF.",
    )
    assert relation.operator == "vs"
    assert relation.left == "interictal migraine"
    assert relation.right == "control"
    sentence = (
        "During thermal stimulation, activation was greater for "
        "interictal migraine than for control within the NCF."
    )
    ok, reason = relation_fidelity(sentence, relation)
    assert ok
    assert reason == "ok"


def test_condition_names_may_contain_direction_words():
    relation = build_block_relation(
        BlockLabels(outer="Verbal versus baseline"),
        "",
    )
    assert relation.operator == "vs"
    sentence = (
        "For the lower-limb movement with manual facilitation task, "
        "activation was compared between verbal processing and baseline "
        "conditions."
    )
    assert relation_fidelity(sentence, relation) == (True, "ok")
    real_claim = (
        "During resting-state functional MRI, functional connectivity was "
        "lower in the patient group versus controls."
    )
    assert relation_fidelity(
        real_claim,
        build_block_relation(BlockLabels(outer="patient versus controls"), ""),
    ) == (True, "ok")


def test_directional_noise_and_type_words_are_enough():
    persistence = build_block_relation(
        BlockLabels(outer="Low > High PS"),
        "",
    )
    assert relation_fidelity(
        "Activation differed between low persistence and high persistence.",
        persistence,
    )[0]
    main_effect = build_block_relation(
        BlockLabels(),
        "Main effect of group (uncorr).",
    )
    assert main_effect.relation_kind == RelationKind.MAIN_EFFECT
    assert relation_fidelity(
        "There was a main effect of group.",
        main_effect,
    )[0]
    association = build_block_relation(
        BlockLabels(),
        "Correlation with CIAS.",
    )
    assert relation_fidelity(
        "BOLD was associated with the internet addiction score.",
        association,
        abbreviations={"CIAS": "internet addiction score"},
        label_text="CIAS",
    )[0]
    connectivity = build_block_relation(
        BlockLabels(outer="task > rest"),
        "PPI with the threshold-free cluster.",
    )
    assert relation_fidelity(
        "Connectivity was higher during the task than at rest.",
        connectivity,
    )[0]


def test_fallback_sentence_keeps_the_relation_and_can_end_with_the_task():
    greater = build_block_relation(
        BlockLabels(outer="active choice > passive choice"), ""
    )
    lesser = build_block_relation(
        BlockLabels(outer="active choice < passive choice"), ""
    )
    versus = build_block_relation(
        BlockLabels(outer="condition A versus condition B"), ""
    )
    connectivity = build_block_relation(
        BlockLabels(outer="stop error > stop success"),
        "Psychophysiological interaction with the thalamus cluster.",
    )
    for relation in (greater, lesser, versus, connectivity):
        sentence = literal_relation_sentence("stop signal task", relation)
        assert relation_fidelity(sentence, relation)[0]
    versus_sentence = literal_relation_sentence("stop signal task", versus)
    assert "greater" not in versus_sentence.lower()
    assert "less" not in versus_sentence.lower()
    connectivity_sentence = literal_relation_sentence(
        "stop signal task", connectivity
    )
    assert "activation" not in connectivity_sentence.lower()
    placeholder = literal_relation_sentence("", greater)
    assert (
        placeholder.startswith("In the experiment")
        or placeholder.endswith("in the experiment.")
    )
    assert "During The experiment" not in placeholder
    colliding = literal_relation_sentence("passive choice task", greater)
    assert colliding.lower().endswith("passive choice task.")
    assert not colliding.startswith("In the")


def test_relation_word_constraints_are_cues_not_canned_clauses():
    greater = build_block_relation(BlockLabels(outer="Error > correct"), "")
    versus = build_block_relation(
        BlockLabels(outer="ACTIVE versus PASSIVE"), ""
    )
    main_effect = build_block_relation(
        BlockLabels(outer="Main effect of group"), ""
    )
    connectivity = build_block_relation(
        BlockLabels(outer="stop error versus stop success"),
        "Psychophysiological interaction with the thalamus.",
    )
    greater_include, greater_forbid = relation_word_constraints(greater)
    versus_include, versus_forbid = relation_word_constraints(versus)
    main_include, _main_forbid = relation_word_constraints(main_effect)
    connectivity_include, connectivity_forbid = relation_word_constraints(
        connectivity
    )
    assert greater_include == []
    assert versus_include == [["versus", "vs", "compared"]]
    assert versus_forbid == []
    assert greater_forbid == []
    assert main_include == [["main effect"]]
    assert ["connectivity", "PPI", "psychophysiological"] in connectivity_include
    assert ["versus", "vs", "compared"] in connectivity_include
    assert connectivity_forbid == []


def test_required_relation_clause_keeps_versus_out_of_direction_words():
    greater = build_block_relation(
        BlockLabels(outer="Error > correct"), ""
    )
    versus = build_block_relation(
        BlockLabels(outer="ACTIVE versus PASSIVE"), ""
    )
    main_effect = build_block_relation(
        BlockLabels(outer="Main effect of group"), ""
    )
    greater_clause = required_relation_clause(greater)
    versus_clause = required_relation_clause(versus)
    main_clause = required_relation_clause(main_effect)
    assert "greater" in greater_clause or "higher" in greater_clause
    assert "greater" not in versus_clause
    assert "higher" not in versus_clause
    assert "less" not in versus_clause
    assert "lower" not in versus_clause
    assert "versus" in versus_clause or "compared between" in versus_clause
    assert "main effect" in main_clause
    assert required_relation_clause(versus) == versus_clause


def test_fallback_uses_the_task_named_in_the_model_sentence():
    class _Client:
        def generate_json(self, *, user_prompt, **kwargs):
            payload = json.loads(user_prompt)
            if "paper_context" in payload:
                return {
                    "blocks": [
                        {
                            "block_id": "active_passive",
                            "text": (
                                "During the stop signal task, activation was "
                                "greater for active than for passive."
                            ),
                        }
                    ]
                }
            return {
                "experiments": [
                    {"task": "stop signal task", "stimuli": "arrows"},
                    {"task": "balloon analog risk task", "stimuli": ""},
                ],
                "abbreviations": {},
            }

    paper = PaperTextBundle(
        pmid=1,
        pmcid=1,
        title="Choice",
        blocks=[
            BlockTextBundle(
                pmid=1,
                pmcid=1,
                table_id="T3",
                block_id="active_passive",
                block_labels=BlockLabels(outer="ACTIVE versus PASSIVE"),
            )
        ],
    )
    assigned = LLMRewriter(client=_Client()).rewrite_paper(paper)
    sentence = assigned["T3::active_passive"].text
    assert sentence.startswith("During the stop signal task")
    assert assigned["T3::active_passive"].fallback_text == ""
    assert "stop signal task" in sentence.lower()


def test_join_uses_fallback_text_when_the_rewrite_failed(tmp_path):
    import numpy as np

    from src.training.datamodule import join_blocks_to_maps

    maps_root = tmp_path / "maps"
    npy_path = maps_root / "1" / "t1__block_a.npy"
    npy_path.parent.mkdir(parents=True)
    np.save(npy_path, np.ones((2, 2, 2), dtype=np.float32))
    joined = join_blocks_to_maps(
        [
            {
                "pmid": 1,
                "table_id": "t1",
                "block_id": "block_a",
                "split": "train",
                "text": (
                    "Balloon Analog Risk Task with the contrast "
                    "between active and passive."
                ),
                "fallback_text": (
                    "During the balloon analog risk task, activation was "
                    "greater for active than for passive."
                ),
            }
        ],
        [
            {
                "pmid": 1,
                "table_id": "t1",
                "block_id": "block_a",
                "npy_path": "1/t1__block_a.npy",
                "n_peaks_in_grid": 1,
            }
        ],
        maps_root,
        split="train",
    )
    assert joined[0]["text"].startswith("During the balloon analog risk task")


def test_generic_imaging_abbreviations_are_not_kept():
    kept = construct_abbreviations(
        {
            "MDDm": "major depressive disorder",
            "fMRI": "functional magnetic resonance imaging",
            "PET": "positron emission tomography",
            "EEG": "electroencephalography",
            "BA": "Brodmann area",
            "ROI": "region of interest",
        }
    )
    assert kept == {"MDDm": "major depressive disorder"}


def test_target_role_separates_roi_catalogs_and_optodes_from_peaks():
    assert (
        classify_target_role(
            "List of coordinations of ROIs.",
            "Dosenbach atlas and AAL community numbers.",
            {},
        )
        == "roi_catalog"
    )
    assert (
        classify_target_role(
            "Coordinates of the individual 5-mm3 clusters defined as seeds.",
            "",
            {},
        )
        == "roi_catalog"
    )
    assert (
        classify_target_role(
            "MNI coordinates refer to the peak activated voxels.",
            "",
            {"outer": "Fasted > Fed"},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Source and detector pairs and the center point of each optode pair.",
            "",
            {},
        )
        == "instrument_geometry"
    )
    peaks, nonpeaks = partition_by_target_role(
        [
            {"caption": "List of coordinations of ROIs.", "block_labels": {}},
            {
                "caption": "peak activated voxels",
                "block_labels": {"outer": "Fasted > Fed"},
            },
        ]
    )
    assert len(peaks) == 1
    assert nonpeaks[0]["target_role"] == "roi_catalog"


def test_roi_mention_in_notes_does_not_discard_activation_peaks():
    assert (
        classify_target_role(
            "Results of the analysis regressing activation for reading aloud "
            "relative to fixation.",
            "Effects are reported within the regions of interest listed in Table 2.",
            {},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "The effect of second language vocabulary knowledge on reading activation.",
            "Region of interest analysis. Z scores greater than 3.0 are significant.",
            {"outer": "Over groups", "inner": "First language reading: all"},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Brain areas showing greater activation for the critical condition "
            "compared to the visual symbol baseline condition.",
            "A priori regions of interest are marked in bold face.",
            {},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Talairach coordinates (peak voxel) of the areas significantly "
            "connected to the seed.",
            "The regions chosen as seeds are represented in bold.",
            {"inner": "L_M1 Motor"},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Coordinates of the individual 5-mm3 clusters defined by Cauda "
            "et al. (2011), grouped into the anterior insula seed.",
            "",
            {},
        )
        == "roi_catalog"
    )


def test_result_wording_keeps_peaks_that_also_name_a_seed_or_atlas():
    assert (
        classify_target_role(
            "List of clusters showing a significant association between a "
            "behavioural performance and functional connectivity at rest for "
            "each seed for Group A.",
            "",
            {"inner": "HF - ∗"},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Local maxima of clusters of significant change in GM volume in "
            "the patient group compared to controls. The center of mass of "
            "each ROI is shown in bold.",
            "",
            {},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Functional MRI activation coordinates in MNI space and AAL label.",
            "",
            {},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "List of brain regions showing significantly reduced functional "
            "connectivity with a given seed region.",
            "",
            {},
        )
        == "activation_peak"
    )
    assert (
        classify_target_role(
            "Anatomical locations and MNI coordinates of the centers of mass "
            "of clusters used as stimulus category functional ROIs.",
            "",
            {},
        )
        == "roi_catalog"
    )
    assert (
        classify_target_role(
            "List of seed regions used during the resting state connectivity "
            "analysis.",
            "",
            {},
        )
        == "roi_catalog"
    )


def test_pvalue_does_not_replace_the_contrast_operator():
    assert _parse_contrast(
        "stop error > stop success (p < 0.001, uncorrected)"
    ) == ("stop error", ">", "stop success")


def test_spaced_hyphen_is_minus_and_glued_compounds_are_not():
    cells = [
        (
            "ExpectEarlyGetLate - ExpectEarlyGetEarly (Unexpected Late)",
            "Unexpected Late",
        ),
        (
            "ExpectEitherGetLate - ExpectEitherGetEarly (Neutral Late)",
            "Neutral Late",
        ),
        (
            "ExpectLateGetLate - ExpectLateGetEarly (Expected Late)",
            "Expected Late",
        ),
        (
            "ExpectLateGetEarly - ExpectLateGetLate (Unexpected Early)",
            "Unexpected Early",
        ),
        (
            "ExpectEitherGetEarly - ExpectEitherGetLate(Neutral Early)",
            "Neutral Early",
        ),
        (
            "ExpectEarlyGetEarly - ExpectEarlyGetLate (Expected Early)",
            "Expected Early",
        ),
    ]
    for cell, alias in cells:
        parsed = spaced_condition_contrast(cell)
        assert parsed is not None
        assert parsed[2] == alias
        relation = build_block_relation(BlockLabels(outer=cell), "")
        assert relation.operator == "minus"
        assert relation.left == parsed[0]
        assert relation.right == parsed[1]
    assert spaced_condition_contrast("pre-SMA") is None
    assert spaced_condition_contrast("sub-gyral") is None
    assert spaced_condition_contrast("extra-nuclear") is None
    assert (
        spaced_condition_contrast(
            "Low Imageability - NW > High Imageability - NW"
        )
        is None
    )
    assert "spaced hyphen" in _INSTRUCTIONS
    assert "pre-SMA" in _INSTRUCTIONS


def test_table_prompt_states_the_relation_record():
    lowered = _TABLE_INSTRUCTIONS.lower()
    assert "must_include" in lowered
    assert "versus" in lowered
    assert "at least 5 words" in lowered
    assert "do not change the frame" in lowered
    assert "associated with" in lowered
    assert "contrast between active and passive" in lowered


def test_relation_preserved_keeps_direction_and_relation_kind():
    greater = build_block_relation(
        BlockLabels(outer="combination > generation"), ""
    )
    assert relation_preserved(
        "Generation lower than combination in the creative cognition task.",
        greater,
    ) == (True, "ok")
    assert relation_preserved(
        "Generation greater than combination in the creative cognition task.",
        greater,
    ) == (False, "direction_flipped")
    versus = build_block_relation(BlockLabels(outer="faces versus houses"), "")
    assert relation_preserved(
        "Faces greater than houses in the localizer task.",
        versus,
    ) == (False, "vs_gained_direction")
    named = build_block_relation(
        BlockLabels(outer="less well-learned > well-learned"), ""
    )
    assert relation_preserved(
        "Less well-learned greater than well-learned in the memory task.",
        named,
    ) == (True, "ok")
    main_effect = build_block_relation(
        BlockLabels(outer="Main effect of group"), ""
    )
    assert relation_preserved(
        "Patients greater than controls during inhibition.",
        main_effect,
    ) == (False, "main_effect")
    connectivity = build_block_relation(
        BlockLabels(outer="threat > neutral"),
        "Psychophysiological interaction with the amygdala cluster.",
    )
    assert relation_preserved(
        "Higher activation for threat than neutral trials in the emotion task.",
        connectivity,
    )[0] is False
    failed, reason = relation_preserved(
        "Connectivity higher for threat than neutral trials in the emotion task.",
        connectivity,
    )
    assert failed is False
    assert reason == "seed"


def test_assigned_task_frames_are_clause_first_or_one_task_first_shape():
    frames = [assigned_task_frame("table-7", index) for index in range(3)]
    assert len(set(frames)) == 3
    assert set(frames) <= set(_TASK_FRAMES)
    assert all(frame in _TASK_FRAMES for frame in frames)


def test_export_sends_nonpeak_tables_to_the_audit_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.pipeline.random.Random.shuffle", lambda self, sequence: None
    )
    processed = tmp_path / "data" / "v4_short_query" / "processed"
    processed.mkdir(parents=True)
    records = [
        {
            "pmid": 26790868,
            "pmcid": 1,
            "table_id": "t2",
            "block_id": "fasted_fed",
            "table_mode": "single_map",
            "block_labels": {"outer": "Fasted > Fed"},
            "coordinates": [[1, 2, 3]],
            "n_coordinates": 1,
            "coordinate_space": "MNI",
            "caption": "MNI coordinates refer to the peak activated voxels.",
            "table_notes": "",
            "validation_status": "exact_match",
            "text": "Fasting, fasted greater than fed.",
            "text_structured": {"text": "Fasting, fasted greater than fed."},
            "text_sources": {},
        },
        {
            "pmid": 25566037,
            "pmcid": 2,
            "table_id": "T1",
            "block_id": "default",
            "table_mode": "single_map",
            "block_labels": {},
            "coordinates": [[6, 64, 3]],
            "n_coordinates": 1,
            "coordinate_space": "MNI",
            "caption": "List of coordinations of ROIs.",
            "table_notes": "Dosenbach atlas.",
            "validation_status": "exact_match",
            "text": "Networks.",
            "text_structured": {},
            "text_sources": {},
        },
    ]
    (processed / "blocks_with_text.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    args = build_parser().parse_args(
        ["--step", "export", "--repo-root", str(tmp_path)]
    )
    step_export(args)
    exported = [
        json.loads(line)
        for line in (processed / "experiment_blocks.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    audit = [
        json.loads(line)
        for line in (processed / "nonpeak_coordinate_tables.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [row["pmid"] for row in exported] == [26790868]
    assert exported[0]["target_role"] == "activation_peak"
    assert [row["pmid"] for row in audit] == [25566037]
    assert audit[0]["target_role"] == "roi_catalog"
