"""Chrome(Non-contrast banners) vs contrast banner labels for parse-time leaf identity."""

from src.tables.chrome import (
    BannerKind,
    classify_banner_label,
    is_chrome_label,
    resolve_comparison_cell_label,
    resolve_leaf_label,
)


def test_operator_labels_are_contrasts():
    assert classify_banner_label("CPH<PPH") == BannerKind.CONTRAST
    assert classify_banner_label("faces > shapes") == BannerKind.CONTRAST
    assert classify_banner_label("Year 5 vs. baseline") == BannerKind.CONTRAST
    assert classify_banner_label(
        "Regions responding more to faces than to objects"
    ) == BannerKind.CONTRAST
    assert classify_banner_label(
        "Inconsistent patients(task>SMC)>consistent controls(task>SMC)"
    ) == BannerKind.CONTRAST
    assert not is_chrome_label("CPH<PPH")


def test_anatomy_and_region_abbreviations_are_chrome():
    assert classify_banner_label("Inferior Parietal Lobule (IL)") == BannerKind.ANATOMY
    assert classify_banner_label("Peri-central gyrus") == BannerKind.ANATOMY
    assert classify_banner_label("FRONTAL LOBE") == BannerKind.ANATOMY
    assert classify_banner_label("SMA") == BannerKind.ANATOMY
    assert classify_banner_label("SII") == BannerKind.ANATOMY
    assert is_chrome_label("SMA")


def test_hemisphere_banners_are_chrome():
    assert classify_banner_label("LEFT HEMISPHERE") == BannerKind.HEMISPHERE
    assert classify_banner_label("right hemisphere") == BannerKind.HEMISPHERE
    assert is_chrome_label("LEFT HEMISPHERE")


def test_positive_negative_correlation_is_kept_as_leaf():
    assert classify_banner_label("Positive correlations") == BannerKind.SIGN_TAIL
    assert classify_banner_label("Negative correlations") == BannerKind.SIGN_TAIL
    assert classify_banner_label(
        "Positive correlations with age"
    ) == BannerKind.SIGN_TAIL
    assert classify_banner_label(
        "Negative activations in the frontal lobe"
    ) == BannerKind.SIGN_TAIL
    assert resolve_leaf_label("Positive correlations") is None
    assert resolve_leaf_label("Negative activations in the frontal lobe") is None


def test_sign_tail_does_not_override_contrast_operator():
    assert classify_banner_label(
        "Happy > Sad, positive activations"
    ) == BannerKind.CONTRAST


def test_sign_tail_ignores_reversed_positive_affect():
    assert classify_banner_label(
        "correlation with positive affect"
    ) != BannerKind.SIGN_TAIL


def test_lettered_pointers_are_chrome():
    assert classify_banner_label("a.") == BannerKind.LETTERED
    assert classify_banner_label("b.") == BannerKind.LETTERED
    assert is_chrome_label("a.")


def test_stats_only_operators_are_not_contrasts():
    kind = classify_banner_label("Group HC, p < 10-6, k > 2, df = 3,727")
    assert kind != BannerKind.CONTRAST
    assert kind == BannerKind.OTHER


def test_named_analysis_without_operator_is_kept():
    assert classify_banner_label("Successful memory formation") == BannerKind.OTHER
    assert classify_banner_label("Main effect of BLOCK") == BannerKind.OTHER
    assert not is_chrome_label("Successful memory formation")
    assert resolve_leaf_label("Main effect of BLOCK") == "Main effect of BLOCK"
    assert resolve_leaf_label("Main effect of ownership") == "Main effect of ownership"
    assert resolve_leaf_label("Successful memory formation") is None


def test_anatomy_word_with_contrast_operator_is_still_a_contrast():
    assert classify_banner_label("frontal vs occipital") == BannerKind.CONTRAST
    assert classify_banner_label("temporal > rest") == BannerKind.CONTRAST


def test_resolve_leaf_label_keeps_only_allowlisted_contrasts():
    assert resolve_leaf_label("SMA") is None
    assert resolve_leaf_label("LEFT HEMISPHERE") is None
    assert resolve_leaf_label("SR > HC") == "SR > HC"
    assert resolve_leaf_label("AD vs CN") == "AD vs CN"
    assert resolve_leaf_label("107") is None
    assert resolve_leaf_label("4.70***") is None
    assert resolve_leaf_label(">7.80***") is None
    assert resolve_leaf_label("Pallidum") is None
    assert resolve_leaf_label("MIDLINE") is None
    assert resolve_leaf_label("t(176) = 5.92, p < 0.0001") is None
    assert resolve_leaf_label("Successful memory formation") is None
    assert resolve_leaf_label("HS>0") is None
    caption = (
        "(a) Positive regression between hormones and BOLD. "
        "(b) Negative regression between age and BOLD."
    )
    resolved = resolve_leaf_label("a.", caption)
    assert resolved is not None
    assert "hormone" in resolved.lower()


def test_resolve_comparison_cell_label_keeps_named_conditions():
    """Contrast-column cells may be a single condition (Training), not only A vs B."""
    assert resolve_comparison_cell_label("Training") == "Training"
    assert resolve_comparison_cell_label("Training vs Control") == "Training vs Control"
    assert resolve_comparison_cell_label("Contrast") is None
    assert resolve_comparison_cell_label("SMA") is None
    assert resolve_comparison_cell_label("LEFT HEMISPHERE") is None
    assert resolve_comparison_cell_label("R fusiform gyrusa") is None


def test_cluster_index_is_chrome():
    assert classify_banner_label("Cluster 1") == BannerKind.CLUSTER
    assert is_chrome_label("Cluster 1")


def test_statistic_cells_are_not_map_labels():
    for text in ("Inf \u204e\u204e", "3.6; 91", "(ns)", "-4.21", "p < 0.001"):
        assert classify_banner_label(text) == BannerKind.STATISTIC
        assert resolve_comparison_cell_label(text) is None
        assert is_chrome_label(text)
    assert classify_banner_label("Year 5 vs. baseline") == BannerKind.CONTRAST
    assert classify_banner_label("SMA") == BannerKind.ANATOMY
