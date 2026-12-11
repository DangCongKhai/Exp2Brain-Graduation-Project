"""Coordinate-space detection from caption/notes, then LLM fallback."""

from lxml import etree

from src.ai.base import TokenUsage, UsageMeter
from src.pipeline import _resolve_provider, build_parser
from src.schemas import ValidationStatus
from src.tables.coords import detect_coordinate_space, reported_coordinate_space
from src.tables.llm_coord_space import (
    extract_coordinate_space,
    load_pubget_coordinate_spaces,
    normalize_coordinate_space,
    resolve_coordinate_space,
)
from src.tables.parse_blocks import parse_table_element


_XYZ_TABLE = """
<table>
  <thead><tr><th>Region</th><th>x</th><th>y</th><th>z</th></tr></thead>
  <tbody>
    <tr><td>insula</td><td>32</td><td>10</td><td>-8</td></tr>
  </tbody>
</table>
"""


class _CoordSpaceClient:
    model = "test-model"
    last_usage = TokenUsage(
        prompt_tokens=2, completion_tokens=1, total_tokens=3, n_calls=1, model="test-model"
    )

    def __init__(self, space: str = "Talairach") -> None:
        self.space = space
        self.n_calls = 0
        self.prompts: list[str] = []

    def generate_json(self, *, system_prompt, user_prompt, **kwargs):
        self.n_calls += 1
        self.prompts.append(user_prompt)
        return {"coordinate_space": self.space}


def test_detect_coordinate_space_from_notes_and_caption():
    assert (
        detect_coordinate_space(
            "Peak activations",
            "Coordinates are reported in MNI space.",
        )
        == "MNI"
    )
    assert (
        detect_coordinate_space("Peaks in Talairach coordinates.", "")
        == "Talairach"
    )
    assert detect_coordinate_space("Peak activations", "") == "unknown"


def test_detect_coordinate_space_both_spaces_is_unknown():
    assert (
        detect_coordinate_space(
            "Coordinates were transformed from MNI to Talairach space."
        )
        == "unknown"
    )
    assert (
        detect_coordinate_space(
            "Talairach coordinates after conversion from MNI152."
        )
        == "unknown"
    )


def test_reported_space_talairach_after_mni_overrides_both_names():
    note = (
        "Coordinates are Talairach after transforming from MNI."
    )
    assert detect_coordinate_space(note) == "unknown"
    assert reported_coordinate_space(note) == "Talairach"
    assert (
        reported_coordinate_space(
            "Talairach coordinates after conversion from MNI152."
        )
        == "Talairach"
    )
    assert (
        reported_coordinate_space(
            "Peaks were transformed from Talairach into MNI space."
        )
        == "MNI"
    )
    assert (
        reported_coordinate_space(
            "Images were normalized to MNI space."
        )
        == ""
    )


def test_parse_reads_coordinate_space_from_table_notes():
    parsed = parse_table_element(
        etree.fromstring(_XYZ_TABLE),
        table_id="t1",
        caption="Peak activations",
        table_notes="Coordinates are in MNI space.",
    )
    assert parsed.coordinate_space == "MNI"


def test_parse_reads_talairach_from_caption_when_headers_are_bare_xyz():
    parsed = parse_table_element(
        etree.fromstring(_XYZ_TABLE),
        table_id="t1",
        caption="Peaks reported in Talairach space.",
        table_notes="",
    )
    assert parsed.coordinate_space == "Talairach"


def test_resolve_skips_llm_when_regex_finds_space():
    client = _CoordSpaceClient("Talairach")
    space = resolve_coordinate_space(
        caption="Peak activations",
        table_notes="All peaks in MNI coordinates.",
        table_label=None,
        headers=["Region", "x", "y", "z"],
        client=client,
    )
    assert space == "MNI"
    assert client.n_calls == 0


def test_coord_space_cache_roundtrip(tmp_path):
    from src.tables.llm_coord_space import (
        coord_space_cache_fingerprint,
        load_coord_space_cache,
        save_coord_space_cache,
    )

    fingerprint = coord_space_cache_fingerprint(model="test-model")
    path = tmp_path / "coord_space.json"
    save_coord_space_cache(
        path,
        fingerprint=fingerprint,
        model="test-model",
        tables={"25379450": "MNI"},
    )
    loaded = load_coord_space_cache(path, fingerprint=fingerprint)
    assert loaded.tables == {"25379450": "MNI"}
    stale = load_coord_space_cache(path, fingerprint="other")
    assert stale.tables == {}


def test_coord_space_provider_flag_is_independent_of_llm_provider():
    args = build_parser().parse_args(
        [
            "--step",
            "parse",
            "--llm-coord-space",
            "--coord-space-provider",
            "locally",
            "--llm-provider",
            "gemini",
        ]
    )
    assert args.llm_coord_space is True
    assert args.coord_space_provider == "locally"
    assert args.llm_provider == "gemini"
    default = build_parser().parse_args(["--step", "parse"])
    assert default.llm_coord_space is False
    assert default.coord_space_provider is None


def test_normalize_coordinate_space_accepts_tal_alias():
    assert normalize_coordinate_space("TAL") == "Talairach"
    assert normalize_coordinate_space("tal") == "Talairach"
    assert normalize_coordinate_space("MNI") == "MNI"
    assert normalize_coordinate_space("UNKNOWN") == "unknown"


def test_load_pubget_coordinate_spaces_drops_unknown(tmp_path):
    path = tmp_path / "coordinate_space.csv"
    path.write_text(
        "pmcid,coordinate_space\n4418835,UNKNOWN\n3920770,MNI\n3225607,TAL\n",
        encoding="utf-8",
    )
    loaded = load_pubget_coordinate_spaces(path)
    assert loaded[3920770] == "MNI"
    assert loaded[3225607] == "Talairach"
    assert 4418835 not in loaded


def test_parse_csv_hint_wins_over_table_notes():
    parsed = parse_table_element(
        etree.fromstring(_XYZ_TABLE),
        table_id="t1",
        caption="Peak activations",
        table_notes="Coordinates are in MNI space.",
        coordinate_space_hint="Talairach",
    )
    assert parsed.coordinate_space == "Talairach"


def test_parse_unknown_csv_falls_through_to_notes():
    parsed = parse_table_element(
        etree.fromstring(_XYZ_TABLE),
        table_id="t1",
        caption="Peak activations",
        table_notes="Coordinates are in MNI space.",
        coordinate_space_hint="unknown",
    )
    assert parsed.coordinate_space == "MNI"


def test_resolve_skips_llm_when_regex_finds_space_even_with_methods():
    client = _CoordSpaceClient("Talairach")
    space = resolve_coordinate_space(
        caption="Peak activations",
        table_notes="All peaks in MNI coordinates.",
        methods_excerpt="Images were normalized to Talairach space.",
        client=client,
    )
    assert space == "MNI"
    assert client.n_calls == 0


def test_resolve_uses_methods_regex_before_llm():
    client = _CoordSpaceClient("Talairach")
    space = resolve_coordinate_space(
        caption="Locations of significant clusters.",
        table_notes="",
        methods_excerpt=(
            "Image acquisition. Functional images were normalized to MNI space."
        ),
        client=client,
    )
    assert space == "MNI"
    assert client.n_calls == 0


def test_resolve_asks_methods_llm_when_table_and_methods_regex_unknown():
    client = _CoordSpaceClient("MNI")
    meter = UsageMeter()
    space = resolve_coordinate_space(
        caption="Locations of significant clusters.",
        table_notes="",
        methods_excerpt="Image acquisition. Functional images were spatially normalized.",
        client=client,
        usage_meter=meter,
    )
    assert space == "MNI"
    assert client.n_calls == 1
    prompt = client.prompts[0].lower()
    assert "image acquisition" in prompt
    assert meter.job("coord_space")["n_calls"] == 1


def test_resolve_asks_llm_when_methods_mention_both_spaces():
    client = _CoordSpaceClient("Talairach")
    space = resolve_coordinate_space(
        caption="Locations of significant clusters.",
        table_notes="",
        methods_excerpt=(
            "Images were normalized to MNI then converted to Talairach space."
        ),
        client=client,
    )
    assert space == "Talairach"
    assert client.n_calls == 1


def test_csv_space_wins_before_regex_and_llm():
    client = _CoordSpaceClient("Talairach")
    space = resolve_coordinate_space(
        caption="Peaks in Talairach coordinates.",
        table_notes="",
        csv_space="MNI",
        client=client,
    )
    assert space == "MNI"
    assert client.n_calls == 0


def test_coord_space_cache_key_is_pmid_only():
    from src.tables.llm_coord_space import coord_space_cache_key

    assert coord_space_cache_key(25379450) == "25379450"


def test_one_methods_llm_call_is_shared_across_tables_of_one_paper():
    from src.tables.llm_coord_space import coord_space_cache_key

    client = _CoordSpaceClient("MNI")
    cache: dict[str, str] = {}
    space_key = coord_space_cache_key(25379450)
    spaces = []
    for _table_id in ("t1", "t2"):
        cached = cache.get(space_key)
        if cached is not None:
            spaces.append(cached)
            continue
        space = extract_coordinate_space(
            methods_excerpt="Functional images were spatially normalized.",
            client=client,
        )
        cache[space_key] = space
        spaces.append(space)
    assert spaces == ["MNI", "MNI"]
    assert client.n_calls == 1


def test_parse_resolved_space_seeds_article_cache_for_later_tables():
    """Known parse result should populate the PMID cache so later unknowns reuse it."""
    from src.tables.llm_coord_space import coord_space_cache_key

    cache: dict[str, str] = {}
    space_key = coord_space_cache_key(25379450)
    client = _CoordSpaceClient("Talairach")

    first = parse_table_element(
        etree.fromstring(_XYZ_TABLE),
        table_id="t1",
        caption="Peaks in MNI space.",
        table_notes="",
    )
    assert first.coordinate_space == "MNI"
    if first.coordinate_space in {"MNI", "Talairach"}:
        cache[space_key] = first.coordinate_space

    second_space = "unknown"
    cached = cache.get(space_key)
    if cached is not None:
        second_space = cached
    else:
        second_space = extract_coordinate_space(
            methods_excerpt="Functional images were spatially normalized.",
            client=client,
        )
        cache[space_key] = second_space

    assert second_space == "MNI"
    assert client.n_calls == 0


def test_extract_coordinate_space_rejects_invalid_label():
    class _BadClient(_CoordSpaceClient):
        def generate_json(self, **kwargs):
            self.n_calls += 1
            return {"coordinate_space": "ICBM"}

    client = _BadClient()
    assert (
        extract_coordinate_space(
            methods_excerpt="Images were spatially normalized.",
            client=client,
        )
        == "unknown"
    )


def test_resolve_provider_uses_keyword():
    llm_args = build_parser().parse_args(
        ["--step", "parse", "--llm-provider", "locally", "--rewriter", "gemini"]
    )
    assert _resolve_provider(llm_args, "llm_provider") == "locally"
    rewriter_args = build_parser().parse_args(
        ["--step", "parse", "--rewriter", "locally"]
    )
    assert _resolve_provider(rewriter_args, "llm_provider") == "locally"
    coord_args = build_parser().parse_args(
        ["--step", "parse", "--coord-space-provider", "locally", "--rewriter", "gemini"]
    )
    assert _resolve_provider(coord_args, "coord_space_provider") == "locally"
    default_coord = build_parser().parse_args(["--step", "parse"])
    assert _resolve_provider(default_coord, "coord_space_provider") == "gemini"


def test_parsed_block_record_shares_table_fields():
    from src.pipeline import _parsed_block_record

    fallback = _parsed_block_record(
        pmid=1,
        pmcid=2,
        table_id="t1",
        table_name="Table 1",
        table_mode="single_map",
        block_id="nq_table_fallback",
        block_labels={"outer": None, "inner": None},
        coordinates=[[1.0, 2.0, 3.0]],
        coordinate_space="MNI",
        caption="Peaks",
        table_notes="MNI",
        validation_status=ValidationStatus.MISMATCH.value,
        granularity="table",
    )
    exact = _parsed_block_record(
        pmid=1,
        pmcid=2,
        table_id="t1",
        table_name="Table 1",
        table_mode="label_spans_row",
        block_id="ad_vs_cn",
        block_labels={"outer": None, "inner": "AD vs CN"},
        coordinates=[[-24.0, 39.0, -21.0]],
        coordinate_space="MNI",
        caption="Peaks",
        table_notes="MNI",
        validation_status=ValidationStatus.EXACT_MATCH.value,
        granularity="effect",
    )
    assert fallback["pmid"] == exact["pmid"]
    assert fallback["granularity"] == "table"
    assert exact["block_id"] == "ad_vs_cn"
    assert exact["n_coordinates"] == 1


def test_coord_space_csv_flag_on_parser():
    args = build_parser().parse_args(
        ["--step", "parse", "--coord-space-csv", "data/coord.csv"]
    )
    assert str(args.coord_space_csv).endswith("coord.csv")
