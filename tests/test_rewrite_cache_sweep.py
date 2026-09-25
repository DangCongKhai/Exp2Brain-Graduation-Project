"""Dry-run and delete sweep for empty-task and leakage rewrite caches."""

import json

from scripts.sweep_rewrite_cache import (
    build_sweep_report,
    summarize_sweep_records,
    sweep_rewrite_cache,
    write_sweep_report,
)


def _write_cache(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_sweep_rewrite_cache_dry_run_and_delete(tmp_path):
    good = {
        "pmid": 1,
        "call1": {
            "experiments": [{"task": "n-back", "stimuli": "letters"}],
            "abbreviations": {},
        },
        "call2": {
            "T1": {
                "blocks": [
                    {
                        "block_id": "default",
                        "text": "N-back with the contrast between 2-back and 0-back.",
                    }
                ]
            }
        },
        "blocks": {
            "T1::default": {
                "text": "N-back with the contrast between 2-back and 0-back.",
                "task": "n-back",
                "stimuli": "letters",
            }
        },
    }
    empty_task = {
        "pmid": 2,
        "call1": {"experiments": [], "abbreviations": {}},
        "call2": {},
        "blocks": {},
    }
    leakage = {
        "pmid": 3,
        "call1": {
            "experiments": [{"task": "JRD Pointing Task", "stimuli": ""}],
            "abbreviations": {},
        },
        "call2": {
            "T2": {
                "blocks": [
                    {
                        "block_id": "default",
                        "text": "Route Learning versus SOP in the right hemisphere.",
                    }
                ]
            }
        },
        "blocks": {
            "T2::default": {
                "text": "Route Learning versus SOP in the right hemisphere.",
                "task": "",
                "stimuli": "",
            }
        },
    }
    _write_cache(tmp_path / "1.json", good)
    _write_cache(tmp_path / "2.json", empty_task)
    _write_cache(tmp_path / "3.json", leakage)

    dry = sweep_rewrite_cache(tmp_path, delete=False)
    dry_pmids = {int(item["pmid"]) for item in dry}
    assert dry_pmids == {2, 3}
    reasons = {int(item["pmid"]): item["reasons"] for item in dry}
    assert "empty_or_malformed_task" in reasons[2]
    assert "region_leakage" in reasons[3]
    assert (tmp_path / "1.json").exists()
    assert (tmp_path / "2.json").exists()
    assert (tmp_path / "3.json").exists()

    deleted = sweep_rewrite_cache(tmp_path, delete=True)
    deleted_pmids = {int(item["pmid"]) for item in deleted}
    assert deleted_pmids == {2, 3}
    assert (tmp_path / "1.json").exists()
    assert not (tmp_path / "2.json").exists()
    assert not (tmp_path / "3.json").exists()


def test_sweep_summary_counts_and_writes_report(tmp_path):
    records = [
        {"pmid": 2, "path": "2.json", "reasons": ["empty_or_malformed_task"]},
        {"pmid": 3, "path": "3.json", "reasons": ["region_leakage"]},
        {
            "pmid": 4,
            "path": "4.json",
            "reasons": ["empty_or_malformed_task", "region_leakage"],
        },
    ]
    counts = summarize_sweep_records(records)
    assert counts == {
        "n_bad": 3,
        "n_empty_or_malformed_task": 2,
        "n_region_leakage": 2,
        "n_both": 1,
    }
    report = build_sweep_report(
        records, action="would_delete", cache_dir=tmp_path
    )
    report_path = write_sweep_report(report, tmp_path / "rewrite_cache_sweep.json")
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["n_empty_or_malformed_task"] == 2
    assert saved["n_region_leakage"] == 2
    assert saved["n_both"] == 1
    assert len(saved["files"]) == 3
