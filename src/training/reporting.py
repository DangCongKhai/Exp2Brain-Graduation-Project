"""Write evaluation reports and migrate saved original-input analysis files."""

from __future__ import annotations

import csv
import filecmp
import json
import logging
import math
import re
import shutil
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from src.training.datamodule import CONTRAST_FIELDS, SPLITS
from src.training.utilities import plot_correlation_distribution

logger = logging.getLogger(__name__)

CHECKPOINTS = ("best", "last")
SUMMARY_STATS = ("n_samples", "mean", "median", "min", "max")
LEGACY_ARTIFACT = re.compile(
    r"(train|val|test)_(correlation_summary\.json|correlations\.npy|"
    r"correlation_distribution\.png|correlation_by_peak_count\.png|per_sample_correlations\.csv)"
)


def artifact_path(directory: Path, split: str, artifact: str, checkpoint: str) -> Path:
    stem, separator, extension = artifact.rpartition(".")
    return directory / f"{split}_{stem}_{checkpoint}{separator}{extension}"


def correlation_plot_title(
    experiment: str, split: str, checkpoint: str, *, by_peak_count: bool = False
) -> str:
    metric = "Pearson r by peaks in grid" if by_peak_count else "Pearson r"
    return f"{experiment} · {split} · {checkpoint.title()} · {metric}"


def _write_csv(path: Path, columns: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp = Path(temp_dir) / path.name
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def write_per_sample_correlations(
    path: Path,
    *,
    experiment: str,
    seed: int,
    checkpoint: str,
    checkpoint_file: str,
    split: str,
    text_mode: str,
    shuffle_seed: int,
    rows: list[dict],
    correlations: np.ndarray,
    validity: np.ndarray,
) -> None:
    if len(rows) != len(correlations) or len(rows) != len(validity):
        raise ValueError(f"Evaluation row and score counts differ for {experiment} {split} {checkpoint}.")
    identities = [tuple(row[field] for field in CONTRAST_FIELDS) for row in rows]
    if len(set(identities)) != len(rows) or any(row["split"] != split for row in rows):
        raise ValueError(f"Duplicate contrast IDs or unexpected split in {experiment} {split}.")

    fixed = {
        "experiment_name": experiment,
        "seed": seed,
        "split": split,
        "checkpoint": checkpoint,
        "checkpoint_file": checkpoint_file,
        "text_mode": text_mode,
    }
    source_fields = [f"source_{field}" for field in CONTRAST_FIELDS]
    columns = [*fixed, *CONTRAST_FIELDS, "text", "n_peaks_in_grid", "pearson_r", "pearson_undefined"]
    if text_mode == "shuffled":
        columns += ["shuffle_seed", *source_fields]

    def records():
        for row, correlation, defined in zip(rows, correlations, validity, strict=True):
            record = {
                **fixed,
                **{field: row[field] for field in CONTRAST_FIELDS},
                "text": row["text"],
                "n_peaks_in_grid": row["n_peaks_in_grid"],
                "pearson_r": float(correlation) if defined else None,
                "pearson_undefined": "false" if defined else "true",
            }
            if text_mode == "shuffled":
                record.update({field: row[field] for field in source_fields})
                record["shuffle_seed"] = shuffle_seed
            yield record

    _write_csv(path, columns, records())


def _run_directories(results_root: Path) -> list[tuple[str, int, Path]]:
    runs = []
    for experiment in results_root.iterdir() if results_root.is_dir() else ():
        if not experiment.is_dir() or experiment.name.startswith("."):
            continue
        for run in experiment.iterdir():
            seed = re.fullmatch(r"seed(\d+)", run.name)
            if run.is_dir() and seed:
                runs.append((experiment.name, int(seed[1]), run / "analysis"))
    return sorted(runs)


def _read_summary(path: Path, experiment: str, split: str, checkpoint: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = {experiment, f"{experiment}/last"} if checkpoint == "last" else {experiment}
        if payload["experiment_name"] not in names or payload["split"] != split:
            raise ValueError("Experiment name or split does not match the report path.")
        stats = {field: payload[field] for field in SUMMARY_STATS}
        count = stats["n_samples"]
        if type(count) is not int or count < 0:
            raise ValueError("Expected a nonnegative integer sample count.")
        for field in SUMMARY_STATS[1:]:
            value = stats[field]
            if value is None and count == 0:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected a finite {field}.")
        return stats
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"Invalid correlation summary {path}: {error}") from error


def _collect_summaries(results_root: Path) -> list[tuple[Path, dict, list[dict]]]:
    results = []
    seen = set()
    for experiment, seed, analysis in _run_directories(results_root):
        run_fields = {"experiment_name": experiment, "seed": seed}
        wide = dict(run_fields)
        rows = []
        has_report = False
        for checkpoint in CHECKPOINTS:
            legacy_dir = analysis if checkpoint == "best" else analysis / "last"
            for split in SPLITS:
                paths = [
                    artifact_path(analysis, split, "correlation_summary.json", checkpoint),
                    legacy_dir / f"{split}_correlation_summary.json",
                ]
                found = [(p, _read_summary(p, experiment, split, checkpoint)) for p in paths if p.is_file()]
                if len(found) == 2 and found[0][1] != found[1][1]:
                    raise ValueError(f"Conflicting correlation summaries: {found[0][0]} and {found[1][0]}")
                has_report |= bool(found)
                stats = found[0][1] if found else dict.fromkeys(SUMMARY_STATS)
                rows.append({**run_fields, "split": split, "checkpoint": checkpoint, **stats})
                prefix = f"{split}_{checkpoint}"
                wide[prefix] = stats["mean"]
                for suffix, field in (("n", "n_samples"), ("median", "median"), ("min", "min"), ("max", "max")):
                    wide[f"{prefix}_{suffix}"] = stats[field]
        if has_report:
            key = (experiment, seed)
            if key in seen:
                raise ValueError(f"Multiple saved directories for {experiment} seed {seed}.")
            seen.add(key)
            results.append((analysis, wide, rows))
    return results


def rebuild_correlation_summaries(results_root: Path) -> Path:
    """Collect every saved JSON before replacing any CSVs."""
    results = _collect_summaries(results_root)
    local_columns = ["experiment_name", "seed", "split", "checkpoint", *SUMMARY_STATS]
    for analysis, _, rows in results:
        _write_csv(analysis / "correlation_summary.csv", local_columns, rows)

    global_columns = ["experiment_name", "seed"]
    global_columns += [f"{split}_{role}" for role in CHECKPOINTS for split in SPLITS]
    global_columns += [
        f"{split}_{role}_{stat}" for role in CHECKPOINTS for split in SPLITS
        for stat in ("n", "median", "min", "max")
    ]
    path = results_root / "correlation_summary.csv"
    _write_csv(path, global_columns, (wide for _, wide, _ in results))
    logger.info("Rebuilt correlation summaries for %s runs", len(results))
    return path


def _label_saved_plot(source: Path, destination: Path, title: str) -> None:
    """Relabel the saved plot without recomputing or changing its data area."""
    pixels = plt.imread(source)
    ink = np.any(pixels[..., :3] < 0.92, axis=2)
    rules = np.flatnonzero(ink.sum(axis=1) > pixels.shape[1] // 2)
    if rules.size and 20 <= rules[0] <= 70:
        # The archived Matplotlib charts have a centered title followed by
        # a blank band and the top axis rule. Trim only the title's rows.
        above_axis = np.flatnonzero(ink[:rules[0]].any(axis=1))
        if above_axis.size:
            gaps = np.flatnonzero(np.diff(above_axis) >= 4)
            title_end = above_axis[gaps[0]] if gaps.size else above_axis[-1]
            if 10 <= title_end <= rules[0] - 4:
                pixels = pixels[title_end + 1:]
    height, width = pixels.shape[:2]
    dpi = 150
    heading = 36
    figure = plt.figure(figsize=(width / dpi, (height + heading) / dpi), dpi=dpi)
    try:
        figure.figimage(pixels, xo=0, yo=0, origin="upper")
        figure.text(0.5, (height + heading / 2) / (height + heading), title,
                    ha="center", va="center", fontsize=10)
        figure.savefig(destination, dpi=dpi, metadata={"Title": title})
    finally:
        plt.close(figure)


def migrate_saved_analysis(results_root: Path) -> bool:
    """Move legacy reports to checkpoint-suffixed names without destructive collisions."""
    _collect_summaries(results_root)
    migrated = 0
    incomplete = False
    for experiment, _, analysis in _run_directories(results_root):
        legacy_last = analysis / "last"
        for checkpoint, legacy_dir in (("best", analysis), ("last", legacy_last)):
            if not legacy_dir.is_dir():
                continue
            for source in sorted(legacy_dir.iterdir()):
                match = LEGACY_ARTIFACT.fullmatch(source.name)
                if not source.is_file() or source.is_symlink() or match is None:
                    continue
                split, artifact = match.groups()
                destination = artifact_path(analysis, split, artifact, checkpoint)
                if destination.is_symlink():
                    logger.error("Destination is a link. Kept %s", source)
                    incomplete = True
                    continue
                with TemporaryDirectory(dir=analysis) as temp_dir:
                    staged = Path(temp_dir) / destination.name
                    try:
                        if artifact.endswith(".png"):
                            title = correlation_plot_title(
                                experiment, split, checkpoint,
                                by_peak_count=artifact == "correlation_by_peak_count.png",
                            )
                            saved_scores = legacy_dir / f"{split}_correlations.npy"
                            if not saved_scores.is_file():
                                saved_scores = artifact_path(analysis, split, "correlations.npy", checkpoint)
                            if artifact == "correlation_distribution.png" and saved_scores.is_file():
                                values = np.load(saved_scores, allow_pickle=False)
                                if values.ndim != 1 or not np.isfinite(values).all():
                                    raise ValueError(f"Unexpected archived scores in {saved_scores}")
                                figure = plot_correlation_distribution(values, title=title, output_path=staged)
                                plt.close(figure)
                            else:
                                # Legacy peak plots lack row IDs. Preserve their original data pixels.
                                _label_saved_plot(source, staged, title)
                            plt.imread(staged)
                        else:
                            shutil.copyfile(source, staged)
                            if not filecmp.cmp(source, staged, shallow=False):
                                raise OSError(f"Copy did not match {source}")
                        if destination.exists():
                            if not destination.is_file() or not filecmp.cmp(destination, staged, shallow=False):
                                logger.error("Conflicting artifact %s. Kept %s", destination, source)
                                incomplete = True
                                continue
                        else:
                            staged.replace(destination)
                        source.unlink()
                        migrated += 1
                    except (OSError, ValueError, EOFError) as error:
                        logger.error("Could not migrate %s: %s", source, error)
                        incomplete = True
        if legacy_last.is_dir():
            if any(legacy_last.iterdir()):
                logger.warning("Kept %s because it still contains original artifacts", legacy_last)
                incomplete = True
            else:
                legacy_last.rmdir()
    logger.info("Migrated %s saved analysis files", migrated)
    return not incomplete
