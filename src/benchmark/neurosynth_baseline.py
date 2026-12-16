"""Neurosynth-style association maps on the cropped MNI grid.

NiMARE downloads the Neurosynth coordinate and term tables. Each query keeps
studies whose abstracts use at least one query term, then a two-proportion
z-test compares those studies with the rest. That is the association test
Text2Brain uses as its Neurosynth baseline, evaluated in this project's space.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.maps.activation_volume import CROP_SHAPE, CROP_SLICES, millimetres_to_voxel

_STOPWORDS = {
    "a",
    "an",
    "and",
    "of",
    "or",
    "the",
    "to",
    "vs",
    "versus",
    "with",
}


def query_terms(query_text: str) -> list[str]:
    """Split a short contrast query into content tokens.

    Hyphenated tokens are also split and concatenated so queries like
    ``2-back vs 0-back`` can hit vocabulary entries such as ``back``.

    Args:
        query_text (str): Contrast description.

    Returns:
        list[str]: Lowercase tokens, hyphen pieces, and adjacent bigrams.
    """
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", query_text.lower())
        if token not in _STOPWORDS
    ]
    expanded: list[str] = []
    for token in tokens:
        expanded.append(token)
        if "-" not in token:
            continue
        pieces = [piece for piece in token.split("-") if piece and piece not in _STOPWORDS]
        expanded.extend(pieces)
        joined = "".join(pieces)
        if joined:
            expanded.append(joined)
    terms = list(expanded)
    terms.extend(f"{left} {right}" for left, right in zip(tokens, tokens[1:]))
    unique_terms: list[str] = []
    seen_terms: set[str] = set()
    for term in terms:
        if term in seen_terms:
            continue
        seen_terms.add(term)
        unique_terms.append(term)
    return unique_terms


def _crop_index(x_mm: float, y_mm: float, z_mm: float) -> tuple[int, int, int] | None:
    voxel_i, voxel_j, voxel_k = millimetres_to_voxel(x_mm, y_mm, z_mm)
    crop_i = voxel_i if CROP_SLICES[0].start is None else voxel_i - int(CROP_SLICES[0].start)
    crop_j = voxel_j if CROP_SLICES[1].start is None else voxel_j - int(CROP_SLICES[1].start)
    crop_k = voxel_k if CROP_SLICES[2].start is None else voxel_k - int(CROP_SLICES[2].start)
    if not (
        0 <= crop_i < CROP_SHAPE[0]
        and 0 <= crop_j < CROP_SHAPE[1]
        and 0 <= crop_k < CROP_SHAPE[2]
    ):
        return None
    return crop_i, crop_j, crop_k


def _find_table(data_dir: Path, name_fragment: str) -> Path:
    matches = [
        path
        for path in data_dir.rglob("*")
        if path.is_file() and name_fragment in path.name.lower()
    ]
    if not matches:
        raise FileNotFoundError(f"No Neurosynth file containing '{name_fragment}' under {data_dir}")
    return sorted(matches, key=lambda path: len(path.name))[0]


def fetch_neurosynth_tables(data_dir: Path | str):
    """Download Neurosynth coordinates and the term-by-study matrix via NiMARE.

    Args:
        data_dir (Path | str): Directory NiMARE should use as its cache root.

    Returns:
        tuple: Coordinates, a studies-by-terms sparse matrix, vocabulary, and study ids.
    """
    from scipy import sparse
    from nimare.extract import fetch_neurosynth

    fetch_neurosynth(
        data_dir=str(data_dir),
        version="7",
        overwrite=False,
        return_type="files",
        source="abstract",
        vocab="terms",
    )
    cache_root = Path(data_dir)
    coordinates = pd.read_csv(_find_table(cache_root, "coordinates"), sep="\t")
    metadata = pd.read_csv(_find_table(cache_root, "metadata"), sep="\t")
    vocabulary = _find_table(cache_root, "vocabulary").read_text().splitlines()
    matrix_path = _find_table(cache_root, "tfidf_features")
    archive = np.load(matrix_path)
    matrix = sparse.csc_matrix(
        (archive["data"], archive["indices"], archive["indptr"]),
        shape=tuple(int(size) for size in archive["shape"]),
    )
    study_ids = metadata["id"].astype(str).tolist()
    if matrix.shape != (len(study_ids), len(vocabulary)):
        raise ValueError(
            f"Neurosynth TF-IDF shape {matrix.shape} does not match "
            f"{len(study_ids)} studies and {len(vocabulary)} terms"
        )
    return coordinates, matrix, vocabulary, study_ids


def _study_id_column(frame: pd.DataFrame) -> str:
    for column in ("id", "study_id", "pmid"):
        if column in frame.columns:
            return column
    raise KeyError(f"No study id column in {list(frame.columns)[:8]}")


class NeurosynthAssociationIndex:
    """In-memory study-by-voxel counts for association z-maps."""

    def __init__(self, coordinates: pd.DataFrame, features, vocabulary: list[str], study_ids: list[str]) -> None:
        self.features = features.tocsr()
        self.term_columns = {term.lower(): index for index, term in enumerate(vocabulary)}
        self.study_ids = np.asarray(study_ids)
        self._study_row = {study_id: row for row, study_id in enumerate(study_ids)}
        voxel_count = int(np.prod(CROP_SHAPE))
        self.voxel_study_counts = np.zeros(voxel_count, dtype=np.float64)
        self.study_voxels: list[np.ndarray] = [np.array([], dtype=np.int32) for _ in study_ids]
        grouped: dict[str, list[int]] = {}
        id_column = _study_id_column(coordinates)
        x_column, y_column, z_column = _coordinate_columns(coordinates)
        for study_id, x_mm, y_mm, z_mm in zip(
            coordinates[id_column].astype(str),
            coordinates[x_column],
            coordinates[y_column],
            coordinates[z_column],
            strict=False,
        ):
            crop_index = _crop_index(float(x_mm), float(y_mm), float(z_mm))
            if crop_index is None or study_id not in self._study_row:
                continue
            flat_index = int(np.ravel_multi_index(crop_index, CROP_SHAPE))
            grouped.setdefault(study_id, []).append(flat_index)
        for study_id, flat_indices in grouped.items():
            unique = np.unique(np.asarray(flat_indices, dtype=np.int32))
            row = self._study_row[study_id]
            self.study_voxels[row] = unique
            self.voxel_study_counts[unique] += 1.0
        self.n_studies = len(study_ids)

    def association_map(self, query_text: str) -> np.ndarray:
        """Return a signed association z-map for one query.

        Args:
            query_text (str): Contrast description.

        Returns:
            np.ndarray: Z-map of shape ``(40, 48, 40)``.

        Raises:
            KeyError: None of the query terms are in the Neurosynth vocabulary.
        """
        matched_columns = [
            self.term_columns[term]
            for term in query_terms(query_text)
            if term in self.term_columns
        ]
        if not matched_columns:
            raise KeyError(f"No Neurosynth vocabulary hit for {query_text!r}")
        term_values = self.features[:, matched_columns]
        selected = np.asarray(term_values.sum(axis=1)).ravel() > 0
        n_selected = int(selected.sum())
        n_rest = int(self.n_studies - n_selected)
        if n_selected == 0 or n_rest == 0:
            raise KeyError(f"Neurosynth query selected no contrast set for {query_text!r}")
        selected_counts = np.zeros(int(np.prod(CROP_SHAPE)), dtype=np.float64)
        for row in np.flatnonzero(selected):
            selected_counts[self.study_voxels[row]] += 1.0
        rest_counts = self.voxel_study_counts - selected_counts
        proportion_selected = selected_counts / n_selected
        proportion_rest = rest_counts / n_rest
        pooled = (selected_counts + rest_counts) / self.n_studies
        standard_error = np.sqrt(
            pooled * (1.0 - pooled) * (1.0 / n_selected + 1.0 / n_rest)
        )
        z_map = np.zeros_like(proportion_selected)
        valid = standard_error > 1e-8
        z_map[valid] = (proportion_selected[valid] - proportion_rest[valid]) / standard_error[valid]
        return z_map.reshape(CROP_SHAPE).astype(np.float32)


def _coordinate_columns(frame: pd.DataFrame) -> tuple[str, str, str]:
    lowered = {column.lower(): column for column in frame.columns}
    for names in (("x", "y", "z"), ("mni_x", "mni_y", "mni_z")):
        if all(name in lowered for name in names):
            return lowered[names[0]], lowered[names[1]], lowered[names[2]]
    raise KeyError(f"No x/y/z columns in {list(frame.columns)[:12]}")


def load_neurosynth_index(data_dir: Path | str) -> NeurosynthAssociationIndex:
    """Fetch Neurosynth tables and build the association index.

    Args:
        data_dir (Path | str): NiMARE download directory.

    Returns:
        NeurosynthAssociationIndex: Ready to score queries.
    """
    coordinates, features, vocabulary, study_ids = fetch_neurosynth_tables(data_dir)
    return NeurosynthAssociationIndex(coordinates, features, vocabulary, study_ids)
