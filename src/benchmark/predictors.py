"""Text-to-map predictors scored by the external benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.maps.activation_volume import CROP_SHAPE


def get_device() -> str:
    """Get the device to use for predictions."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

class MeanTrainingMapPredictor:
    """Predict the voxel-wise mean of the training activation maps for every query."""

    name = "mean_train_map"

    def __init__(self, map_paths: list[Path]) -> None:
        self.mean_map = average_activation_maps(map_paths)

    def predict(self, queries: list[str]) -> list[np.ndarray]:
        """Ignore the query text and repeat the training-set mean map.

        Args:
            queries (list[str]): Contrast descriptions. Unused.

        Returns:
            list[np.ndarray]: One copy of the mean map per query.
        """
        return [self.mean_map.copy() for _ in queries]


def average_activation_maps(map_paths: list[Path]) -> np.ndarray:
    """Average cropped activation volumes, skipping the brain mask file.

    Args:
        map_paths (list[Path]): ``.npy`` volumes.

    Returns:
        np.ndarray: Mean map of shape ``(40, 48, 40)``.
    """
    total = np.zeros(CROP_SHAPE, dtype=np.float64)
    count = 0
    for path in map_paths:
        if path.name == "brain_mask.npy":
            continue
        volume = np.load(path, mmap_mode="r")
        if tuple(volume.shape) != CROP_SHAPE:
            continue
        total += np.asarray(volume, dtype=np.float64)
        count += 1
    if count == 0:
        raise FileNotFoundError("No cropped activation maps were found to average")
    return (total / count).astype(np.float32)


def training_map_paths(
    run_dir: Path, repo_root: Path, pattern: str | None = None,
) -> list[Path]:
    """Select the activation maps actually assigned to this run's training split."""
    from glob import glob

    from src.training.config import load_train_config
    from src.training.datamodule import Text2BrainDataModule

    config = load_train_config(run_dir / "train_config.json")
    rows = Text2BrainDataModule(config, repo_root).load_split_rows(("train",))["train"]
    paths = [Path(row["npy_path"]) for row in rows]
    if pattern is not None:
        allowed = {Path(path).resolve() for path in glob(str(repo_root / pattern), recursive=True)}
        paths = [path for path in paths if path.resolve() in allowed]
    if not paths:
        raise ValueError(f"No training activation maps selected for {run_dir}")
    return sorted(paths)


class OurModelPredictor:
    """Run a trained project checkpoint on contrast queries."""

    name = "exp2brain"

    def __init__(self, run_dir: Path, checkpoint_name: str, repo_root: Path) -> None:
        from transformers import BertTokenizer

        from src.training.config import load_train_config
        from src.training.utilities import find_named_checkpoint, load_trained_module

        checkpoint_path = find_named_checkpoint(run_dir, checkpoint_name)
        if checkpoint_path is None:
            raise FileNotFoundError(f"No {checkpoint_name} checkpoint in {run_dir}")
        self.module = load_trained_module(checkpoint_path, run_dir, repo_root)
        self.module.eval()
        config = load_train_config(Path(run_dir) / "train_config.json")
        self.tokenizer = BertTokenizer.from_pretrained(config.pretrained_bert_dir)
        self.device = get_device()

    def predict(self, queries: list[str]) -> list[np.ndarray]:
        """Predict one cropped map per query.

        Args:
            queries (list[str]): Contrast descriptions.

        Returns:
            list[np.ndarray]: Maps of shape ``(40, 48, 40)``.
        """
        from src.training.utilities import predict_text_samples

        rows = [{"text": query} for query in queries]
        volumes = predict_text_samples(self.module, rows, self.tokenizer, device=self.device)
        return [volumes[index] for index in range(volumes.shape[0])]


class OfficialText2BrainPredictor:
    """Run the public Text2Brain checkpoint from Ngo et al."""

    name = "text2brain"

    def __init__(self, checkpoint_path: Path, pretrained_bert_dir: str) -> None:
        from src.benchmark.official_text2brain import (
            OfficialText2BrainModel,
            load_official_state_dict,
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Official Text2Brain checkpoint not found at {checkpoint_path}. "
                "Download best_loss.pth from https://github.com/ngohgia/text2brain "
                "or the Hugging Face mirror neurovlm/text2brain-mirror."
            )
        self.device = get_device()
        self.model = OfficialText2BrainModel(pretrained_bert_dir)
        state_dict = load_official_state_dict(checkpoint_path)
        incompatible = self.model.load_state_dict(state_dict, strict=False)
        missing = [key for key in incompatible.missing_keys if not key.endswith("position_ids")]
        unexpected = [
            key for key in incompatible.unexpected_keys if not key.endswith("position_ids")
        ]
        if missing or unexpected:
            raise RuntimeError(
                "Official Text2Brain checkpoint does not match the released architecture. "
                f"Missing: {missing[:8]}. Unexpected: {unexpected[:8]}."
            )
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def predict(self, queries: list[str]) -> list[np.ndarray]:
        """Predict one cropped map per query.

        Args:
            queries (list[str]): Contrast descriptions.

        Returns:
            list[np.ndarray]: Maps of shape ``(40, 48, 40)``.
        """
        volumes = []
        for query in queries:
            prediction = self.model((query,)).detach().cpu().numpy()
            volume = np.squeeze(prediction)
            if tuple(volume.shape) != CROP_SHAPE:
                raise ValueError(f"Official Text2Brain returned shape {volume.shape}")
            volumes.append(volume.astype(np.float32))
        return volumes


class NeuroQueryPredictor:
    """Encode queries with the released NeuroQuery model."""

    name = "neuroquery"

    def __init__(self, data_dir: Path | None, reference_image) -> None:
        from neuroquery import NeuroQueryModel, fetch_neuroquery_model

        from src.benchmark.space import resample_to_cropped_mni

        model_dir = data_dir if data_dir is not None else fetch_neuroquery_model()
        self.model = NeuroQueryModel.from_data_dir(str(model_dir))
        self.reference_image = reference_image
        self.resample_to_cropped_mni = resample_to_cropped_mni

    def predict(self, queries: list[str]) -> list[np.ndarray]:
        """Predict one cropped map per query.

        Args:
            queries (list[str]): Contrast descriptions.

        Returns:
            list[np.ndarray]: Signed NeuroQuery maps on the cropped grid.
        """
        volumes = []
        for query in queries:
            brain_map = self.model(query)["brain_map"]
            volumes.append(self.resample_to_cropped_mni(brain_map, self.reference_image))
        return volumes


class NeurosynthPredictor:
    """Predict association z-maps from the Neurosynth coordinate database."""

    name = "neurosynth"

    def __init__(self, data_dir: Path) -> None:
        from src.benchmark.neurosynth_baseline import load_neurosynth_index

        self.index = load_neurosynth_index(data_dir)

    def predict_one(self, query: str) -> np.ndarray:
        """Predict one query, raising ``KeyError`` when the vocabulary misses.

        Args:
            query (str): Contrast description.

        Returns:
            np.ndarray: Association z-map.
        """
        return self.index.association_map(query)
