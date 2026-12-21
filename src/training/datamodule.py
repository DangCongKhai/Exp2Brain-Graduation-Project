"""Join experiment blocks to cropped activation maps for Lightning."""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch import LightningDataModule
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer

from src.inventory import read_jsonl
from src.dataset_paths import resolve_processed_path
from src.training.config import TrainConfig

TOKENIZE_MAX_LENGTH = 512
SPLITS = ("train", "val", "test")
CONTRAST_FIELDS = ("pmid", "table_id", "block_id")
logger = logging.getLogger(__name__)


def whole_word_spans(token_pieces: list[str]) -> list[tuple[int, int]]:
    """Group WordPiece pieces into whole words, skipping the special tokens.

    A new word starts at every piece that does not continue the previous word
    with a ``##`` prefix. Index 0 and the final index are ``[CLS]`` and
    ``[SEP]`` and are never included.

    Args:
        token_pieces (list[str]): Tokenizer pieces, including special tokens.

    Returns:
        list[tuple[int, int]]: Half-open ``(start, end)`` ranges of content words.
    """
    if len(token_pieces) < 3:
        return []
    spans: list[tuple[int, int]] = []
    start: int | None = None
    last_content_index = len(token_pieces) - 1
    for index in range(1, last_content_index):
        continues_word = token_pieces[index].startswith("##") and start is not None
        if continues_word:
            continue
        if start is not None:
            spans.append((start, index))
        start = index
    if start is not None:
        spans.append((start, last_content_index))
    return spans


def mask_whole_words(
    token_ids: list[int],
    word_spans: list[tuple[int, int]],
    *,
    mask_probability: float,
    mask_token_id: int,
) -> list[int]:
    """Replace whole words with the mask token, keeping special tokens.

    Args:
        token_ids (list[int]): Unpadded token ids, including ``[CLS]`` and ``[SEP]``.
        word_spans (list[tuple[int, int]]): Half-open content-word ranges.
        mask_probability (float): Chance that each word is masked.
        mask_token_id (int): Tokenizer id for ``[MASK]``.

    Returns:
        list[int]: A new id list. Unchanged when no word is masked, or when
        every word would be masked.
    """
    if mask_probability <= 0 or not word_spans:
        return list(token_ids)
    draws = torch.rand(len(word_spans))
    chosen = [
        index for index, draw in enumerate(draws.tolist()) if draw < mask_probability
    ]
    if not chosen or len(chosen) == len(word_spans):
        return list(token_ids)
    masked_token_ids = list(token_ids)
    for index in chosen:
        start, end = word_spans[index]
        for position in range(start, end):
            masked_token_ids[position] = mask_token_id
    return masked_token_ids


def tokenize_experiment_rows(rows: list[dict], tokenizer: BertTokenizer) -> None:
    """Store unpadded SciBERT token ids and whole-word spans on each row.

    Args:
        rows (list[dict]): Joined experiment-block rows with a ``text`` field.
        tokenizer (BertTokenizer): Tokenizer matched to the encoder.
    """
    for row in rows:
        row["input_ids"] = tokenizer.encode(
            row["text"],
            add_special_tokens=True,
            truncation=True,
            max_length=TOKENIZE_MAX_LENGTH,
        )
        row["word_spans"] = whole_word_spans(
            tokenizer.convert_ids_to_tokens(row["input_ids"])
        )
        variants = [
            str(variant).strip()
            for variant in (row.get("text_variants") or [])
            if str(variant).strip()
        ]
        if not variants:
            continue
        tokenized_variants = [row["input_ids"]]
        variant_word_spans = [row["word_spans"]]
        seen_token_ids = {tuple(row["input_ids"])}
        for variant in variants:
            if variant == row["text"]:
                continue
            token_ids = tokenizer.encode(
                variant,
                add_special_tokens=True,
                truncation=True,
                max_length=TOKENIZE_MAX_LENGTH,
            )
            token_key = tuple(token_ids)
            if token_key in seen_token_ids:
                continue
            seen_token_ids.add(token_key)
            tokenized_variants.append(token_ids)
            variant_word_spans.append(
                whole_word_spans(tokenizer.convert_ids_to_tokens(token_ids))
            )
        row["variant_input_ids"] = tokenized_variants
        row["variant_word_spans"] = variant_word_spans


def collate_token_volume(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    input_ids = [item[0] for item in batch]
    attention_masks = [item[1] for item in batch]
    volumes = torch.stack([item[2] for item in batch], dim=0)
    return {
        "input_ids": pad_sequence(input_ids, batch_first=True),
        "attention_mask": pad_sequence(attention_masks, batch_first=True),
        "target": volumes,
    }


class ActivationMapDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        *,
        sample_variants: bool = False,
        whole_word_mask_probability: float = 0.0,
        mask_token_id: int | None = None,
    ) -> None:
        self.rows = rows
        self.sample_variants = sample_variants
        self.whole_word_mask_probability = whole_word_mask_probability
        self.mask_token_id = mask_token_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        variants = row.get("variant_input_ids") or []
        variant_spans = row.get("variant_word_spans") or []
        if self.sample_variants and len(variants) > 1:
            choice = int(torch.randint(len(variants), (1,)).item())
            token_ids = variants[choice]
            word_spans = variant_spans[choice] if choice < len(variant_spans) else []
        else:
            token_ids = row["input_ids"]
            word_spans = row.get("word_spans") or []
        if self.whole_word_mask_probability > 0:
            if self.mask_token_id is None:
                raise ValueError(
                    "whole_word_mask_probability is set but mask_token_id is missing."
                )
            token_ids = mask_whole_words(
                token_ids,
                word_spans,
                mask_probability=self.whole_word_mask_probability,
                mask_token_id=self.mask_token_id,
            )
        input_ids = torch.tensor(token_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        volume = np.load(row["npy_path"])
        maximum = float(np.max(volume))
        if maximum <= 0:
            raise ValueError(f"Activation map is empty: {row['npy_path']}")
        volume = np.expand_dims(volume / maximum, axis=0).astype(np.float32)
        return input_ids, attention_mask, torch.from_numpy(volume)


def select_train_subset(rows: list[dict], subset_size: int, seed: int) -> list[dict]:
    """Shuffle training rows with ``seed`` and keep ``subset_size`` of them.

    The same seed and the same input order always return the same rows.
    A subset that covers every row keeps the original order.

    Args:
        rows (list[dict]): Joined training rows in blocks-file order.
        subset_size (int): Number of rows to keep. Must be at least 1.
        seed (int): Shuffle seed.

    Returns:
        list[dict]: Selected training rows.
    """
    if subset_size < 1:
        raise ValueError(f"train_subset_size must be at least 1, got {subset_size}")
    if subset_size >= len(rows):
        return list(rows)
    chosen = list(rows)
    random.Random(seed).shuffle(chosen)
    return chosen[:subset_size]


def train_subset_manifest_records(rows: list[dict]) -> list[dict]:
    """Keep the identity and peak count of each selected training row.

    Args:
        rows (list[dict]): Training rows that include peak counts.

    Returns:
        list[dict]: Records written to ``train_subset.jsonl``.
    """
    return [
        {
            "pmid": int(row["pmid"]),
            "table_id": str(row["table_id"]),
            "block_id": str(row["block_id"]),
            "n_peaks_in_grid": int(row.get("n_peaks_in_grid") or 0),
        }
        for row in rows
    ]


def use_paper_titles(rows: list[dict], *, split: str) -> None:
    """Set each row's text to the single title recorded for its paper."""
    titles: dict[int, str] = {}
    for row in rows:
        pmid = row["pmid"]
        title = " ".join(row.get("paper_title", "").split())
        if title and titles.setdefault(pmid, title) != title:
            raise ValueError(f"Conflicting titles for PMID {pmid} in {split}.")
    for row in rows:
        pmid = row["pmid"]
        if pmid not in titles:
            raise ValueError(f"Missing title for PMID {pmid} in {split}.")
        row["text"] = titles[pmid]


def cross_paper_source_pairs(
    rows: list[dict], *, seed: int, split: str
) -> list[tuple[int, int]]:
    """Pair each row with a source row from a different paper.

    Paper groups are shuffled, then rotated by the largest group. That rotation
    assigns every row text from another paper without replacement.

    Args:
        rows (list[dict]): Rows that include ``pmid``.
        seed (int): Seed mixed with ``split`` so each split has its own permutation.
        split (str): Split name used in the random seed.

    Returns:
        list[tuple[int, int]]: ``(target_index, source_index)`` pairs.

    Raises:
        ValueError: Fewer than two papers, or one paper has more than half the rows.
    """
    by_paper: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_paper[row["pmid"]].append(index)
    largest_group = max(map(len, by_paper.values()), default=0)
    if len(by_paper) < 2 or 2 * largest_group > len(rows):
        raise ValueError(
            f"Cannot shuffle {split} across papers: need at least two papers and "
            "no paper may have more than half the rows."
        )

    rng = random.Random(f"{seed}:{split}")
    groups = list(by_paper.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    order = [index for group in groups for index in group]
    sources = order[largest_group:] + order[:largest_group]
    return list(zip(order, sources))


def prepare_evaluation_text(
    rows: list[dict], *, split: str, text_mode: str, shuffle_seed: int
) -> list[dict]:
    """Copy evaluation rows and change the input text while retaining target order."""
    results = [dict(row) for row in rows]
    if text_mode == "original":
        return results
    if split not in ("val", "test") or any(row["split"] != split for row in rows):
        raise ValueError("Text controls require rows from a single validation or test split.")
    if text_mode == "title-only":
        use_paper_titles(results, split=split)
        return results
    if text_mode != "shuffled":
        raise ValueError(f"Unknown evaluation text mode: {text_mode}.")

    for target_index, source_index in cross_paper_source_pairs(
        rows, seed=shuffle_seed, split=split
    ):
        source = rows[source_index]
        target = results[target_index]
        target["text"] = source["text"]
        for field in CONTRAST_FIELDS:
            target[f"source_{field}"] = source[field]
    return results


def swap_training_text_across_papers(rows: list[dict], *, seed: int) -> list[dict]:
    """Give each training row text from another paper and leave its map in place.

    Args:
        rows (list[dict]): Joined training rows.
        seed (int): Seed for the cross-paper permutation.

    Returns:
        list[dict]: Copies whose ``text`` and ``text_variants`` moved together.
    """
    results = [dict(row) for row in rows]
    for target_index, source_index in cross_paper_source_pairs(
        rows, seed=seed, split="train"
    ):
        source = rows[source_index]
        target = results[target_index]
        target["text"] = source["text"]
        target["text_variants"] = list(source.get("text_variants") or [])
    return results


def text_variants_for_training(
    block: dict,
    accepted_checks: set[str] | None = None,
) -> list[str]:
    """Choose the paraphrase strings training may sample for one block.

    Args:
        block (dict): Exported experiment block.
        accepted_checks (set[str] | None): Check tags to keep. ``None`` uses
            the stored ``text_variants`` list.

    Returns:
        list[str]: Variant sentences. Candidates are used only when present.
    """
    candidates = block.get("text_variant_candidates") or []
    if accepted_checks is not None and candidates:
        selected: list[str] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            if str(candidate.get("check") or "") not in accepted_checks:
                continue
            text = str(candidate.get("text") or "").strip()
            if text:
                selected.append(text)
        return selected
    return [
        str(variant).strip()
        for variant in (block.get("text_variants") or [])
        if str(variant).strip()
    ]


def join_blocks_to_maps(
    experiment_blocks: list[dict],
    index_rows: list[dict],
    maps_root: Path | str,
    *,
    split: str,
    accepted_checks: set[str] | None = None,
) -> list[dict]:
    """Keep rows that have a training sentence, a matching map, and the split.

    The joined ``text`` is ``fallback_text`` when the rewrite failed fidelity.
    Otherwise it is the model sentence stored in ``text``.

    Args:
        experiment_blocks (list[dict]): Exported experiment-block records.
        index_rows (list[dict]): Activation-map index rows.
        maps_root (Path | str): Directory that contains the ``.npy`` files.
        split (str): ``train``, ``val``, or ``test``.

    Returns:
        list[dict]: Joined rows with an absolute ``npy_path``.
    """
    maps_dir = Path(maps_root)
    maps_by_key = {
        (
            int(row["pmid"]),
            str(row["table_id"]),
            str(row["block_id"]),
        ): row
        for row in index_rows
    }
    joined: list[dict] = []
    for block in experiment_blocks:
        if str(block.get("split") or "") != split:
            continue
        text = str(block.get("fallback_text") or block.get("text") or "").strip()
        if not text:
            continue
        key = (
            int(block["pmid"]),
            str(block["table_id"]),
            str(block["block_id"]),
        )
        index_row = maps_by_key.get(key)
        if index_row is None:
            continue
        npy_path = maps_dir / index_row["npy_path"]
        if not npy_path.exists():
            continue
        text_variants = text_variants_for_training(block, accepted_checks)
        joined.append(
            {
                "pmid": key[0],
                "table_id": key[1],
                "block_id": key[2],
                "text": text,
                "text_variants": text_variants,
                "paper_title": str((block.get("text_sources") or {}).get("title") or ""),
                "npy_path": str(npy_path),
                "split": split,
                "n_peaks_in_grid": int(index_row.get("n_peaks_in_grid") or 0),
            }
        )
    return joined


def _sentence_pool_size(row: dict) -> int:
    variants = row.get("variant_input_ids") or []
    return len(variants) if variants else 1


def training_text_pool_summary(
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
) -> dict:
    """Count the sentences training can sample for each activation map.

    Args:
        train_rows (list[dict]): Tokenized training rows.
        val_rows (list[dict]): Tokenized validation rows.
        test_rows (list[dict]): Tokenized test rows.

    Returns:
        dict: Map counts, the training sentence pool, and maps whose pool is
        only the original sentence.
    """
    pool_sizes = [_sentence_pool_size(row) for row in train_rows]
    total_sentences = sum(pool_sizes)
    return {
        "n_train_maps": len(train_rows),
        "n_val_maps": len(val_rows),
        "n_test_maps": len(test_rows),
        "n_distinct_training_sentences": total_sentences,
        "mean_pool_size": (
            total_sentences / len(train_rows) if train_rows else None
        ),
        "n_maps_with_only_original": sum(size == 1 for size in pool_sizes),
    }


def write_training_text_pool(datamodule: Text2BrainDataModule, run_dir: Path) -> Path:
    """Write the training sentence-pool counts next to the run config.

    Args:
        datamodule (Text2BrainDataModule): Module whose ``setup`` already ran.
        run_dir (Path): Experiment directory that receives ``train_text_pool.json``.

    Returns:
        Path: Written ``train_text_pool.json``.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "train_text_pool.json"
    path.write_text(
        json.dumps(datamodule.text_pool_summary, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s", path)
    return path


class Text2BrainDataModule(LightningDataModule):
    def __init__(self, config: TrainConfig, repo_root: Path | str) -> None:
        super().__init__()
        self.config = config
        self.repo_root = Path(repo_root)
        self.train_rows: list[dict] = []
        self.val_rows: list[dict] = []
        self.test_rows: list[dict] = []
        self.mask_token_id: int | None = None
        self.text_pool_summary: dict = {}
        self._rows_ready = False

    def load_split_rows(self, splits: tuple[str, ...] = SPLITS) -> dict[str, list[dict]]:
        """Load ordered rows, applying the configured text mode only to training."""
        blocks_path = resolve_processed_path(
            self.repo_root, self.config.experiment_blocks_path
        )
        index_path = resolve_processed_path(
            self.repo_root, self.config.activation_index_path
        )
        maps_root = resolve_processed_path(
            self.repo_root, self.config.activation_maps_root
        )
        experiment_blocks = read_jsonl(blocks_path)
        index_rows = read_jsonl(index_path)
        accepted_checks = set(self.config.text_variant_checks)
        rows = {
            split: join_blocks_to_maps(
                experiment_blocks,
                index_rows,
                maps_root,
                split=split,
                accepted_checks=accepted_checks,
            )
            for split in splits
        }
        if "train" in rows and self.config.train_subset_size is not None:
            rows["train"] = select_train_subset(
                rows["train"],
                self.config.train_subset_size,
                self.config.seed,
            )
        if self.config.input_text_mode == "title-only" and "train" in rows:
            use_paper_titles(rows["train"], split="train")
        if self.config.shuffle_train_text and "train" in rows:
            rows["train"] = swap_training_text_across_papers(
                rows["train"], seed=self.config.seed
            )
        return rows

    def setup(self, stage: str | None = None) -> None:
        if self._rows_ready:
            return
        if self.config.use_text_variants and self.config.input_text_mode == "title-only":
            raise ValueError(
                "use_text_variants cannot be combined with input_text_mode='title-only'."
            )
        rows = self.load_split_rows()
        if self.config.use_text_variants and not any(
            len(row.get("text_variants") or []) > 1 for row in rows.get("train", [])
        ):
            raise ValueError(
                "use_text_variants is enabled but no training row has more than one text variant."
            )
        self.train_rows = rows["train"]
        self.val_rows = rows["val"]
        self.test_rows = rows["test"]
        tokenizer = BertTokenizer.from_pretrained(self.config.pretrained_bert_dir)
        self.mask_token_id = tokenizer.mask_token_id
        tokenize_experiment_rows(self.train_rows, tokenizer)
        tokenize_experiment_rows(self.val_rows, tokenizer)
        tokenize_experiment_rows(self.test_rows, tokenizer)
        self.text_pool_summary = training_text_pool_summary(
            self.train_rows, self.val_rows, self.test_rows
        )
        self._rows_ready = True
        logger.info(
            "Training text pool: train=%s val=%s test=%s sentences=%s "
            "mean_pool=%.2f only_original=%s",
            self.text_pool_summary["n_train_maps"],
            self.text_pool_summary["n_val_maps"],
            self.text_pool_summary["n_test_maps"],
            self.text_pool_summary["n_distinct_training_sentences"],
            self.text_pool_summary["mean_pool_size"] or 0.0,
            self.text_pool_summary["n_maps_with_only_original"],
        )

    def _dataloader(
        self,
        rows: list[dict],
        *,
        shuffle: bool,
        sample_variants: bool = False,
        whole_word_mask_probability: float = 0.0,
    ) -> DataLoader:
        num_workers = self.config.num_workers
        return DataLoader(
            ActivationMapDataset(
                rows,
                sample_variants=sample_variants,
                whole_word_mask_probability=whole_word_mask_probability,
                mask_token_id=self.mask_token_id,
            ),
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_token_volume,
            persistent_workers=num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(
            self.train_rows,
            shuffle=True,
            sample_variants=self.config.use_text_variants,
            whole_word_mask_probability=self.config.whole_word_mask_probability,
        )

    def val_dataloader(self) -> DataLoader:
        return self._dataloader(self.val_rows, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._dataloader(self.test_rows, shuffle=False)
