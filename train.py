"""Pretrain a ModernBERT-base masked language model from scratch for Nepali.

Adapted from https://github.com/amitness/roberta-base-ne for ModernBERT.
The default configuration matches the released `modernbert-base-ne` model:
IRIIS + CC-100 replay (85/15, 25% portion), 30,000 steps, WSD with 15% cosine
decay, lr 3e-4, warmup 500, 512-token blocks, and a 50,368-token Nepali
tokenizer.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import lzma
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from huggingface_hub import snapshot_download
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from torch.utils.data import IterableDataset, get_worker_info
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    ModernBertConfig,
    PreTrainedTokenizerFast,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

CC100_RAW_URL = "https://data.statmt.org/cc-100/ne.txt.xz"
DEFAULT_HF_DATASET = "himalaya-ai/cc100-nepali"
IRIIS_HF_DATASET = "IRIIS-RESEARCH/Nepali-Text-Corpus"
# Include Unicode marks (\p{M}) with letters (\p{L}) so Devanagari vowel signs
# (matras) and halant stay attached to consonants instead of splitting every word.
DEVANAGARI_PRETOKENIZE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[\p{L}\p{M}]+"
    r"| ?\p{N}+"
    r"| ?[^\s\p{L}\p{M}\p{N}]+"
    r"|\s+(?!\S)|\s+"
)
SAMPLE_PROMPTS = [
    "नेपालको राजधानी [MASK] हो।",
    "सगरमाथा विश्वको सबैभन्दा [MASK] हिमाल हो।",
    "काठमाडौँ उपत्यकामा धेरै ऐतिहासिक [MASK] छन्।",
]


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def round_up_multiple(value: int, multiple: int = 64) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def parse_portion(portion: str) -> float:
    text = portion.strip()
    if text.endswith("%"):
        value = float(text[:-1]) / 100.0
    else:
        value = float(text)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"--dataset-portion must be in (0%, 100%], got {portion!r}")
    return value


def load_raw_cc100_nepali(portion: str, cache_dir: Path, seed: int) -> DatasetDict:
    """Download CC-100 Nepali directly from data.statmt.org and split train/val."""
    fraction = parse_portion(portion)
    archive_path = cache_dir / "ne.txt.xz"
    print(f"[data] downloading {CC100_RAW_URL} ...", flush=True)
    urllib.request.urlretrieve(CC100_RAW_URL, archive_path)

    print("[data] decompressing and reading non-empty lines ...", flush=True)
    lines: list[str] = []
    with lzma.open(archive_path, mode="rt", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                lines.append(line)

    archive_path.unlink(missing_ok=True)
    if fraction < 1.0:
        keep_count = max(1000, int(len(lines) * fraction))
        lines = lines[:keep_count]

    full_ds = Dataset.from_dict({"text": lines})
    val_size = min(20_000, max(500, int(len(full_ds) * 0.01)))
    split = full_ds.train_test_split(test_size=val_size, seed=seed)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def load_nepali_corpus(args: argparse.Namespace, work_dir: Path) -> DatasetDict:
    """Load Nepali CC-100 train and validation splits."""
    if args.dataset_source == "cc100-raw":
        return load_raw_cc100_nepali(args.dataset_portion, work_dir, args.seed)

    print(
        f"[data] loading {args.dataset_source} (train[:{args.dataset_portion}]) ...",
        flush=True,
    )
    train_ds = load_dataset(
        args.dataset_source,
        split=f"train[:{args.dataset_portion}]",
    )
    try:
        val_ds = load_dataset(
            args.dataset_source,
            split=f"validation[:{args.max_val_examples}]",
        )
    except Exception:
        split = train_ds.train_test_split(
            test_size=min(args.max_val_examples, max(500, len(train_ds) // 100)),
            seed=args.seed,
        )
        train_ds, val_ds = split["train"], split["test"]

    keep_cols = [col for col in train_ds.column_names if col != "text"]
    if keep_cols:
        train_ds = train_ds.remove_columns(keep_cols)
    val_drop = [col for col in val_ds.column_names if col != "text"]
    if val_drop:
        val_ds = val_ds.remove_columns(val_drop)

    return DatasetDict({"train": train_ds, "validation": val_ds})


def train_nepali_tokenizer(
    train_dataset: Dataset,
    vocab_size: int,
    min_frequency: int,
    max_samples: int,
    max_seq_length: int,
    save_dir: Path,
) -> PreTrainedTokenizerFast:
    """Train a byte-level BPE tokenizer configured with ModernBERT special tokens."""
    sample_count = min(len(train_dataset), max_samples)
    print(
        f"[tokenizer] training ByteLevel BPE (vocab={vocab_size}, samples={sample_count:,}) ...",
        flush=True,
    )

    def batch_iterator(batch_size: int = 2000):
        for start in range(0, sample_count, batch_size):
            end = min(start + batch_size, sample_count)
            yield train_dataset[start:end]["text"]

    mask_token = AddedToken("[MASK]", lstrip=True, special=True)
    special_tokens = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", mask_token]

    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(DEVANAGARI_PRETOKENIZE_PATTERN), behavior="isolated"
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(batch_iterator(), trainer=trainer, length=sample_count)

    cls_id = backend.token_to_id("[CLS]")
    sep_id = backend.token_to_id("[SEP]")
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )

    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token=mask_token,
        bos_token="[CLS]",
        eos_token="[SEP]",
        model_max_length=max(max_seq_length, 8192),
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    fast_tokenizer.save_pretrained(save_dir)
    sample_sentence = "नेपालको राजधानी काठमाडौँ हो।"
    sample_pieces = [
        fast_tokenizer.decode([tid])
        for tid in fast_tokenizer.encode(sample_sentence, add_special_tokens=False)
    ]
    print(
        f"[tokenizer] saved to {save_dir} (size={len(fast_tokenizer):,}, "
        f"CLS={fast_tokenizer.cls_token_id}, SEP={fast_tokenizer.sep_token_id}, "
        f"PAD={fast_tokenizer.pad_token_id}, MASK={fast_tokenizer.mask_token_id})",
        flush=True,
    )
    print(
        f"[tokenizer] sample ({len(sample_pieces)} tokens): {sample_pieces}",
        flush=True,
    )
    return fast_tokenizer


def pack_small_dataset(
    raw_dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    block_size: int,
    max_blocks: int | None = None,
) -> Dataset:
    """Single-process fast Rust tokenization & packing for small splits (val/overfit)."""
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    inner_len = block_size - 2
    backend = tokenizer.backend_tokenizer

    stream: list[int] = []
    input_ids: list[list[int]] = []
    batch_size = 2000
    for start in range(0, len(raw_dataset), batch_size):
        texts = [
            text.strip()
            for text in raw_dataset[start : start + batch_size]["text"]
            if text and text.strip()
        ]
        if not texts:
            continue
        for encoding in backend.encode_batch(texts, add_special_tokens=False):
            if encoding.ids:
                stream.extend(encoding.ids)
                stream.append(sep_id)
        while len(stream) >= inner_len:
            chunk = stream[:inner_len]
            del stream[:inner_len]
            input_ids.append([cls_id, *chunk, sep_id])
            if max_blocks is not None and len(input_ids) >= max_blocks:
                break
        if max_blocks is not None and len(input_ids) >= max_blocks:
            break

    attention_mask = [[1] * block_size for _ in range(len(input_ids))]
    return Dataset.from_dict({"input_ids": input_ids, "attention_mask": attention_mask})


def pack_texts_iterator(
    texts_iter,
    tokenizer: PreTrainedTokenizerFast,
    block_size: int,
    max_blocks: int,
) -> Dataset:
    """Pack texts from an iterator into up to max_blocks fixed-length sequences."""
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    inner_len = block_size - 2
    backend = tokenizer.backend_tokenizer

    stream: list[int] = []
    input_ids: list[list[int]] = []
    buf: list[str] = []

    def flush_buf():
        if not buf:
            return
        for encoding in backend.encode_batch(buf, add_special_tokens=False):
            if encoding.ids:
                stream.extend(encoding.ids)
                stream.append(sep_id)
        buf.clear()
        while len(stream) >= inner_len and len(input_ids) < max_blocks:
            chunk = stream[:inner_len]
            del stream[:inner_len]
            input_ids.append([cls_id, *chunk, sep_id])

    for text in texts_iter:
        if text and (stripped := text.strip()):
            buf.append(stripped)
            if len(buf) >= 1000:
                flush_buf()
                if len(input_ids) >= max_blocks:
                    break
    if len(input_ids) < max_blocks:
        flush_buf()

    attention_mask = [[1] * block_size for _ in range(len(input_ids))]
    return Dataset.from_dict({"input_ids": input_ids, "attention_mask": attention_mask})


def iter_parquet_texts(
    shards: list[dict[str, str]],
    rng: np.random.Generator,
    chunk_rows: int = 256,
):
    """Yield shuffled batches of non-empty strings from local Parquet shards."""
    while True:
        order = rng.permutation(len(shards))
        for idx in order:
            shard = shards[int(idx)]
            pf = pq.ParquetFile(shard["path"])
            col = shard["column"]
            rg_order = rng.permutation(pf.num_row_groups)
            for rg_idx in rg_order:
                table = pf.read_row_group(int(rg_idx), columns=[col])
                values = table.column(0).to_pylist()
                if not values:
                    continue
                row_perm = rng.permutation(len(values))
                for start in range(0, len(row_perm), chunk_rows):
                    batch_idx = row_perm[start : start + chunk_rows]
                    texts = [
                        stripped
                        for i in batch_idx
                        if (val := values[int(i)]) and (stripped := str(val).strip())
                    ]
                    if texts:
                        yield texts


class ParquetMixedMLMDataset(IterableDataset):
    """Stream-tokenize and pack mixed local Parquet corpora directly (zero Arrow copy).

    Interleaves primary (e.g. IRIIS Nepali news) and replay (e.g. CC-100 Nepali)
    shards at a target token-block ratio per worker so every step sees both domains
    while keeping disk usage ~4x smaller than uncompressed Arrow caches.
    """

    def __init__(
        self,
        primary_shards: list[dict[str, str]],
        replay_shards: list[dict[str, str]],
        tokenizer_dir: str | Path,
        block_size: int,
        replay_ratio: float = 0.15,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        start_epoch_offset: int = 0,
    ) -> None:
        super().__init__()
        self.primary_shards = primary_shards
        self.replay_shards = replay_shards
        self.tokenizer_dir = str(tokenizer_dir)
        self.block_size = block_size
        self.replay_ratio = replay_ratio
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.start_epoch_offset = start_epoch_offset

    @staticmethod
    def _assign_shards(
        shards: list[dict[str, str]], shard_id: int, total_shards: int
    ) -> list[dict[str, str]]:
        assigned = shards[shard_id::total_shards]
        return assigned if assigned else list(shards)

    def __iter__(self):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1

        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        primary_assigned = self._assign_shards(
            self.primary_shards, shard_id, total_shards
        )
        replay_assigned = (
            self._assign_shards(self.replay_shards, shard_id, total_shards)
            if self.replay_shards
            else []
        )

        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.tokenizer_dir)
        backend = tokenizer.backend_tokenizer
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        inner_len = self.block_size - 2
        ones = [1] * self.block_size

        base_seed = self.seed + self.start_epoch_offset * 1009 + shard_id * 97
        primary_rng = np.random.default_rng(base_seed)
        replay_rng = np.random.default_rng(base_seed + 13_337)
        mix_rng = np.random.default_rng(base_seed + 99_991)

        primary_gen = iter_parquet_texts(primary_assigned, primary_rng)
        replay_gen = (
            iter_parquet_texts(replay_assigned, replay_rng)
            if replay_assigned
            else None
        )

        primary_stream: list[int] = []
        replay_stream: list[int] = []

        def next_block(gen, stream: list[int]) -> dict[str, list[int]]:
            while len(stream) < inner_len:
                texts = next(gen)
                for encoding in backend.encode_batch(texts, add_special_tokens=False):
                    if encoding.ids:
                        stream.extend(encoding.ids)
                        stream.append(sep_id)
            chunk = stream[:inner_len]
            del stream[:inner_len]
            return {"input_ids": [cls_id, *chunk, sep_id], "attention_mask": ones}

        while True:
            use_replay = (
                replay_gen is not None and float(mix_rng.random()) < self.replay_ratio
            )
            if use_replay:
                yield next_block(replay_gen, replay_stream)
            else:
                yield next_block(primary_gen, primary_stream)


def prepare_iriis_cc100_parquet(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerFast,
    prepared_data_dir: Path,
) -> dict:
    """Download Parquet shards directly for IRIIS + CC-100 (~9.5 GB total, zero Arrow copy)."""
    print(
        f"[data] downloading {IRIIS_HF_DATASET} train Parquet shards (46 files, ~8.2 GB) ...",
        flush=True,
    )
    iriis_dir = Path(
        snapshot_download(
            repo_id=IRIIS_HF_DATASET,
            repo_type="dataset",
            allow_patterns=[
                "data/train-*.parquet",
                "data/test-00000-of-*.parquet",
            ],
        )
    )
    print(
        f"[data] downloading {DEFAULT_HF_DATASET} train+val Parquet shards (~1.1 GB) ...",
        flush=True,
    )
    cc100_dir = Path(
        snapshot_download(
            repo_id=DEFAULT_HF_DATASET,
            repo_type="dataset",
            allow_patterns=[
                "data/train-*.parquet",
                "data/validation-*.parquet",
            ],
        )
    )

    iriis_train = sorted((iriis_dir / "data").glob("train-*.parquet"))
    iriis_val = sorted((iriis_dir / "data").glob("test-00000-of-*.parquet"))
    cc100_train = sorted((cc100_dir / "data").glob("train-*.parquet"))
    cc100_val = sorted((cc100_dir / "data").glob("validation-*.parquet"))

    if not iriis_train or not cc100_train:
        raise RuntimeError(
            f"Missing Parquet shards: iriis={len(iriis_train)}, cc100={len(cc100_train)}"
        )

    primary_shards = [{"path": str(p), "column": "Article"} for p in iriis_train]
    replay_shards = [{"path": str(p), "column": "text"} for p in cc100_train]

    # Build a balanced validation set (half IRIIS news, half CC-100 general web).
    half_val = max(1, args.max_eval_blocks // 2)
    print(
        f"[data] packing balanced validation blocks ({half_val} IRIIS + {half_val} CC-100) ...",
        flush=True,
    )

    def first_texts(parquet_paths: list[Path], column: str, limit: int = 15_000):
        emitted = 0
        for p in parquet_paths:
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=1024, columns=[column]):
                for val in batch.column(0).to_pylist():
                    if val:
                        yield str(val)
                        emitted += 1
                        if emitted >= limit:
                            return

    val_iriis = pack_texts_iterator(
        first_texts(iriis_val or iriis_train[:1], "Article"),
        tokenizer,
        args.max_seq_length,
        half_val,
    )
    val_cc100 = pack_texts_iterator(
        first_texts(cc100_val or cc100_train[:1], "text"),
        tokenizer,
        args.max_seq_length,
        args.max_eval_blocks - len(val_iriis),
    )
    eval_blocks = Dataset.from_dict(
        {
            "input_ids": list(val_iriis["input_ids"]) + list(val_cc100["input_ids"]),
            "attention_mask": list(val_iriis["attention_mask"])
            + list(val_cc100["attention_mask"]),
        }
    )
    eval_blocks.save_to_disk(str(prepared_data_dir / "eval_blocks"))

    # Estimate total blocks across IRIIS + CC-100 quickly from 1 sample shard each.
    iriis_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in iriis_train)
    cc100_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in cc100_train)
    sample_iriis_blocks = pack_texts_iterator(
        first_texts(iriis_train[:1], "Article", limit=2000),
        tokenizer,
        args.max_seq_length,
        50_000,
    )
    est_iriis_blocks = int(round(iriis_rows * (len(sample_iriis_blocks) / 2000.0)))
    sample_cc100_blocks = pack_texts_iterator(
        first_texts(cc100_train[:1], "text", limit=2000),
        tokenizer,
        args.max_seq_length,
        50_000,
    )
    est_cc100_blocks = int(round(cc100_rows * (len(sample_cc100_blocks) / 2000.0)))
    est_total_blocks = max(1, est_iriis_blocks + est_cc100_blocks)

    print(
        f"[data] IRIIS={iriis_rows:,} articles (~{est_iriis_blocks * args.max_seq_length / 1e9:.2f}B tok) + "
        f"CC-100={cc100_rows:,} rows (~{est_cc100_blocks * args.max_seq_length / 1e9:.2f}B tok) | "
        f"mix={int((1 - args.replay_ratio) * 100)}/{int(args.replay_ratio * 100)} | "
        f"val={len(eval_blocks):,} blocks",
        flush=True,
    )
    return {
        "mode": "parquet_mixed",
        "primary_shards": primary_shards,
        "replay_shards": replay_shards,
        "replay_ratio": args.replay_ratio,
        "estimated_train_blocks": est_total_blocks,
        "raw_train_rows": iriis_rows + cc100_rows,
        "eval_blocks": len(eval_blocks),
    }


def estimate_total_blocks(
    raw_dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    block_size: int,
    sample_size: int = 2000,
) -> int:
    """Estimate packed block count from a quick sample (~0.1s) to calibrate max_steps."""
    count = min(len(raw_dataset), sample_size)
    if count == 0:
        return 1
    sample_packed = pack_small_dataset(
        raw_dataset.select(range(count)), tokenizer, block_size
    )
    blocks_per_row = max(len(sample_packed) / count, 1.0 / max(1, count))
    return max(1, int(round(len(raw_dataset) * blocks_per_row)))


class PackedMLMDataset(IterableDataset):
    """On-the-fly streaming tokenizer & sequence packer over a memory-mapped Arrow split.

    Avoids up-front multi-process tokenization (no fork deadlocks, <1 min startup)
    while keeping GPUs 100% saturated via DataLoader workers.
    """

    def __init__(
        self,
        raw_dataset_dir: str | Path,
        tokenizer_dir: str | Path,
        block_size: int,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        start_epoch_offset: int = 0,
        chunk_rows: int = 512,
    ) -> None:
        super().__init__()
        self.raw_dataset_dir = str(raw_dataset_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.block_size = block_size
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.start_epoch_offset = start_epoch_offset
        self.chunk_rows = chunk_rows

    def __iter__(self):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1

        total_shards = self.world_size * num_workers
        shard_id = self.rank * num_workers + worker_id

        raw_ds = load_from_disk(self.raw_dataset_dir)
        num_rows = len(raw_ds)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.tokenizer_dir)
        backend = tokenizer.backend_tokenizer
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        inner_len = self.block_size - 2
        ones = [1] * self.block_size

        epoch = self.start_epoch_offset
        stream: list[int] = []
        while True:
            rng = np.random.default_rng(self.seed + epoch)
            perm = rng.permutation(num_rows)
            shard_indices = perm[shard_id::total_shards]

            for offset in range(0, len(shard_indices), self.chunk_rows):
                idx_batch = shard_indices[offset : offset + self.chunk_rows].tolist()
                texts = [
                    text.strip()
                    for text in raw_ds[idx_batch]["text"]
                    if text and text.strip()
                ]
                if not texts:
                    continue
                for encoding in backend.encode_batch(texts, add_special_tokens=False):
                    if encoding.ids:
                        stream.extend(encoding.ids)
                        stream.append(sep_id)
                while len(stream) >= inner_len:
                    chunk = stream[:inner_len]
                    del stream[:inner_len]
                    yield {
                        "input_ids": [cls_id, *chunk, sep_id],
                        "attention_mask": ones,
                    }
            epoch += 1


class TimeLimitCallback(TrainerCallback):
    """Stop training cleanly before the wall-clock budget expires (DDP-safe)."""

    def __init__(self, deadline_monotonic: float) -> None:
        self.deadline_monotonic = deadline_monotonic
        self.stopped_by_time_limit = False

    def _deadline_reached(self) -> bool:
        reached = time.monotonic() >= self.deadline_monotonic
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = (
                torch.device(f"cuda:{torch.cuda.current_device()}")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            flag = torch.tensor(int(reached), dtype=torch.int32, device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            return bool(flag.item())
        return reached

    def on_step_end(self, args, state, control, **kwargs):
        if self._deadline_reached():
            self.stopped_by_time_limit = True
            control.should_save = True
            control.should_training_stop = True
            if is_main_process():
                print(
                    f"[timer] time budget reached at step {state.global_step}; "
                    "saving resumable checkpoint and stopping cleanly.",
                    flush=True,
                )
        return control


def find_latest_checkpoint(path: Path) -> Path:
    """Resolve a Trainer checkpoint directory from an output dir or checkpoint dir."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Resume path does not exist: {resolved}")
    if (resolved / "trainer_state.json").is_file():
        return resolved

    candidates: list[Path] = []
    for search_root in (resolved / "checkpoints", resolved):
        if not search_root.is_dir():
            continue
        for child in search_root.iterdir():
            if (
                child.is_dir()
                and child.name.startswith("checkpoint-")
                and (child / "trainer_state.json").is_file()
            ):
                candidates.append(child)
    if not candidates:
        raise FileNotFoundError(
            f"No resumable Trainer checkpoint (checkpoint-*/trainer_state.json) found under {resolved}"
        )

    def step_number(ckpt: Path) -> int:
        try:
            return int(ckpt.name.rsplit("-", 1)[-1])
        except ValueError:
            return -1

    return max(candidates, key=step_number)


def find_tokenizer_dir(resume_path: Path, checkpoint_dir: Path) -> Path:
    """Locate the saved tokenizer directory associated with a resume run."""
    for candidate in (resume_path, checkpoint_dir, checkpoint_dir.parent.parent):
        if (candidate / "tokenizer.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find tokenizer.json in {resume_path} or {checkpoint_dir}"
    )


def prepare_transferred_model(
    source_model_id: str,
    tokenizer: PreTrainedTokenizerFast,
    args: argparse.Namespace,
    save_dir: Path,
) -> Path:
    """Transfer transformer layers + mean-subtoken embeddings from a pretrained ModernBERT (e.g. mmBERT)."""
    print(
        f"[transfer] loading source model & tokenizer from {source_model_id} ...",
        flush=True,
    )
    src_tok = AutoTokenizer.from_pretrained(source_model_id)
    src_model = AutoModelForMaskedLM.from_pretrained(
        source_model_id,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )

    # Clone source config verbatim to preserve exact RoPE frequencies (e.g. local_rope_theta=160000),
    # layer_types, norm_eps, and hidden activation, updating only vocab/special-token fields.
    dst_config = copy.deepcopy(src_model.config)
    vocab_size = round_up_multiple(max(args.vocab_size, len(tokenizer)), 64)
    dst_config.vocab_size = vocab_size
    dst_config.pad_token_id = tokenizer.pad_token_id
    dst_config.bos_token_id = tokenizer.cls_token_id
    dst_config.cls_token_id = tokenizer.cls_token_id
    dst_config.eos_token_id = tokenizer.sep_token_id
    dst_config.sep_token_id = tokenizer.sep_token_id
    dst_config.mask_token_id = tokenizer.mask_token_id
    dst_config.sparse_prediction = args.sparse_prediction
    if hasattr(dst_config, "reference_compile"):
        dst_config.reference_compile = False

    dst_model = AutoModelForMaskedLM.from_config(
        dst_config, attn_implementation="sdpa"
    )

    # 1. Copy every shape-matching tensor (all 22 transformer layers, norms, MLM head).
    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    copied_tensors = 0
    for key, tensor in src_sd.items():
        if key in dst_sd and dst_sd[key].shape == tensor.shape:
            dst_sd[key].copy_(tensor)
            copied_tensors += 1
    dst_model.load_state_dict(dst_sd, strict=True)

    # 2. Mean-subtoken vocabulary transfer for tok_embeddings (+ decoder.bias if present).
    src_emb = src_model.get_input_embeddings().weight.detach().float()
    dst_emb = dst_model.get_input_embeddings().weight.detach().float().clone()
    has_bias = (
        hasattr(src_model, "decoder")
        and getattr(src_model.decoder, "bias", None) is not None
        and hasattr(dst_model, "decoder")
        and getattr(dst_model.decoder, "bias", None) is not None
    )
    src_bias = src_model.decoder.bias.detach().float() if has_bias else None
    dst_bias = dst_model.decoder.bias.detach().float().clone() if has_bias else None

    target_norm = float(src_emb.norm(dim=-1).mean().item())
    global_mean_emb = src_emb.mean(dim=0)
    global_mean_bias = float(src_bias.mean().item()) if src_bias is not None else 0.0

    # Initialize all rows (including any rounding padding slots) with global mean
    dst_emb[:] = global_mean_emb.unsqueeze(0)
    if dst_bias is not None:
        dst_bias.fill_(global_mean_bias)

    special_map: dict[int, int] = {}
    for dst_id, src_id in [
        (
            tokenizer.cls_token_id,
            src_tok.cls_token_id if src_tok.cls_token_id is not None else src_tok.bos_token_id,
        ),
        (
            tokenizer.sep_token_id,
            src_tok.sep_token_id if src_tok.sep_token_id is not None else src_tok.eos_token_id,
        ),
        (tokenizer.pad_token_id, src_tok.pad_token_id),
        (tokenizer.unk_token_id, src_tok.unk_token_id),
        (tokenizer.mask_token_id, src_tok.mask_token_id),
    ]:
        if dst_id is not None and src_id is not None:
            special_map[int(dst_id)] = int(src_id)

    src_vocab = src_tok.get_vocab()
    n_special = n_exact = n_mean = n_fallback = 0

    for tid in range(len(tokenizer)):
        if tid in special_map:
            sid = special_map[tid]
            dst_emb[tid] = src_emb[sid]
            if dst_bias is not None and src_bias is not None:
                dst_bias[tid] = src_bias[sid]
            n_special += 1
            continue

        tok_str = tokenizer.convert_ids_to_tokens(tid)
        if not tok_str:
            n_fallback += 1
            continue

        if tok_str in src_vocab:
            sid = src_vocab[tok_str]
            dst_emb[tid] = src_emb[sid]
            if dst_bias is not None and src_bias is not None:
                dst_bias[tid] = src_bias[sid]
            n_exact += 1
            continue

        piece_text = tok_str.replace("▁", " ")
        sub_ids = src_tok.encode(piece_text, add_special_tokens=False)
        if sub_ids:
            vec = src_emb[sub_ids].mean(dim=0)
            if len(sub_ids) > 1:
                vec = vec * (target_norm / vec.norm().clamp(min=1e-6))
            dst_emb[tid] = vec
            if dst_bias is not None and src_bias is not None:
                dst_bias[tid] = src_bias[sub_ids].mean()
            n_mean += 1
        else:
            n_fallback += 1

    with torch.no_grad():
        dst_model.get_input_embeddings().weight.copy_(dst_emb)
        if dst_bias is not None:
            dst_model.decoder.bias.copy_(dst_bias)
    dst_model.tie_weights()

    print(
        f"[transfer] copied {copied_tensors} body/head tensors | "
        f"embeddings ({vocab_size:,}x{dst_emb.shape[1]}): "
        f"special={n_special}, exact={n_exact:,}, mean_subtoken={n_mean:,}, fallback={n_fallback:,} | "
        f"mean_norm={dst_emb[:len(tokenizer)].norm(dim=-1).mean().item():.4f} (src={target_norm:.4f})",
        flush=True,
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    dst_model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    del src_model, dst_model
    return save_dir


def build_modernbert_model(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerFast,
    config_dir: Path | None = None,
    init_weights_dir: Path | None = None,
):
    """Instantiate ModernBERT from scratch, from an existing config, or warm-started weights."""
    if init_weights_dir is not None:
        config = ModernBertConfig.from_pretrained(init_weights_dir)
        config.sparse_prediction = args.sparse_prediction
        model = AutoModelForMaskedLM.from_pretrained(
            init_weights_dir,
            config=config,
            attn_implementation=args.attn_implementation,
        )
        return model, config

    if config_dir is not None and (config_dir / "config.json").is_file():
        config = ModernBertConfig.from_pretrained(config_dir)
        config.sparse_prediction = args.sparse_prediction
    else:
        vocab_size = round_up_multiple(max(args.vocab_size, len(tokenizer)), 64)
        config_kwargs = {
            "vocab_size": vocab_size,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_hidden_layers": args.num_hidden_layers,
            "num_attention_heads": args.num_attention_heads,
            "max_position_embeddings": max(args.max_seq_length, 8192),
            "local_attention": 128,
            "attention_bias": False,
            "mlp_bias": False,
            "norm_bias": False,
            "decoder_bias": True,
            "attention_dropout": 0.0,
            "mlp_dropout": 0.0,
            "embedding_dropout": 0.0,
            "sparse_prediction": args.sparse_prediction,
            "pad_token_id": tokenizer.pad_token_id,
            "bos_token_id": tokenizer.cls_token_id,
            "cls_token_id": tokenizer.cls_token_id,
            "eos_token_id": tokenizer.sep_token_id,
            "sep_token_id": tokenizer.sep_token_id,
        }
        cfg_params = inspect.signature(ModernBertConfig.__init__).parameters
        if "reference_compile" in cfg_params:
            config_kwargs["reference_compile"] = False
        config = ModernBertConfig(**config_kwargs)

    model = AutoModelForMaskedLM.from_config(
        config, attn_implementation=args.attn_implementation
    )
    return model, config


def resolve_precision(args: argparse.Namespace) -> tuple[bool, bool]:
    """Select bf16 on Ampere+ GPUs and fp16 on Turing/Volta (Tesla T4)."""
    if not torch.cuda.is_available() or args.no_mixed_precision:
        return False, False
    if args.bf16:
        return False, True
    if args.fp16:
        return True, False
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return False, True
    return True, False


def build_trainer(
    model,
    training_args: TrainingArguments,
    data_collator: DataCollatorForLanguageModeling,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    callbacks: list[TrainerCallback],
) -> Trainer:
    """Create a Trainer compatible with both transformers v4.48+ and v5.x."""
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "data_collator": data_collator,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "callbacks": callbacks,
    }
    init_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in init_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    return Trainer(**trainer_kwargs)


def run_fill_mask_probe(
    model,
    tokenizer: PreTrainedTokenizerFast,
    extra_prompts: list[str] | None = None,
) -> list[dict]:
    """Run a quick Nepali fill-mask sanity check and log top predictions."""
    model.eval()
    device = next(model.parameters()).device
    prompts = [*SAMPLE_PROMPTS, *(extra_prompts or [])]
    results = []
    print("\n[probe] Nepali fill-mask sanity check:", flush=True)
    with torch.no_grad():
        for prompt in prompts:
            encoded = tokenizer(prompt, return_tensors="pt").to(device)
            mask_positions = (encoded["input_ids"] == tokenizer.mask_token_id).nonzero(
                as_tuple=False
            )
            if mask_positions.numel() == 0:
                continue
            mask_idx = int(mask_positions[0, 1].item())
            logits = model(**encoded).logits[0, mask_idx]
            probs = torch.softmax(logits.float(), dim=-1)
            top_probs, top_ids = torch.topk(probs, k=5)
            preds = [
                {
                    "token": tokenizer.decode([int(tok_id)]).strip(),
                    "prob": round(float(prob), 4),
                }
                for tok_id, prob in zip(top_ids.tolist(), top_probs.tolist())
            ]
            formatted = ", ".join(f"{p['token']} ({p['prob']:.3f})" for p in preds)
            print(f"  {prompt} -> {formatted}", flush=True)
            results.append({"prompt": prompt, "predictions": preds})
    return results


def run_overfit_block_probe(
    model,
    train_dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    positions: tuple[int, ...] = (10, 40, 100),
) -> list[dict]:
    """Mask exact token positions inside block 0 (no retokenization) to verify memorization."""
    model.eval()
    device = next(model.parameters()).device
    base_ids = list(train_dataset[0]["input_ids"])
    results = []
    print("\n[overfit-probe] exact token-ID masking on block 0:", flush=True)
    with torch.no_grad():
        for pos in positions:
            if pos >= len(base_ids) - 1:
                continue
            target_id = base_ids[pos]
            masked_ids = list(base_ids)
            masked_ids[pos] = tokenizer.mask_token_id
            input_tensor = torch.tensor([masked_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_tensor)
            logits = model(input_ids=input_tensor, attention_mask=attention_mask).logits[
                0, pos
            ]
            probs = torch.softmax(logits.float(), dim=-1)
            top_probs, top_ids = torch.topk(probs, k=5)
            target_prob = float(probs[target_id].item())
            target_tok = tokenizer.decode([target_id]).strip()
            preds = [
                {
                    "token": tokenizer.decode([int(tok_id)]).strip(),
                    "id": int(tok_id),
                    "prob": round(float(prob), 4),
                }
                for tok_id, prob in zip(top_ids.tolist(), top_probs.tolist())
            ]
            top1_match = preds[0]["id"] == target_id
            formatted = ", ".join(f"{p['token']} ({p['prob']:.3f})" for p in preds)
            print(
                f"  pos={pos} expected={target_tok!r} (id={target_id}, p={target_prob:.4f}, "
                f"top1_hit={top1_match}) -> {formatted}",
                flush=True,
            )
            results.append(
                {
                    "pos": pos,
                    "expected_id": int(target_id),
                    "expected_token": target_tok,
                    "expected_prob": round(target_prob, 4),
                    "top1_hit": top1_match,
                    "predictions": preds,
                }
            )
    return results


def run_training(args: argparse.Namespace) -> None:
    """Load prepared data and tokenizer, run ModernBERT MLM training, eval, and save."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prep_root = Path(args.prepared_data_dir)
    prep_meta = json.loads((prep_root / "prep_meta.json").read_text(encoding="utf-8"))

    tokenizer = PreTrainedTokenizerFast.from_pretrained(output_dir)
    eval_dataset = load_from_disk(str(prep_root / "eval_blocks"))
    if len(eval_dataset) > args.max_eval_blocks:
        eval_dataset = eval_dataset.select(range(args.max_eval_blocks))

    resume_checkpoint: Path | None = None
    init_weights_dir: Path | None = None
    resume_global_step = 0
    if args.resume_from:
        resume_checkpoint = find_latest_checkpoint(Path(args.resume_from))
        state_file = resume_checkpoint / "trainer_state.json"
        if state_file.is_file():
            resume_global_step = int(
                json.loads(state_file.read_text(encoding="utf-8")).get("global_step", 0)
            )
    elif args.transferred_init_dir:
        init_weights_dir = Path(args.transferred_init_dir).expanduser().resolve()
    elif args.init_from:
        init_weights_dir = Path(args.init_from).expanduser().resolve()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_streaming = args.overfit_blocks is None
    if not is_streaming:
        train_dataset = load_from_disk(str(prep_root / "train_overfit_blocks"))
        eval_dataset = train_dataset
        estimated_train_blocks = len(train_dataset)
    else:
        estimated_train_blocks = int(prep_meta["estimated_train_blocks"])
        epoch_offset = (
            resume_global_step
            if resume_checkpoint is not None
            else (1 if (args.init_from and not args.transferred_init_dir) else 0)
        )
        if prep_meta.get("mode") == "parquet_mixed":
            train_dataset = ParquetMixedMLMDataset(
                primary_shards=prep_meta["primary_shards"],
                replay_shards=prep_meta["replay_shards"],
                tokenizer_dir=output_dir,
                block_size=args.max_seq_length,
                replay_ratio=float(prep_meta.get("replay_ratio", args.replay_ratio)),
                seed=args.seed,
                rank=rank,
                world_size=world_size,
                start_epoch_offset=epoch_offset,
            )
        else:
            train_dataset = PackedMLMDataset(
                raw_dataset_dir=prep_root / "raw_train",
                tokenizer_dir=output_dir,
                block_size=args.max_seq_length,
                seed=args.seed,
                rank=rank,
                world_size=world_size,
                start_epoch_offset=epoch_offset,
            )

    model, config = build_modernbert_model(
        args,
        tokenizer,
        config_dir=resume_checkpoint,
        init_weights_dir=init_weights_dir,
    )
    use_fp16, use_bf16 = resolve_precision(args)
    eff_batch = args.batch_size * args.grad_accum_steps * world_size
    tokens_per_step = eff_batch * args.max_seq_length
    optim_name = (
        "adamw_torch_fused"
        if torch.cuda.is_available() and args.fused_adamw
        else "adamw_torch"
    )
    use_compile = bool(torch.cuda.is_available() and args.torch_compile)

    if args.max_steps > 0:
        planned_total_steps = args.max_steps
    else:
        steps_per_epoch = max(1, math.ceil(estimated_train_blocks / eff_batch))
        planned_total_steps = max(1, steps_per_epoch * args.epochs)
    effective_max_steps = planned_total_steps if is_streaming else args.max_steps

    lr_scheduler_kwargs: dict[str, object] | None = None
    if args.lr_scheduler_type == "warmup_stable_decay":
        decay_steps = max(
            1,
            min(
                int(planned_total_steps * args.decay_ratio),
                max(1, planned_total_steps - args.warmup_steps),
            ),
        )
        lr_scheduler_kwargs = {
            "num_decay_steps": decay_steps,
            "decay_type": "cosine",
        }

    remaining_seconds = (
        float("inf")
        if args.max_run_minutes <= 0
        else max(60.0, args.deadline_epoch - time.time())
    )
    if is_main_process():
        gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
        print(
            f"[train] ModernBERT-base ({model.num_parameters():,} params) on "
            f"{world_size}x {gpu_name} | precision={'bf16' if use_bf16 else 'fp16' if use_fp16 else 'fp32'} "
            f"| attn={args.attn_implementation} | sparse_pred={config.sparse_prediction} "
            f"| optim={optim_name} | compile={use_compile} | sched={args.lr_scheduler_type} "
            f"| streaming_pack={is_streaming}",
            flush=True,
        )
        if resume_checkpoint is not None:
            print(
                f"[resume] continuing from {resume_checkpoint} (step {resume_global_step})",
                flush=True,
            )
        elif args.transferred_init_dir:
            print(
                f"[transfer] starting from transferred {args.transfer_from} weights ({init_weights_dir})",
                flush=True,
            )
        elif init_weights_dir is not None:
            print(
                f"[continue] warm-starting weights & tokenizer from {init_weights_dir}",
                flush=True,
            )
        budget_text = (
            "unlimited"
            if not math.isfinite(remaining_seconds)
            else f"{remaining_seconds / 60:.1f} min remaining"
        )
        print(
            f"[train] batch={args.batch_size} x accum={args.grad_accum_steps} x "
            f"gpus={world_size} = {eff_batch} seqs ({tokens_per_step:,} tokens/step) | "
            f"est_blocks={estimated_train_blocks:,} | planned_steps={planned_total_steps:,} | "
            f"budget={budget_text}",
            flush=True,
        )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=args.mlm_probability,
    )

    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ta_kwargs = {
        "output_dir": str(checkpoints_dir),
        "num_train_epochs": args.epochs,
        "max_steps": effective_max_steps,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "optim": optim_name,
        "learning_rate": args.learning_rate,
        "adam_beta1": args.adam_beta1,
        "adam_beta2": args.adam_beta2,
        "adam_epsilon": args.adam_epsilon,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "lr_scheduler_type": args.lr_scheduler_type,
        "max_grad_norm": 1.0,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "torch_compile": use_compile,
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_steps,
        "save_strategy": "steps" if args.save_steps > 0 else "no",
        "save_steps": max(1, args.save_steps),
        "save_total_limit": 1,
        "prediction_loss_only": True,
        "dataloader_num_workers": args.dataloader_workers,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "dataloader_persistent_workers": args.dataloader_workers > 0,
        "ddp_find_unused_parameters": False,
        "ignore_data_skip": True,
        "report_to": "none",
        "seed": args.seed,
    }
    if is_streaming:
        ta_kwargs["accelerator_config"] = {
            "dispatch_batches": False,
            "split_batches": False,
        }
    if lr_scheduler_kwargs is not None:
        ta_kwargs["lr_scheduler_kwargs"] = lr_scheduler_kwargs
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "activation_checkpointing" in ta_params:
        ta_kwargs["activation_checkpointing"] = args.gradient_checkpointing
    else:
        ta_kwargs["gradient_checkpointing"] = args.gradient_checkpointing
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = "steps"
    else:
        ta_kwargs["evaluation_strategy"] = "steps"

    training_args = TrainingArguments(**ta_kwargs)

    deadline_monotonic = time.monotonic() + remaining_seconds
    time_limit_cb = TimeLimitCallback(deadline_monotonic)

    trainer = build_trainer(
        model=model,
        training_args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        callbacks=[time_limit_cb],
    )

    train_started = time.monotonic()
    train_result = trainer.train(
        resume_from_checkpoint=(
            str(resume_checkpoint) if resume_checkpoint is not None else None
        )
    )
    train_elapsed = time.monotonic() - train_started

    # Ensure a resumable checkpoint exists at the final step even if training
    # stopped before save_steps (e.g., max_steps or epoch end).
    latest_checkpoint: Path | None = None
    try:
        latest_checkpoint = find_latest_checkpoint(checkpoints_dir)
    except FileNotFoundError:
        latest_checkpoint = None
    expected_ckpt = (checkpoints_dir / f"checkpoint-{trainer.state.global_step}").resolve()
    if args.save_steps > 0 and (
        latest_checkpoint is None or latest_checkpoint.resolve() != expected_ckpt
    ):
        trainer._save_checkpoint(trainer.model, trial=None)
        if trainer.is_world_process_zero():
            for child in checkpoints_dir.iterdir():
                if (
                    child.is_dir()
                    and child.name.startswith("checkpoint-")
                    and child.resolve() != expected_ckpt
                ):
                    shutil.rmtree(child, ignore_errors=True)
        latest_checkpoint = (
            expected_ckpt if expected_ckpt.is_dir() else latest_checkpoint
        )

    eval_metrics = trainer.evaluate()
    eval_loss = float(eval_metrics.get("eval_loss", float("nan")))
    eval_ppl = (
        math.exp(eval_loss) if math.isfinite(eval_loss) and eval_loss < 20 else None
    )

    if trainer.is_world_process_zero():
        print(
            f"\n[save] saving ModernBERT model and tokenizer to {output_dir} ...",
            flush=True,
        )
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        unwrapped = (
            trainer.model.module
            if hasattr(trainer.model, "module")
            else trainer.model
        )
        probe_results = run_fill_mask_probe(unwrapped, tokenizer)
        overfit_probe_results = (
            run_overfit_block_probe(unwrapped, train_dataset, tokenizer)
            if args.overfit_blocks is not None
            else None
        )

        saved_ckpt_rel = None
        try:
            final_ckpt = find_latest_checkpoint(checkpoints_dir)
            saved_ckpt_rel = final_ckpt.relative_to(output_dir.resolve()).as_posix()
        except FileNotFoundError:
            pass

        summary = {
            "architecture": "ModernBertForMaskedLM",
            "num_parameters": int(unwrapped.num_parameters()),
            "vocab_size": int(config.vocab_size),
            "max_seq_length": args.max_seq_length,
            "dataset_source": args.dataset_source,
            "dataset_portion": args.dataset_portion,
            "train_blocks": estimated_train_blocks,
            "eval_blocks": len(eval_dataset),
            "global_step": int(trainer.state.global_step),
            "approx_tokens_seen": int(trainer.state.global_step) * tokens_per_step,
            "stopped_by_time_limit": time_limit_cb.stopped_by_time_limit,
            "resumed_from": str(resume_checkpoint) if resume_checkpoint else None,
            "init_from": str(init_weights_dir) if args.init_from else None,
            "transfer_from": args.transfer_from,
            "tokenizer_path": args.tokenizer_path,
            "latest_checkpoint": saved_ckpt_rel,
            "train_elapsed_minutes": round(train_elapsed / 60.0, 2),
            "train_loss": train_result.training_loss,
            "eval_loss": eval_loss,
            "eval_perplexity": round(eval_ppl, 2) if eval_ppl is not None else None,
            "fill_mask_probe": probe_results,
            "overfit_block_probe": overfit_probe_results,
        }
        summary_path = output_dir / "training_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"[done] steps={summary['global_step']} | "
            f"tokens≈{summary['approx_tokens_seen'] / 1e6:.1f}M | "
            f"train_loss={summary['train_loss']:.4f} | "
            f"eval_loss={eval_loss:.4f} | eval_ppl={summary['eval_perplexity']} | "
            f"checkpoint={saved_ckpt_rel}",
            flush=True,
        )

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent / "configs" / "modernbert-base-ne.yaml"
)


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML config mapping CLI argument names to values."""
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args(raw_argv)
    config_path = (
        Path(pre_args.config).expanduser() if pre_args.config else DEFAULT_CONFIG_PATH
    )
    config_values = load_yaml_config(config_path)

    parser = argparse.ArgumentParser(
        description="Pretrain ModernBERT-base from scratch for Nepali (CC-100)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(config_path),
        help=(
            "Path to a YAML config file (default: "
            f"{DEFAULT_CONFIG_PATH.relative_to(Path(__file__).resolve().parent)})."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="modernbert-base-ne",
        help="Directory where final model, tokenizer, and metrics are saved.",
    )
    parser.add_argument(
        "--dataset-source",
        type=str,
        default="iriis+cc100",
        help=(
            f"Hugging Face dataset ID (default: {DEFAULT_HF_DATASET}), "
            "'iriis+cc100' for mixed IRIIS Nepali-Text-Corpus + CC-100 replay "
            "(direct Parquet streaming, low disk), or 'cc100-raw'."
        ),
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=0.15,
        help="Fraction of packed blocks sampled from CC-100 replay in 'iriis+cc100' mode.",
    )
    parser.add_argument(
        "--dataset-portion",
        type=str,
        default="25%",
        help="Portion of the training split to prepare (e.g. '25%%', '100%%').",
    )
    parser.add_argument("--max-val-examples", type=int, default=20_000)
    parser.add_argument("--max-eval-blocks", type=int, default=1500)
    parser.add_argument("--vocab-size", type=int, default=50_368)
    parser.add_argument("--tokenizer-min-frequency", type=int, default=2)
    parser.add_argument("--tokenizer-max-samples", type=int, default=500_000)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--intermediate-size", type=int, default=1152)
    parser.add_argument("--num-hidden-layers", type=int, default=22)
    parser.add_argument("--num-attention-heads", type=int, default=12)
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="sdpa",
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Attention backend (default: sdpa).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=30000,
        help="Optional step cap (-1 runs until epochs or --max-run-minutes).",
    )
    parser.add_argument(
        "--max-run-minutes",
        type=float,
        default=0.0,
        help=(
            "Optional wall-clock budget in minutes (including data prep); "
            "training stops cleanly when reached. Set 0 to disable the limit."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.98)
    parser.add_argument("--adam-epsilon", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument(
        "--lr-scheduler-type",
        type=str,
        default="warmup_stable_decay",
        choices=["warmup_stable_decay", "constant_with_warmup", "cosine", "linear"],
    )
    parser.add_argument(
        "--decay-ratio",
        type=float,
        default=0.15,
        help="Fraction of total steps used for cosine decay in warmup_stable_decay.",
    )
    parser.add_argument(
        "--sparse-prediction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute MLM logits/loss only on masked tokens (~70%% less LM-head compute/VRAM).",
    )
    parser.add_argument(
        "--fused-adamw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use adamw_torch_fused CUDA kernel on GPU.",
    )
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable torch.compile on GPU (use --no-torch-compile to disable).",
    )
    parser.add_argument(
        "--mlm-probability",
        type=float,
        default=0.30,
        help="Masking rate (ModernBERT uses 0.30 vs RoBERTa's 0.15).",
    )
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=2000,
        help=(
            "Save a resumable Trainer checkpoint (weights + optimizer + scheduler + RNG) "
            "every N steps and on time-limit exit (keep latest 1). Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help=(
            "Path to a previous output dir (e.g. modernbert-base-ne) or checkpoint-* dir "
            "to resume training from with the same tokenizer, optimizer, and LR schedule."
        ),
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help=(
            "Path to a previously trained model+tokenizer dir to continue pretraining "
            "from with a fresh optimizer and LR schedule (e.g. after a decayed run)."
        ),
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="amitness/modernbert-base-ne",
        help=(
            "Path or Hugging Face repo ID of a pre-trained tokenizer to use directly "
            "(default: amitness/modernbert-base-ne)."
        ),
    )
    parser.add_argument(
        "--transfer-from",
        type=str,
        default="jhu-clsp/mmBERT-base",
        help=(
            "Pretrained ModernBERT model ID or local path (e.g. 'jhu-clsp/mmBERT-base') "
            "to transfer transformer layers + mean-subtoken embeddings from."
        ),
    )
    parser.add_argument("--dataloader-workers", type=int, default=2)
    parser.add_argument("--fp16", action="store_true", help="Force FP16 mixed precision.")
    parser.add_argument("--bf16", action="store_true", help="Force BF16 mixed precision.")
    parser.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="Disable mixed precision and train in FP32.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing (useful for >512 sequence lengths).",
    )
    parser.add_argument(
        "--single-gpu",
        action="store_true",
        help="Disable automatic multi-GPU torchrun DDP relaunch.",
    )
    parser.add_argument(
        "--overfit-blocks",
        type=int,
        default=None,
        help=(
            "Restrict training and eval to the first N packed blocks to verify "
            "the model can overfit a single batch."
        ),
    )
    # Internal arguments passed when relaunching under torchrun DDP.
    parser.add_argument("--prepared-data-dir", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--transferred-init-dir", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--deadline-epoch", type=float, default=None, help=argparse.SUPPRESS)

    valid_dests = {action.dest for action in parser._actions if action.dest != "help"}
    unknown_keys = sorted(set(config_values) - valid_dests)
    if unknown_keys:
        raise ValueError(
            f"Unknown config key(s) in {config_path}: {', '.join(unknown_keys)}"
        )
    parser.set_defaults(**config_values)
    return parser.parse_args(raw_argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)

    # Worker path (already prepared, possibly launched under torchrun DDP).
    if args.prepared_data_dir is not None:
        if args.deadline_epoch is None:
            args.deadline_epoch = (
                float("inf")
                if args.max_run_minutes <= 0
                else time.time() + args.max_run_minutes * 60.0
            )
        run_training(args)
        return 0

    # Coordinator path: prepare dataset & tokenizer once on CPU, then launch training.
    deadline_epoch = (
        float("inf")
        if args.max_run_minutes <= 0
        else time.time() + args.max_run_minutes * 60.0
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prep_dir = Path(tempfile.mkdtemp(prefix="modernbert-ne-prep-"))
    try:
        prepared_data_dir = prep_dir / "prepared_data"
        prepared_data_dir.mkdir(parents=True, exist_ok=True)

        if args.dataset_source == "iriis+cc100":
            if args.resume_from:
                resume_path = Path(args.resume_from)
                resume_ckpt = find_latest_checkpoint(resume_path)
                tok_dir = find_tokenizer_dir(resume_path, resume_ckpt)
                print(
                    f"[resume] reusing tokenizer from {tok_dir} and checkpoint {resume_ckpt}",
                    flush=True,
                )
                tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_dir)
                tokenizer.save_pretrained(output_dir)
            elif args.init_from:
                init_path = Path(args.init_from)
                print(
                    f"[continue] reusing tokenizer and weights from {init_path}",
                    flush=True,
                )
                tokenizer = PreTrainedTokenizerFast.from_pretrained(init_path)
                tokenizer.save_pretrained(output_dir)
            elif args.tokenizer_path:
                print(
                    f"[tokenizer] loading pre-trained tokenizer from {args.tokenizer_path}",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
                tokenizer.save_pretrained(output_dir)
            else:
                raise ValueError(
                    "'iriis+cc100' mode expects --tokenizer-path, --init-from, or --resume-from."
                )
            prep_meta = prepare_iriis_cc100_parquet(args, tokenizer, prepared_data_dir)
            (prepared_data_dir / "prep_meta.json").write_text(
                json.dumps(prep_meta, indent=2) + "\n", encoding="utf-8"
            )
        else:
            raw_datasets = load_nepali_corpus(args, prep_dir)
            if args.resume_from:
                resume_path = Path(args.resume_from)
                resume_ckpt = find_latest_checkpoint(resume_path)
                tok_dir = find_tokenizer_dir(resume_path, resume_ckpt)
                print(
                    f"[resume] reusing tokenizer from {tok_dir} and checkpoint {resume_ckpt}",
                    flush=True,
                )
                tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_dir)
                tokenizer.save_pretrained(output_dir)
            elif args.init_from:
                init_path = Path(args.init_from)
                print(
                    f"[continue] reusing tokenizer and weights from {init_path}",
                    flush=True,
                )
                tokenizer = PreTrainedTokenizerFast.from_pretrained(init_path)
                tokenizer.save_pretrained(output_dir)
            elif args.tokenizer_path:
                print(
                    f"[tokenizer] loading pre-trained tokenizer from {args.tokenizer_path}",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
                tokenizer.save_pretrained(output_dir)
            else:
                tokenizer = train_nepali_tokenizer(
                    train_dataset=raw_datasets["train"],
                    vocab_size=args.vocab_size,
                    min_frequency=args.tokenizer_min_frequency,
                    max_samples=args.tokenizer_max_samples,
                    max_seq_length=args.max_seq_length,
                    save_dir=output_dir,
                )

            print("[data] packing validation blocks ...", flush=True)
            eval_blocks = pack_small_dataset(
                raw_datasets["validation"],
                tokenizer,
                block_size=args.max_seq_length,
                max_blocks=args.max_eval_blocks,
            )
            eval_blocks.save_to_disk(str(prepared_data_dir / "eval_blocks"))

            if args.overfit_blocks is not None:
                overfit_blocks = pack_small_dataset(
                    raw_datasets["train"],
                    tokenizer,
                    block_size=args.max_seq_length,
                    max_blocks=args.overfit_blocks,
                )
                overfit_blocks.save_to_disk(
                    str(prepared_data_dir / "train_overfit_blocks")
                )
                estimated_blocks = len(overfit_blocks)
            else:
                estimated_blocks = estimate_total_blocks(
                    raw_datasets["train"], tokenizer, block_size=args.max_seq_length
                )
                print(
                    f"[data] saving memory-mapped train split ({len(raw_datasets['train']):,} rows, "
                    f"est. ~{estimated_blocks:,} packed blocks / "
                    f"~{estimated_blocks * args.max_seq_length / 1e6:.1f}M tokens) "
                    "for on-the-fly tokenization ...",
                    flush=True,
                )
                raw_datasets["train"].save_to_disk(str(prepared_data_dir / "raw_train"))

            (prepared_data_dir / "prep_meta.json").write_text(
                json.dumps(
                    {
                        "mode": "arrow",
                        "estimated_train_blocks": estimated_blocks,
                        "raw_train_rows": len(raw_datasets["train"]),
                        "eval_blocks": len(eval_blocks),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"[data] ready: {len(eval_blocks):,} val blocks | "
                f"streaming on-the-fly tokenization enabled (zero upfront tokenize wait)",
                flush=True,
            )

        transferred_init_dir: Path | None = None
        if args.transfer_from and not args.resume_from and not args.init_from:
            transferred_init_dir = prepare_transferred_model(
                args.transfer_from,
                tokenizer,
                args,
                prep_dir / "transferred_init",
            )

        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if gpu_count > 1 and not args.single_gpu and not is_distributed():
            torchrun_bin = shutil.which("torchrun")
            cmd = (
                [torchrun_bin]
                if torchrun_bin
                else [sys.executable, "-m", "torch.distributed.run"]
            )
            cmd.extend(
                [
                    "--standalone",
                    f"--nproc_per_node={gpu_count}",
                    str(Path(__file__).resolve()),
                    *raw_argv,
                    "--prepared-data-dir",
                    str(prepared_data_dir),
                    "--deadline-epoch",
                    f"{deadline_epoch:.3f}",
                ]
            )
            if transferred_init_dir is not None:
                cmd.extend(["--transferred-init-dir", str(transferred_init_dir)])
            print(
                f"[ddp] launching {gpu_count}-GPU DDP training via torchrun ...",
                flush=True,
            )
            result = subprocess.run(cmd)
            return result.returncode

        args.prepared_data_dir = str(prepared_data_dir)
        args.transferred_init_dir = (
            str(transferred_init_dir) if transferred_init_dir is not None else None
        )
        args.deadline_epoch = deadline_epoch
        run_training(args)
        return 0
    finally:
        shutil.rmtree(prep_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
