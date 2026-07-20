from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

from .config import CONFIG
from .utils_text import normalize_serbian_text


def _iter_normalized_text(dataset) -> Iterable[str]:
    for index in range(len(dataset)):
        text = dataset[index].get(CONFIG.text_column, "")
        normalized = normalize_serbian_text(text)
        if normalized:
            yield normalized


def build_character_vocab(datasets: Iterable) -> dict[str, int]:
    characters: set[str] = set()
    for dataset in datasets:
        for text in _iter_normalized_text(dataset):
            characters.update(text)

    vocab_tokens = sorted(char for char in characters if char != " ")
    if " " in characters:
        vocab_tokens.append("|")
    if not vocab_tokens:
        raise ValueError("Nije moguce napraviti CTC vokabular: train/eval transkripcije su prazne.")
    vocab_tokens.extend(["[UNK]", "[PAD]"])
    return {token: index for index, token in enumerate(vocab_tokens)}


def build_ctc_processor(datasets: Iterable, processor_dir: str | Path) -> Wav2Vec2Processor:
    processor_dir = Path(processor_dir)
    processor_dir.mkdir(parents=True, exist_ok=True)
    vocab = build_character_vocab(datasets)
    vocab_path = processor_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        do_lower_case=False,
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=CONFIG.sampling_rate,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=False,
    )
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    processor.save_pretrained(str(processor_dir))
    return processor
