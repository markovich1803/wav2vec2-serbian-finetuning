from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from tqdm.auto import tqdm
from transformers import AutoProcessor, Wav2Vec2ForCTC

from .config import CONFIG, ensure_dirs
from .data import filter_by_selected_speakers, load_common_voice_split, maybe_limit
from .error_analysis import build_error_analysis, summarize_error_analysis
from .utils_text import normalize_serbian_text


def compute_wer(predictions: list[str], references: list[str]) -> float:
    return float(jiwer_wer(references, predictions))


def compute_cer(predictions: list[str], references: list[str]) -> float:
    return float(jiwer_cer(references, predictions))


def resolve_target_lang(processor, target_lang: str | None) -> str | None:
    if not target_lang or not hasattr(processor, "tokenizer"):
        return target_lang
    vocab = getattr(processor.tokenizer, "vocab", None)
    if not isinstance(vocab, dict) or target_lang in vocab:
        return target_lang
    fallback_map = {
        "srp": "srp-script_latin",
        "sr": "srp-script_latin",
        "serbian": "srp-script_latin",
    }
    fallback = fallback_map.get(target_lang)
    if fallback in vocab:
        return fallback
    candidates = [key for key in vocab if key.startswith("srp")]
    if candidates:
        return sorted(candidates)[0]
    return target_lang


def load_model_and_processor(model_name: str, target_lang: str | None = None):
    processor = AutoProcessor.from_pretrained(model_name)
    target_lang = resolve_target_lang(processor, target_lang)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)

    if target_lang and hasattr(processor, "tokenizer") and hasattr(processor.tokenizer, "set_target_lang"):
        try:
            processor.tokenizer.set_target_lang(target_lang)
        except ValueError:
            print(f"Tokenizer ne podrzava target_lang={target_lang}; nastavljam bez set_target_lang.")
    if target_lang and hasattr(model, "load_adapter"):
        try:
            model.load_adapter(target_lang)
        except Exception:
            pass
    return model, processor


def transcribe_batch(model, processor, audio_arrays: list[np.ndarray], sampling_rate: int, device: str) -> list[str]:
    inputs = processor(audio_arrays, sampling_rate=sampling_rate, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(predicted_ids)


def evaluate_dataset(
    model_name: str,
    split: str,
    output_prefix: str,
    selected_speakers: str | None = None,
    keep_selected: bool = True,
    max_samples: int | None = None,
    batch_size: int = 4,
    target_lang: str | None = CONFIG.target_lang,
    cache_dir: str | None = None,
    cv_data_dir: str | None = None,
    require_cuda: bool = False,
) -> dict:
    ensure_dirs()
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nije dostupna u trenutnom Python okruzenju. "
            "Instaliran je CPU-only PyTorch ili kernel ne koristi .venv sa CUDA PyTorch-om."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[1/4] Ucitavam model i processor: {model_name}")
    print(f"Uredjaj za evaluaciju: {device_label}")
    model, processor = load_model_and_processor(model_name, target_lang)
    model.to(device)
    model.eval()

    print(f"[2/4] Ucitavam dataset split={split}")
    dataset = load_common_voice_split(split, streaming=False, cache_dir=cache_dir, cv_data_dir=cv_data_dir)
    if selected_speakers:
        print("[3/4] Filtriram izabrane govornike/klipove")
        dataset = filter_by_selected_speakers(dataset, selected_speakers, keep_selected=keep_selected)
    dataset = maybe_limit(dataset, max_samples)
    print(f"Broj uzoraka za evaluaciju: {len(dataset)}")

    rows = []
    print("[4/4] Transkribujem i racunam metrike")
    for start in tqdm(range(0, len(dataset), batch_size), desc=f"Evaluacija {split}", file=sys.stdout, dynamic_ncols=True):
        batch = dataset[start : start + batch_size]
        audio_arrays = [item["array"] for item in batch[CONFIG.audio_column]]
        references = list(batch[CONFIG.text_column])
        predictions = transcribe_batch(model, processor, audio_arrays, CONFIG.sampling_rate, device)

        for idx, (reference, prediction) in enumerate(zip(references, predictions)):
            ref_norm = normalize_serbian_text(reference)
            pred_norm = normalize_serbian_text(prediction)
            rows.append(
                {
                    "row_id": start + idx,
                    CONFIG.speaker_column: batch.get(CONFIG.speaker_column, [""] * len(references))[idx],
                    CONFIG.gender_column: batch.get(CONFIG.gender_column, [""] * len(references))[idx],
                    "reference": reference,
                    "prediction": prediction,
                    "reference_normalized": ref_norm,
                    "prediction_normalized": pred_norm,
                    "wer": compute_wer([pred_norm], [ref_norm]),
                    "cer": compute_cer([pred_norm], [ref_norm]),
                }
            )

    predictions_path = CONFIG.output_dir / f"predictions_{output_prefix}.csv"
    metrics_path = CONFIG.output_dir / f"metrics_{output_prefix}.json"
    error_path = CONFIG.output_dir / f"error_analysis_{output_prefix}.csv"
    error_summary_path = CONFIG.output_dir / f"error_summary_{output_prefix}.csv"

    pd.DataFrame(rows).to_csv(predictions_path, index=False)
    refs = [row["reference_normalized"] for row in rows]
    preds = [row["prediction_normalized"] for row in rows]
    metrics = {
        "model_name": model_name,
        "split": split,
        "samples": len(rows),
        "wer": compute_wer(preds, refs) if rows else None,
        "cer": compute_cer(preds, refs) if rows else None,
        "predictions_csv": str(predictions_path),
        "error_analysis_csv": str(error_path),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    build_error_analysis(predictions_path, error_path)
    summarize_error_analysis(error_path, error_summary_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=CONFIG.baseline_model)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-prefix", default="baseline")
    parser.add_argument("--selected-speakers")
    parser.add_argument("--exclude-selected", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--target-lang", default=CONFIG.target_lang)
    parser.add_argument("--cache-dir")
    parser.add_argument("--cv-data-dir")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    metrics = evaluate_dataset(
        model_name=args.model_name,
        split=args.split,
        output_prefix=args.output_prefix,
        selected_speakers=args.selected_speakers,
        keep_selected=not args.exclude_selected,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        target_lang=args.target_lang,
        cache_dir=args.cache_dir,
        cv_data_dir=args.cv_data_dir,
        require_cuda=args.require_cuda,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
