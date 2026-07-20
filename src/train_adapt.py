from __future__ import annotations

import argparse
import json
from inspect import signature
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from transformers import AutoProcessor, Trainer, TrainingArguments, Wav2Vec2ForCTC

from .config import CONFIG, ensure_dirs
from .ctc_processor import build_ctc_processor
from .data import filter_by_selected_speakers, load_common_voice_split, maybe_limit
from .utils_text import normalize_serbian_text
from .evaluate_model import resolve_target_lang


@dataclass
class DataCollatorCTCWithPadding:
    processor: Any
    padding: bool | str = True

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        batch = self.processor.pad(input_features, padding=self.padding, return_tensors="pt")
        if hasattr(self.processor, "as_target_processor"):
            with self.processor.as_target_processor():
                labels_batch = self.processor.pad(label_features, padding=self.padding, return_tensors="pt")
        else:
            labels_batch = self.processor.tokenizer.pad(label_features, padding=self.padding, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


def prepare_dataset(batch: dict, processor: Any) -> dict:
    audio = batch[CONFIG.audio_column]
    batch["input_values"] = processor(audio["array"], sampling_rate=CONFIG.sampling_rate).input_values[0]
    text = normalize_serbian_text(batch[CONFIG.text_column])
    if hasattr(processor, "as_target_processor"):
        with processor.as_target_processor():
            batch["labels"] = processor(text).input_ids
    else:
        batch["labels"] = processor.tokenizer(text).input_ids
    return batch


def _processor_has_ctc_tokenizer(processor: Any) -> bool:
    tokenizer = getattr(processor, "tokenizer", None)
    return tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None


def load_or_build_processor(
    base_model: str,
    train_ds,
    eval_ds,
    output_dir: Path,
    processor_mode: str,
) -> tuple[Any, bool]:
    if processor_mode not in {"auto", "pretrained", "ctc"}:
        raise ValueError("processor_mode mora biti: auto, pretrained ili ctc")

    if processor_mode in {"auto", "pretrained"}:
        try:
            processor = AutoProcessor.from_pretrained(base_model)
            if _processor_has_ctc_tokenizer(processor):
                return processor, False
            if processor_mode == "pretrained":
                raise ValueError(f"Model {base_model} nema CTC tokenizer potreban za ASR fine-tuning.")
        except Exception:
            if processor_mode == "pretrained":
                raise

    processor_dir = output_dir / "processor_ctc"
    print(f"Pravim srpski CTC tokenizer iz train/eval transkripcija: {processor_dir}")
    return build_ctc_processor([train_ds, eval_ds], processor_dir), True


def train_adapted_model(
    selected_speakers: str | Path,
    base_model: str,
    output_dir: str | Path,
    train_split: str = "train",
    eval_split: str = "validation",
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    target_lang: str | None = CONFIG.target_lang,
    cache_dir: str | None = None,
    cv_data_dir: str | Path | None = None,
    num_train_epochs: float = 3.0,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 2,
    save_steps: int = 500,
    eval_steps: int = 500,
    logging_steps: int = 50,
    learning_rate: float = 1e-4,
    warmup_steps: int = 500,
    require_cuda: bool = False,
    skip_save: bool = False,
    no_eval_during_training: bool = False,
    processor_mode: str = "ctc",
    fp16: bool = False,
) -> dict:
    ensure_dirs()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nije dostupna u trenutnom Python okruzenju. "
            "Instaliran je CPU-only PyTorch ili kernel ne koristi .venv sa CUDA PyTorch-om."
        )
    device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[1/7] Ucitavam splitove: train={train_split}, eval={eval_split}")
    print(f"Uredjaj za trening: {device_label}")
    train_ds = load_common_voice_split(train_split, cache_dir=cache_dir, cv_data_dir=cv_data_dir)
    eval_ds = load_common_voice_split(eval_split, cache_dir=cache_dir, cv_data_dir=cv_data_dir)
    print(f"Pre filtriranja: train={len(train_ds)}, eval={len(eval_ds)}")

    print("[2/7] Izbacujem test govornike iz train/eval skupova")
    train_ds = filter_by_selected_speakers(train_ds, selected_speakers, keep_selected=False)
    eval_ds = filter_by_selected_speakers(eval_ds, selected_speakers, keep_selected=False)
    print(f"Posle filtriranja: train={len(train_ds)}, eval={len(eval_ds)}")
    if len(train_ds) == 0 or len(eval_ds) == 0:
        raise ValueError("Train i eval skup moraju imati bar po jedan uzorak posle filtriranja/limitiranja.")

    print(f"[3/7] Pripremam processor i model: {base_model}")
    processor, built_ctc_processor = load_or_build_processor(base_model, train_ds, eval_ds, output_dir, processor_mode)
    target_lang = resolve_target_lang(processor, target_lang if not built_ctc_processor else None)
    model_kwargs = {}
    if _processor_has_ctc_tokenizer(processor):
        model_kwargs.update(
            {
                "vocab_size": len(processor.tokenizer),
                "pad_token_id": processor.tokenizer.pad_token_id,
                "ctc_loss_reduction": "mean",
                "ctc_zero_infinity": True,
                "ignore_mismatched_sizes": True,
            }
        )
    model = Wav2Vec2ForCTC.from_pretrained(base_model, **model_kwargs)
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

    train_ds = maybe_limit(train_ds, max_train_samples)
    eval_ds = maybe_limit(eval_ds, max_eval_samples)
    print(f"Posle limitiranja za trening: train={len(train_ds)}, eval={len(eval_ds)}")
    if len(train_ds) == 0 or len(eval_ds) == 0:
        raise ValueError("Train i eval skup moraju imati bar po jedan uzorak posle limitiranja.")

    print("[4/7] Pripremam audio i CTC labele za train skup")
    remove_columns = train_ds.column_names
    train_ds = train_ds.map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=remove_columns,
        desc="Priprema train skupa",
    )
    print("[5/7] Pripremam audio i CTC labele za eval skup")
    eval_ds = eval_ds.map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=remove_columns,
        desc="Priprema eval skupa",
    )

    def compute_metrics(pred):
        pred_logits = pred.predictions
        pred_ids = np.argmax(pred_logits, axis=-1)
        pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.batch_decode(pred_ids)
        label_str = processor.batch_decode(pred.label_ids, group_tokens=False)
        pred_norm = [normalize_serbian_text(x) for x in pred_str]
        label_norm = [normalize_serbian_text(x) for x in label_str]
        return {
            "wer": float(jiwer_wer(label_norm, pred_norm)),
            "cer": float(jiwer_cer(label_norm, pred_norm)),
        }

    model.freeze_feature_encoder()
    print("[6/7] Pokrecem Trainer.train()")
    eval_strategy = "no" if no_eval_during_training else "steps"
    save_strategy = "no" if skip_save else "steps"
    training_kwargs = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": num_train_epochs,
        "fp16": fp16 and torch.cuda.is_available(),
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "logging_steps": logging_steps,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "save_total_limit": 2,
        "report_to": "none",
        "push_to_hub": False,
        "disable_tqdm": False,
        "optim": "adamw_torch",
    }
    training_signature = signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in training_signature:
        training_kwargs["eval_strategy"] = eval_strategy
    elif "evaluation_strategy" in training_signature:
        training_kwargs["evaluation_strategy"] = eval_strategy
    if "save_strategy" in training_signature:
        training_kwargs["save_strategy"] = save_strategy
    if "group_by_length" in training_signature:
        training_kwargs["group_by_length"] = True
    args = TrainingArguments(**{key: value for key, value in training_kwargs.items() if key in training_signature})

    trainer_kwargs = {
        "model": model,
        "args": args,
        "data_collator": DataCollatorCTCWithPadding(processor=processor),
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "compute_metrics": compute_metrics,
    }
    trainer_signature = signature(Trainer.__init__).parameters
    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = processor.feature_extractor
    elif "tokenizer" in trainer_signature:
        trainer_kwargs["tokenizer"] = processor.feature_extractor
    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    print("[7/7] Radim finalnu evaluaciju" + ("" if skip_save else " i cuvam model"))
    if not skip_save:
        trainer.save_model(str(output_dir))
        processor.save_pretrained(str(output_dir))
    metrics = trainer.evaluate()
    (output_dir / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-speakers", required=True)
    parser.add_argument("--base-model", default=CONFIG.dev_pretrained_model)
    parser.add_argument("--output-dir", default=str(CONFIG.adapted_model_dir))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--target-lang", default=CONFIG.target_lang)
    parser.add_argument("--cache-dir")
    parser.add_argument("--cv-data-dir")
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--no-eval-during-training", action="store_true")
    parser.add_argument("--processor-mode", choices=["auto", "pretrained", "ctc"], default="ctc")
    parser.add_argument("--fp16", action="store_true", help="Ukljuci fp16 mixed precision. Podrazumevano je iskljuceno zbog stabilnosti CTC treninga.")
    args = parser.parse_args()
    metrics = train_adapted_model(
        selected_speakers=args.selected_speakers,
        base_model=args.base_model,
        output_dir=args.output_dir,
        train_split=args.train_split,
        eval_split=args.eval_split,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        target_lang=args.target_lang,
        cache_dir=args.cache_dir,
        cv_data_dir=args.cv_data_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        require_cuda=args.require_cuda,
        skip_save=args.skip_save,
        no_eval_during_training=args.no_eval_during_training,
        processor_mode=args.processor_mode,
        fp16=args.fp16,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
