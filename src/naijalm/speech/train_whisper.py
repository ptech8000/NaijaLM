"""Phase 1 MVP Whisper ASR fine-tuning script for Nigerian accents and languages.

Supports fine-tuning `openai/whisper-small` (or any Whisper checkpoint) on
Common Voice / AfriSpeech-200 using HuggingFace `Seq2SeqTrainer` and our
NaijaBench `word_error_rate` metric.

Install GPU/speech dependencies first:
    pip install -e ".[train,speech]"

Validate config on CPU:
    naijalm-train-whisper --config whisper_asr.yaml --language yo --dry-run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from naijalm.config import load_yaml_config
from naijalm.eval.metrics import word_error_rate

# Map ISO-639-1/BCP-47 Tier-1 codes to Whisper language names
WHISPER_LANGUAGE_MAP: dict[str, str] = {
    "yo": "yoruba",
    "ha": "hausa",
    "en": "english",
    "pcm": "english",
    "ig": "english",  # Whisper base vocab lacks native Igbo token; fine-tune from English init
}


@dataclass(frozen=True)
class WhisperTrainSummary:
    base_model_id: str
    language: str
    whisper_language: str
    datasets: list[str]
    sampling_rate: int
    output_dir: str
    learning_rate: float
    max_steps: int
    per_device_train_batch_size: int


def validate_whisper_config(cfg: dict[str, Any], language: str = "yo") -> WhisperTrainSummary:
    """Validate required sections of `whisper_asr.yaml` and return a typed summary."""
    if "asr" not in cfg:
        raise ValueError("Missing required 'asr' section in Whisper config.")
    asr_cfg = cfg["asr"]
    if language not in WHISPER_LANGUAGE_MAP:
        raise ValueError(
            f"Unsupported language '{language}'. Supported: {', '.join(sorted(WHISPER_LANGUAGE_MAP))}"
        )

    return WhisperTrainSummary(
        base_model_id=str(asr_cfg["base_model_id"]),
        language=language,
        whisper_language=WHISPER_LANGUAGE_MAP[language],
        datasets=list(asr_cfg.get("datasets", [])),
        sampling_rate=int(asr_cfg.get("sampling_rate", 16000)),
        output_dir=str(asr_cfg.get("output_dir", f"checkpoints/naijavoice-whisper-{language}")),
        learning_rate=float(asr_cfg.get("learning_rate", 1e-5)),
        max_steps=int(asr_cfg.get("max_steps", 4000)),
        per_device_train_batch_size=int(asr_cfg.get("per_device_train_batch_size", 8)),
    )


def compute_corpus_wer(predictions: list[str], references: list[str]) -> float:
    """Compute average WER across a batch of ASR predictions and references."""
    if not references:
        return 0.0
    scores = [word_error_rate(pred, ref) for pred, ref in zip(predictions, references, strict=False)]
    return round(sum(scores) / len(scores), 4)


def run_whisper_finetune(
    config_path: str | Path = "whisper_asr.yaml",
    *,
    language: str = "yo",
    dataset_id: str | None = None,
    dataset_config: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate config and launch Whisper ASR fine-tuning with HuggingFace Seq2SeqTrainer."""
    cfg = load_yaml_config(config_path)
    summary = validate_whisper_config(cfg, language=language)
    chosen_dataset = dataset_id or (summary.datasets[0] if summary.datasets else "mozilla-foundation/common_voice_17_0")
    chosen_config = dataset_config or language

    if dry_run:
        return {
            "status": "dry_run_ok",
            "summary": {
                **summary.__dict__,
                "selected_dataset": chosen_dataset,
                "selected_dataset_config": chosen_config,
            },
        }

    try:
        import torch
        from datasets import Audio, load_dataset
        from transformers import (
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            WhisperForConditionalGeneration,
            WhisperProcessor,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Whisper training dependencies are not installed. Run: pip install -e \".[train,speech]\""
        ) from exc

    processor = WhisperProcessor.from_pretrained(
        summary.base_model_id,
        language=summary.whisper_language,
        task="transcribe",
    )
    model = WhisperForConditionalGeneration.from_pretrained(summary.base_model_id)
    model.generation_config.language = summary.whisper_language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    raw_train = load_dataset(chosen_dataset, chosen_config, split="train")
    raw_eval = load_dataset(chosen_dataset, chosen_config, split="validation")

    raw_train = raw_train.cast_column("audio", Audio(sampling_rate=summary.sampling_rate))
    raw_eval = raw_eval.cast_column("audio", Audio(sampling_rate=summary.sampling_rate))

    text_col = "sentence" if "sentence" in raw_train.column_names else "transcript"

    def prepare_batch(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch[text_col]).input_ids
        return batch

    train_ds = raw_train.map(prepare_batch, remove_columns=raw_train.column_names)
    eval_ds = raw_eval.map(prepare_batch, remove_columns=raw_eval.column_names)

    class WhisperDataCollator:
        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            input_feats = [{"input_features": f["input_features"]} for f in features]
            batch = processor.feature_extractor.pad(input_feats, return_tensors="pt")
            label_feats = [{"input_ids": f["labels"]} for f in features]
            labels_batch = processor.tokenizer.pad(label_feats, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
            if (labels[:, 0] == processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": compute_corpus_wer(pred_str, label_str)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=summary.output_dir,
        per_device_train_batch_size=summary.per_device_train_batch_size,
        learning_rate=summary.learning_rate,
        max_steps=summary.max_steps,
        predict_with_generate=True,
        generation_max_length=225,
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        logging_steps=25,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=WhisperDataCollator(),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )
    trainer.train()
    trainer.save_model(summary.output_dir)
    processor.save_pretrained(summary.output_dir)
    return {"status": "completed", "output_dir": summary.output_dir}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper ASR on Nigerian speech datasets.")
    parser.add_argument("--config", default="whisper_asr.yaml", help="Path to Whisper YAML config.")
    parser.add_argument("--language", default="yo", help="Target language code (yo, ha, ig, pcm, en).")
    parser.add_argument("--dataset", default=None, help="Override HuggingFace dataset ID.")
    parser.add_argument("--dataset-config", default=None, help="Override HuggingFace dataset config.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without training.")
    args = parser.parse_args(argv)
    result = run_whisper_finetune(
        args.config,
        language=args.language,
        dataset_id=args.dataset,
        dataset_config=args.dataset_config,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
