"""Preference alignment (DPO) runner for NaijaLM using HuggingFace TRL.

Uses community preference pairs (`prompt`, `chosen`, `rejected`) exported by
`CommunityStore.export_dpo_jsonl`.

Validate config on CPU:
    naijalm-dpo --config dpo_align.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from naijalm.config import load_yaml_config


def validate_dpo_config(cfg: dict[str, Any]) -> dict[str, Any]:
    required = ("model", "dpo", "data", "training")
    missing = [sec for sec in required if sec not in cfg]
    if missing:
        raise ValueError(f"Missing required DPO config sections: {', '.join(missing)}")

    return {
        "sft_model_dir": cfg["model"]["sft_model_dir"],
        "beta": float(cfg["dpo"].get("beta", 0.1)),
        "train_file": cfg["data"]["train_file"],
        "output_dir": cfg["training"]["output_dir"],
        "learning_rate": float(cfg["training"].get("learning_rate", 5e-5)),
        "epochs": float(cfg["training"].get("num_train_epochs", 1)),
    }


def run_dpo_alignment(
    config_path: str | Path = "dpo_align.yaml",
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    summary = validate_dpo_config(cfg)
    if dry_run:
        return {"status": "dry_run_ok", "summary": summary}

    try:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are not installed. Run: pip install -e \".[train]\""
        ) from exc

    model_id = summary["sft_model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    dataset = load_dataset("json", data_files={"train": summary["train_file"]})["train"]

    train_cfg = cfg["training"]
    dpo_cfg = cfg["dpo"]
    args = DPOConfig(
        output_dir=summary["output_dir"],
        beta=summary["beta"],
        max_length=int(dpo_cfg.get("max_length", 1024)),
        max_prompt_length=int(dpo_cfg.get("max_prompt_length", 512)),
        num_train_epochs=summary["epochs"],
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=summary["learning_rate"],
        bf16=bool(train_cfg.get("bf16", True)),
        seed=int(train_cfg.get("seed", 42)),
    )

    trainer = DPOTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=dataset,
    )
    trainer.train()
    trainer.save_model(summary["output_dir"])
    tokenizer.save_pretrained(summary["output_dir"])
    return {"status": "completed", "output_dir": summary["output_dir"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NaijaLM DPO preference alignment.")
    parser.add_argument("--config", default="dpo_align.yaml", help="Path to DPO YAML config.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without training.")
    args = parser.parse_args(argv)
    result = run_dpo_alignment(args.config, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
