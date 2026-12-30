"""Phase 1 MVP QLoRA/LoRA fine-tuning runner using HuggingFace PEFT + TRL.

Install GPU dependencies first:
    pip install -e ".[train]"

Run a config validation dry-run on CPU:
    naijalm-sft --config lora_sft.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from naijalm.config import load_yaml_config


def validate_sft_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate required sections of the LoRA SFT config and return a summary."""
    required_sections = ("model", "lora", "data", "training")
    missing = [sec for sec in required_sections if sec not in cfg]
    if missing:
        raise ValueError(f"Missing required config sections: {', '.join(missing)}")

    return {
        "base_model_id": cfg["model"]["base_model_id"],
        "load_in_4bit": bool(cfg["model"].get("load_in_4bit", True)),
        "lora_r": int(cfg["lora"]["r"]),
        "lora_alpha": int(cfg["lora"]["lora_alpha"]),
        "target_modules": list(cfg["lora"].get("target_modules", [])),
        "train_file": cfg["data"]["train_file"],
        "output_dir": cfg["training"]["output_dir"],
        "epochs": cfg["training"].get("num_train_epochs", 3),
        "learning_rate": cfg["training"].get("learning_rate", 2e-4),
    }


def run_lora_sft(config_path: str | Path = "lora_sft.yaml", *, dry_run: bool = False) -> dict[str, Any]:
    """Load config and launch QLoRA SFT with HuggingFace PEFT + TRL."""
    cfg = load_yaml_config(config_path)
    summary = validate_sft_config(cfg)
    if dry_run:
        return {"status": "dry_run_ok", "summary": summary}

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are not installed. Run: pip install -e \".[train]\""
        ) from exc

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    quant_config = None
    if model_cfg.get("load_in_4bit", True):
        compute_dtype = getattr(torch, model_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_id"],
        quantization_config=quant_config,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files={"train": data_cfg["train_file"]})["train"]

    sft_args = SFTConfig(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 200)),
        bf16=bool(train_cfg.get("bf16", True)),
        seed=int(train_cfg.get("seed", 42)),
        max_length=int(data_cfg.get("max_seq_length", 2048)),
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=peft_config,
        args=sft_args,
    )
    trainer.train()
    trainer.save_model(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])
    return {"status": "completed", "output_dir": train_cfg["output_dir"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NaijaLM Phase 1 LoRA SFT runner.")
    parser.add_argument("--config", default="lora_sft.yaml", help="YAML config path.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without training.")
    args = parser.parse_args(argv)
    result = run_lora_sft(args.config, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
