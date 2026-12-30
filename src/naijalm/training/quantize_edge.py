"""Edge quantization helper for NaijaLM-Nano / Small (GGUF INT4/INT8 for Android & Raspberry Pi).

Implements Section 4.1 & Section 7 of `naija_foundation_model_architecture.md`.
Validates quantization targets and estimates on-device RAM/storage footprint on CPU,
or invokes `llama-quantize` when installed.

Usage:
    naijalm-quantize --model-dir checkpoints/naijalm-8b-lora-v0 --quant Q4_K_M --params-b 3.0 --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Approximate bytes per parameter for common GGUF quantization formats
QUANT_BYTES_PER_PARAM: dict[str, float] = {
    "F16": 2.0,
    "Q8_0": 1.06,
    "Q5_K_M": 0.72,
    "Q4_K_M": 0.58,
    "Q4_0": 0.55,
    "Q2_K": 0.35,
}


@dataclass(frozen=True)
class QuantizationPlan:
    model_dir: str
    output_file: str
    quant_type: str
    params_billions: float
    estimated_size_gb: float
    fits_budget_android_4gb: bool
    command: list[str]


def build_quantization_plan(
    model_dir: str | Path,
    *,
    quant_type: str = "Q4_K_M",
    params_billions: float = 1.0,
    output_file: str | Path | None = None,
) -> QuantizationPlan:
    quant = quant_type.upper()
    if quant not in QUANT_BYTES_PER_PARAM:
        raise ValueError(
            f"Unsupported quant_type '{quant}'. Supported: {', '.join(sorted(QUANT_BYTES_PER_PARAM))}"
        )

    src_dir = Path(model_dir)
    out_path = Path(output_file) if output_file else src_dir / f"model-{quant.lower()}.gguf"
    # 1B params * bytes/param -> GB (decimal-to-GiB overhead ~1.1x for KV cache/metadata)
    est_gb = round(params_billions * QUANT_BYTES_PER_PARAM[quant], 2)
    # Budget $100 Android phone (4GB RAM) leaves ~1.5–1.8 GB usable for local LLM
    fits_budget_phone = est_gb <= 1.6

    cmd = ["llama-quantize", str(src_dir / "model-f16.gguf"), str(out_path), quant]
    return QuantizationPlan(
        model_dir=str(src_dir),
        output_file=str(out_path),
        quant_type=quant,
        params_billions=params_billions,
        estimated_size_gb=est_gb,
        fits_budget_android_4gb=fits_budget_phone,
        command=cmd,
    )


def run_quantization(
    model_dir: str | Path,
    *,
    quant_type: str = "Q4_K_M",
    params_billions: float = 1.0,
    output_file: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    plan = build_quantization_plan(
        model_dir,
        quant_type=quant_type,
        params_billions=params_billions,
        output_file=output_file,
    )
    if dry_run:
        return {"status": "dry_run_ok", "plan": asdict(plan)}

    if shutil.which("llama-quantize") is None:
        raise RuntimeError(
            "`llama-quantize` binary not found in PATH. Install llama.cpp to run GGUF quantization."
        )
    subprocess.run(plan.command, check=True)
    return {"status": "completed", "output_file": plan.output_file}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantize NaijaLM models to GGUF for edge/Android.")
    parser.add_argument("--model-dir", required=True, help="Directory containing converted F16 GGUF.")
    parser.add_argument("--quant", default="Q4_K_M", help="GGUF quantization type (e.g., Q4_K_M, Q8_0).")
    parser.add_argument("--params-b", type=float, default=1.0, help="Model size in billions of parameters.")
    parser.add_argument("--output", default=None, help="Output GGUF file path.")
    parser.add_argument("--dry-run", action="store_true", help="Estimate footprint and print command.")
    args = parser.parse_args(argv)
    result = run_quantization(
        args.model_dir,
        quant_type=args.quant,
        params_billions=args.params_b,
        output_file=args.output,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
