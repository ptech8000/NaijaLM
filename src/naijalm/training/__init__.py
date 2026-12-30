"""LoRA/QLoRA fine-tuning, instruction formatting, and tokenizer fertility utilities."""

from naijalm.training.formatters import build_diacritic_restoration_example, format_sft_messages
from naijalm.training.tokenizer_metrics import compute_fertility

__all__ = [
    "build_diacritic_restoration_example",
    "compute_fertility",
    "format_sft_messages",
]
