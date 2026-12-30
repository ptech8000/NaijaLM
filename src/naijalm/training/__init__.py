"""LoRA/QLoRA fine-tuning, instruction formatting, and tokenizer fertility utilities."""

from naijalm.training.build_sft import build_sft_dataset, records_to_sft_examples
from naijalm.training.formatters import build_diacritic_restoration_example, format_sft_messages
from naijalm.training.tokenizer_metrics import compute_fertility

__all__ = [
    "build_diacritic_restoration_example",
    "build_sft_dataset",
    "compute_fertility",
    "format_sft_messages",
    "records_to_sft_examples",
]
