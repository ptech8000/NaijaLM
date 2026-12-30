# NaijaLM — Nigerian Foundation AI Model (MVP)

Multilingual text and speech AI pipeline for Nigerian languages (**Yoruba, Hausa, Igbo, Nigerian Pidgin, Nigerian English**), implementing the Phase 1 MVP from [`naija_foundation_model_architecture.md`](naija_foundation_model_architecture.md).

## Repository layout

```text
├── configs/                        # YAML configs for data, LoRA SFT, Whisper/TTS, serving
├── data/sample/                    # Starter multilingual & NaijaBench v0 JSONL samples
├── src/naijalm/
│   ├── data/                       # Normalization, diacritics, Nigerian PII redaction, dedup, LID, pipeline
│   ├── training/                   # SFT chat formatting, diacritic pairs, fertility metrics, LoRA SFT runner
│   ├── speech/                     # Whisper ASR, Meta MMS-TTS, voice-to-voice pipeline
│   ├── app/                        # FastAPI server (/health, /chat, /voice, /webhook/whatsapp)
│   └── eval/                       # NaijaBench v0 evaluation harness (EM, diacritic-insensitive EM, F1, WER)
└── tests/                          # Unit tests runnable locally without GPUs
```

## Quickstart

### 1. Install

```bash
# Core + dev tools (CPU-only, runs data pipeline, eval, and tests)
pip install -e ".[dev]"

# Optional extras:
pip install -e ".[app]"     # FastAPI + Uvicorn serving & WhatsApp webhook
pip install -e ".[train]"   # PyTorch + Transformers + PEFT + TRL (GPU)
pip install -e ".[speech]"  # Whisper ASR + Meta MMS-TTS
```

### 2. Run the data cleaning pipeline

```bash
naijalm-data --input data/sample/raw_sample.jsonl --output data/processed/clean_sample.jsonl
```

Features included:
- Unicode NFC normalization and optional undiacritized mirror (`text_undiacritized`) for Yoruba/Igbo diacritic restoration
- NDPA-aligned Nigerian PII redaction (NIN, BVN, Nigerian phone numbers, emails)
- Exact + word-shingle Jaccard near-deduplication
- Tier-1 language & code-switching tagging (`yo`, `ha`, `ig`, `pcm`, `en`)
- Dataset lineage tracking (`source`, `license`, `consent_status`)

### 3. Validate or launch Phase 1 LoRA SFT

```bash
# Validate config on CPU
naijalm-sft --config lora_sft.yaml --dry-run

# Launch QLoRA fine-tuning on GPU
naijalm-sft --config lora_sft.yaml
```

### 4. Run NaijaBench v0 evaluation

```bash
naijalm-eval --dataset data/sample/naijabench_v0_sample.jsonl --backend mock
```

### 5. Run the WhatsApp Voice Bot API

```bash
cp .env.example .env
uvicorn naijalm.app.main:app --reload --port 8080
```

Endpoints:
- `GET /health`
- `POST /chat` — text chat with automatic Nigerian language detection
- `POST /voice` — upload an audio file (e.g. Yoruba voice note), returns transcript, text reply, and base64 TTS audio
- `GET /webhook/whatsapp` & `POST /webhook/whatsapp` — Meta WhatsApp Cloud API webhook

### 6. Run tests

```bash
pytest
```
