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

### 2. Ingest open datasets, clean, and build SFT splits

```bash
# Inspect open dataset registry (FLORES-200, MasakhaNER 2.0, NaijaSenti, AfriQA)
naijalm-ingest --list

# Preview or download open Tier-1 datasets from HuggingFace
naijalm-ingest --datasets flores200 afriqa naijasenti --languages yo ha ig pcm --dry-run
naijalm-ingest --datasets flores200 afriqa naijasenti --languages yo ha ig pcm --max-samples 500 --output data/raw/ingested.jsonl

# Clean, redact Nigerian PII, deduplicate, and tag code-switching
naijalm-data --input data/sample/raw_sample.jsonl --output data/processed/clean_sample.jsonl

# Build stratified sft_train.jsonl and sft_eval.jsonl (including diacritic-restoration pairs)
naijalm-build-sft --input data/processed/clean_sample.jsonl --output-dir data/processed
```

### 3. Validate or launch Phase 1 LoRA SFT, Whisper ASR & Custom Tokenizer

```bash
# Validate configs on CPU
naijalm-sft --config lora_sft.yaml --dry-run
naijalm-train-whisper --config whisper_asr.yaml --language yo --dry-run
naijalm-train-tokenizer --input data/sample/raw_sample.jsonl --dry-run

# Launch QLoRA text fine-tuning, Whisper ASR fine-tuning, or custom Nigerian BPE tokenizer training
naijalm-sft --config lora_sft.yaml
naijalm-train-whisper --config whisper_asr.yaml --language yo
naijalm-train-tokenizer --input data/processed/clean.jsonl --vocab-size 64000
```

### 4. Run NaijaBench v0 evaluation

```bash
naijalm-eval --dataset data/sample/naijabench_v0_sample.jsonl --backend mock
```

### 5. Run the WhatsApp Voice Bot API (local or Docker)

```bash
cp .env.example .env
uvicorn naijalm.app.main:app --reload --port 8080

# Or with Docker Compose (CPU mock mode, or add --profile gpu for vLLM)
docker compose up --build
```

Endpoints:
- `GET /` — interactive local web demo UI (text chat + browser voice-note recorder/uploader)
- `GET /health`
- `POST /chat` — text chat with automatic Nigerian language detection
- `POST /voice` — upload an audio file (e.g. Yoruba voice note), returns transcript, text reply, and base64 TTS audio
- `GET /webhook/whatsapp` & `POST /webhook/whatsapp` — Meta WhatsApp Cloud API webhook (downloads incoming voice notes, runs ASR → LLM → TTS, uploads and sends voice replies; runs in safe dry-run mode when `WHATSAPP_ACCESS_TOKEN` is unset)

### 6. Run tests

```bash
pytest
```
