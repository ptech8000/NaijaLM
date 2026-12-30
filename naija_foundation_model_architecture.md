# Architectural Plan: Nigerian Foundation AI Model

**Working name:** *NaijaLM*. It is a multilingual text and speech foundation model for Nigerian languages, built to be the AI layer that health, education, government, finance and agriculture services run on.

> [!NOTE]
> All cost, compute and data figures are planning estimates. Check them against current GPU prices and the data you actually collect.

---

## 1. Vision and goals

| Goal | Target |
|---|---|
| Languages | **Tier 1:** Hausa, Yoruba, Igbo, Nigerian Pidgin, Nigerian English. **Tier 2:** Fulfulde, Kanuri, Tiv, Ibibio/Efik, Ijaw, Edo, Nupe, Urhobo. **Tier 3:** long tail of 500+ languages (speech-first) |
| Modalities | Text, speech-in (ASR), speech-out (TTS), speech-to-speech; later vision (documents, IDs, medical images) |
| Access channels | API, WhatsApp, USSD/IVR voice, offline Android, web |
| Sovereignty | Data and model weights hosted in Nigeria, with clear licensing and community consent |
| Efficiency | Small versions that run on a \$100 Android phone; large versions in the cloud |

---

## 2. System overview

```mermaid
flowchart TD
    subgraph DATA["1. Data Layer"]
        A1["Web crawl & news"] --> DP
        A2["Radio / TV archives"] --> DP
        A3["Books, govt docs, Bible/Quran translations"] --> DP
        A4["Community speech collection app"] --> DP
        A5["Partner data: telcos, universities, NBC, NLNG"] --> DP
        DP["Data Pipeline: clean, dedupe, language-ID, PII removal, toxicity filter"]
    end

    subgraph TRAIN["2. Model Factory"]
        DP --> TOK["Nigerian tokenizer"]
        TOK --> PT["Pretraining / continued pretraining"]
        PT --> SFT["Instruction tuning"]
        SFT --> PREF["Preference alignment (DPO/RLHF) with Nigerian annotators"]
        SP["Speech encoder + TTS decoder"] --> MM["Multimodal fusion"]
        PREF --> MM
    end

    subgraph EVAL["3. Evaluation & Safety"]
        MM --> BENCH["NaijaBench: language, culture, law, health"]
        BENCH --> RED["Red-teaming & bias audits"]
    end

    subgraph SERVE["4. Serving Layer"]
        RED --> REG["Model registry"]
        REG --> CLOUD["Cloud inference: vLLM / TensorRT-LLM"]
        REG --> EDGE["Edge models: quantized GGUF / TFLite"]
        CLOUD --> GW["API gateway + RAG + tools"]
    end

    subgraph APPS["5. Applications"]
        GW --> H["Health triage"]
        GW --> E["AI tutor"]
        GW --> G["Govt services"]
        GW --> F["Banking & agri advisory"]
        EDGE --> OFF["Offline apps"]
    end

    APPS -->|"feedback, opt-in"| DP
```

---

## 3. Data layer (the moat)

Data is the hardest part and the main competitive advantage. Most Nigerian languages have very little written text online, so **speech and community collection are essential.**

### 3.1 Data sources

| Source | Type | Est. volume (Tier 1) | Notes |
|---|---|---|---|
| Web crawl (Common Crawl, news sites: BBC Hausa/Yoruba/Igbo/Pidgin, Legit, Premium Times) | Text | 2–10B tokens | Filter heavily; lots of noise |
| Books, novels, religious texts, school textbooks | Text | 0.5–2B tokens | Licensing needed; OCR pipeline |
| Government documents (gazettes, laws, constitution translations) | Text | 0.1–0.5B | Public domain mostly |
| Radio and TV archives (FRCN, NTA, state stations) | Audio | 50k–200k hours | Partnership; transcribe with bootstrapped ASR |
| **Community speech app** (paid contributors read and speak) | Audio + text | 10k+ hours, growing | Creates jobs; consent-first |
| Open datasets: AfriSpeech-200, Common Voice, FLORES-200, MasakhaNER, NaijaSenti, AfriQA | Mixed | Small but high quality | Use for evaluation and fine-tuning |
| Synthetic data (translate English instructions with human checking) | Text | 1–5B tokens | Needs careful quality control |

### 3.2 Data pipeline

```mermaid
flowchart LR
    RAW["Raw data"] --> LID["Language ID (fastText / GlotLID, custom Nigerian classifier)"]
    LID --> CLEAN["Normalize: Unicode, tone marks, orthography"]
    CLEAN --> DEDUP["Dedup: MinHash LSH"]
    DEDUP --> QUAL["Quality score: perplexity + classifier"]
    QUAL --> PII["PII removal: names, NIN, BVN, phone numbers"]
    PII --> TOX["Toxicity & hate-speech filter"]
    TOX --> LAKE[("Data lake: Parquet on object storage")]
    LAKE --> CARD["Dataset cards & license tracking"]
```

**Key design decisions**
- **Tone-mark normalization:** Yoruba and Igbo diacritics are often missing online. Train a *diacritic restoration model* and keep both versions of the text.
- **Code-switching is a feature, not noise:** Nigerians naturally mix English, Pidgin and local languages, so label and keep mixed text.
- **Lineage tracking:** every sample records its source, license and consent status (needed for NDPA compliance).
- **Tools:** Apache Spark or Ray Data, DuckDB, HuggingFace `datatrove`, Label Studio for annotation.

### 3.3 Community data platform

A mobile app (Android + USSD/IVR fallback) where contributors:
1. Read prompts aloud, which provides speech data
2. Translate or verify sentences
3. Rate model answers, which provides preference data

Contributors are paid by mobile money per verified unit. Quality comes from cross-validation between contributors and gold-standard test questions.

---

## 4. Model architecture

### 4.1 Model family

| Model | Params | Purpose | Runs on |
|---|---|---|---|
| **NaijaLM-Nano** | ~0.5–1B | Offline phone assistant, USSD backend | Android phone, Raspberry Pi |
| **NaijaLM-Small** | ~3–4B | WhatsApp bots, edge servers in clinics or schools | Single consumer GPU / CPU |
| **NaijaLM-Base** | ~8–14B | Main API model | 1× H100 / A100 |
| **NaijaLM-Large** | ~30–70B (MoE later) | Reasoning, law, medicine, teacher for distillation | GPU cluster |
| **NaijaVoice** | ~0.3–1B | ASR + TTS + speech-to-speech | Cloud + edge |

### 4.2 Text model design
- **Backbone:** decoder-only Transformer (Llama/Gemma-style): RoPE, GQA attention, SwiGLU, RMSNorm, 8k–32k context.
- **Tokenizer:** a new SentencePiece/BPE vocabulary of about 64k–128k tokens, trained with *balanced sampling* across Nigerian languages.
  - **Why:** English-centric tokenizers split Yoruba or Hausa words into 2–4× more tokens, which makes them slower, costlier and less accurate.
  - **Target:** fertility (tokens per word) under 1.8 for all Tier 1 languages.
- **Data mix during pretraining:** about 40% Nigerian languages (upsampled), 40% English (incl. Nigerian English), 10% code, 10% math and science. Use temperature sampling so low-resource languages get seen enough.

### 4.3 Speech design

```mermaid
flowchart LR
    MIC["Audio input"] --> ENC["Speech encoder (Whisper / w2v-BERT style, fine-tuned on Nigerian accents)"]
    ENC --> ADP["Adapter / projector"]
    ADP --> LLM["NaijaLM"]
    LLM --> TXT["Text output"]
    LLM --> UNITS["Speech units / audio tokens"]
    UNITS --> VOC["Neural vocoder (VITS / HiFi-GAN style)"]
    VOC --> SPK["Audio output in user's language"]
```

- **ASR:** start with Whisper or MMS fine-tuned per language, then move to a shared encoder.
- **TTS:** multi-speaker, tone-accurate voices; tonal languages need pitch modelling.
- **Speech-to-speech:** for the long-tail languages with no writing system, the model learns from audio alone.
- **Voice consent:** never clone a voice without the speaker's explicit permission.

---

## 5. Training strategy (phased)

Do **not** start with a from-scratch 70B model. Build in stages so each phase produces something usable and earns trust and funding.

```mermaid
flowchart LR
    P1["Phase 1 (0–6 mo): Adapt open model"] --> P2["Phase 2 (6–15 mo): Own tokenizer + continued pretraining"]
    P2 --> P3["Phase 3 (15–30 mo): From-scratch sovereign model"]
    P3 --> P4["Phase 4 (30+ mo): Multimodal + MoE + agents"]
```

| Phase | What | Compute (est.) | Cost (est.) |
|---|---|---|---|
| **1. Adapt** | Fine-tune an open model (Gemma / Llama / Qwen 7–9B) with LoRA on Nigerian instruction data; fine-tune Whisper for ASR | ~500–2,000 GPU-hours | \$2k–\$10k |
| **2. Extend** | Extend the tokenizer, then continue pretraining an 8B model on ~100–200B tokens | ~3k–8k H100-hours | \$10k–\$40k |
| **3. Sovereign** | Pretrain 8B and 30B+ from scratch on ~1–3T tokens (mixed languages) | ~50k–500k H100-hours | \$150k–\$2M |
| **4. Scale** | Mixture-of-Experts, vision, tool-use agents, long context | Cluster-scale | \$2M+ |

**Rule of thumb:** training compute ≈ 6 × parameters × tokens. Example: 8B × 150B tokens ≈ 7.2×10²¹ FLOPs ≈ 5,000 H100-hours at 40% utilization.

### 5.1 Training stack
- **Frameworks:** PyTorch, Megatron-LM or TorchTitan (pretraining), HuggingFace TRL + PEFT (fine-tuning), DeepSpeed / FSDP.
- **Orchestration:** Kubernetes + Ray or Slurm; experiment tracking with Weights & Biases / MLflow.
- **Checkpoints:** object storage (S3-compatible, hosted in Nigeria).

### 5.2 Post-training
1. **SFT:** about 200k–1M instruction examples covering everyday tasks, health, agriculture, law, education and government forms.
2. **Preference alignment (DPO / RLHF):** Nigerian annotators rank answers for accuracy, cultural fit and respectfulness.
3. **Tool use:** calling functions for search, calculators, government databases and payment APIs.
4. **Distillation:** NaijaLM-Large teaches the Nano and Small models.

---

## 6. Evaluation: NaijaBench

There's no good way to measure Nigerian-language AI yet, so building the benchmark is itself a major contribution.

| Category | Examples |
|---|---|
| Language understanding | Reading comprehension, translation (FLORES), NER, sentiment, per language |
| Speech | Word error rate (WER) per language and accent; TTS naturalness (MOS) |
| Cultural knowledge | Proverbs, history, festivals, local idioms, Pidgin humour |
| Civic and legal | Constitution, voter info, NIN/BVN processes, tax |
| Health | Malaria, maternal health, NCDC guidelines (expert-reviewed) |
| Agriculture | Crop calendars, pests, fertilizer use by region |
| Safety | Hate speech (ethnic and religious), misinformation, harmful advice |
| Fairness | Equal quality across languages, regions, genders |

Run it automatically on every checkpoint, with human evaluation for the final release.

---

## 7. Serving and platform layer

```mermaid
flowchart TD
    U1["WhatsApp"] --> GW
    U2["USSD / IVR voice"] --> GW
    U3["Mobile & web apps"] --> GW
    U4["Partner APIs (banks, hospitals, govt)"] --> GW
    GW["API Gateway: auth, rate limits, billing, logging"] --> ORCH["Orchestrator: routing, RAG, tools, guardrails"]
    ORCH --> ROUTE{"Model router: cheap vs smart"}
    ROUTE --> S["NaijaLM-Small"]
    ROUTE --> B["NaijaLM-Base"]
    ROUTE --> L["NaijaLM-Large"]
    ORCH --> VDB[("Vector DB: domain knowledge")]
    ORCH --> ASR["ASR / TTS service"]
    ORCH --> GUARD["Safety filters: input + output"]
```

- **Inference engines:** vLLM or TensorRT-LLM (cloud); llama.cpp / MLC / TFLite (edge).
- **Quantization:** INT4/INT8 (AWQ, GPTQ, GGUF) for cheap serving and phones.
- **RAG:** domain knowledge packs (health guidelines, laws, curricula) in pgvector / Qdrant.
- **Model router:** send easy queries to small models and hard ones to large models, which cuts cost 5–10×.
- **Low-bandwidth design:** compressed audio (Opus), short replies, offline caching, USSD text-only mode.
- **Observability:** Prometheus, Grafana, OpenTelemetry; cost-per-query dashboards.

---

## 8. Infrastructure and sovereignty

| Layer | Option A: start fast | Option B: sovereign (long-term) |
|---|---|---|
| Training compute | Rented GPU cloud (Lambda, CoreWeave, AWS, GCP) | Nigerian data centre (Rack Centre, MainOne/Equinix, Galaxy Backbone) + owned GPU cluster |
| Inference | Cloud region nearest Nigeria (e.g. South Africa / Europe) | Lagos / Abuja local inference for latency and data residency |
| Storage | S3-compatible object storage | On-prem Ceph / MinIO |
| Power | Provider-managed | Solar + gas hybrid with UPS (grid is unreliable) |

> [!IMPORTANT]
> Store personal data and sensitive government or health data inside Nigeria to comply with the **Nigeria Data Protection Act (NDPA) 2023**. Open model weights can still be published globally.

---

## 9. Safety, ethics and governance

- **Consent and compensation:** every voice and text contributor gives informed consent and is paid fairly.
- **Ethnic and religious sensitivity:** dedicated red-teaming for inter-ethnic hate speech and religious content; balanced annotator panels across regions.
- **Election integrity:** block deepfake voice or video of political figures; watermark generated audio.
- **Medical and legal disclaimers:** high-stakes domains need a human in the loop and must cite sources.
- **Governance board:** linguists, community leaders, ethicists, government (NITDA, NCC), and academia (Masakhane community, Nigerian universities).
- **Licensing:** open weights for small and medium models (research + local startups); commercial API for enterprise.

---

## 10. Team

| Role | Phase 1 | Phase 3 |
|---|---|---|
| ML research engineers (LLM / speech) | 3–4 | 15–25 |
| Data engineers | 2 | 6–10 |
| Linguists (per Tier 1 language) | 5 (part-time) | 15+ |
| Annotators / community contributors | 100s (paid per task) | 1,000s |
| MLOps / infra | 1 | 4–6 |
| Product + partnerships | 1–2 | 5+ |
| Safety and policy | 1 (part-time) | 3 |

---

## 11. Business model

1. **API platform:** pay per token or per minute of audio for startups, banks and telecoms.
2. **Government contracts:** citizen services, translation of laws, public health hotlines.
3. **Enterprise licensing:** private deployments for banks and telecoms (on-prem).
4. **Vertical products:** AI tutor, health triage, agri advisor, built on your own platform.
5. **Data and benchmark licensing:** curated datasets for researchers (with contributor revenue share).
6. **Grants:** Gates Foundation, Google.org, Lacuna Fund, IDRC, AfDB, Mozilla (especially for data collection).

---

## 12. Roadmap and milestones

| Quarter | Milestone |
|---|---|
| Q1 | Team formed; data pipeline v1; community speech app launched; NaijaBench v0 |
| Q2 | **MVP:** fine-tuned 8B model + Whisper ASR for Hausa, Yoruba, Igbo, Pidgin; WhatsApp demo |
| Q3 | Custom tokenizer; continued pretraining run; first TTS voices; 2–3 pilot partners (clinic, school, bank) |
| Q4 | NaijaLM-Base v1 public API; Nano model offline on Android; NaijaBench v1 published |
| Year 2 | Tier 2 languages; sovereign from-scratch pretraining; speech-to-speech; government integrations |
| Year 3 | Large/MoE model; multimodal (documents, images); long-tail speech languages; regional expansion (West Africa) |

---

## 13. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Not enough data for low-resource languages | Speech-first collection, synthetic data with human checks, cross-lingual transfer |
| GPU cost and access | Phased approach, grants, compute partnerships, efficient small models |
| Big tech releasing a "good enough" multilingual model | Compete on *local data, voice, cultural accuracy, offline and USSD access, sovereignty* |
| Unreliable power and internet | Edge models, offline mode, hybrid power for data centres |
| Political or ethnic misuse | Strong guardrails, governance board, audit logs |
| Talent leaving the country | Equity, remote-friendly roles, university research partnerships |

---

## 14. Suggested first build (MVP, 8–12 weeks)

1. **Data:** gather open Hausa, Yoruba, Igbo and Pidgin datasets; build the cleaning pipeline.
2. **Model:** LoRA-fine-tune an open ~8B model on translated and checked instruction data.
3. **Speech:** fine-tune Whisper on AfriSpeech + Common Voice; add an open TTS model.
4. **App:** WhatsApp voice bot. The user sends a voice note in Yoruba and gets a spoken Yoruba answer.
5. **Eval:** a small NaijaBench (500 questions per language) with human review.
