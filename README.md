# Real-Time English → Turkish Translation Pipeline

Hi everyone,

I’ve realized that my focus tends to evaporate during meetings when the discussion isn’t in my native language. Instead of pretending I catch every word, I decided to build a small real-time translation pipeline to compensate for both the language barrier and my occasionally wandering attention span.

I’m sharing the code here in case it’s useful to anyone else navigating multilingual meetings. Hopefully it saves you a few cognitive cycles.

---

## Overview

This project implements a real-time English-to-Turkish speech translation system designed for live meetings.

It was built to address:

- Focus loss
- Language barrier friction
- Cognitive overload in multilingual discussions

The system performs:

- 🎙️ Real-time speech capture
- 🧠 Speech-to-text transcription (ASR)
- 🌍 Machine translation (MT)
- 🛡️ Terminology preservation via glossary masking

---

## System Architecture

The pipeline follows a **producer–consumer architecture** with three non-blocking components:

---

### 1. Hardware Interface & Voice Activity Detection (VAD)

- Microphone input is read asynchronously on the main thread.
- **Silero VAD** (pinned to static revision `v4.0` to prevent arbitrary code execution risks) processes audio in **512-sample frames**.
- When silence is detected, accumulated speech segments are pushed to the ASR queue.

This prevents unnecessary transcription calls and reduces compute load.

---

### 2. ASR Worker (Faster-Whisper)

- Consumes raw audio chunks from the queue.
- Uses **Faster-Whisper** running on the **CTranslate2 backend**.
- Maintains a rolling historical context window to reduce hallucination and improve transcription consistency.

**Output:** English text segments.

---

### 3. MT Worker (NLLB + Dynamic Buffering)

- Buffers incoming English text until:
  - A sentence boundary is detected (`.`, `?`, `!`)
  - OR a hard limit of **30 words** is reached.

This ensures translation operates on complete semantic structures instead of fragmented input.

The translation model:

- **NLLB-200** converted to CTranslate2 format
- Runs in `cpu` mode with `int8` quantization

---

## Terminology Protection (Glossary Mechanism)

Multilingual models often corrupt proper nouns or domain-specific terms due to subword tokenization.

To prevent this:

1. Protected terms (e.g., `CMS`, `trackster`, `HGCAL`) are replaced with deterministic placeholders (`QQA`, `QQB`).
2. Translation runs on the masked text.
3. Placeholders are restored post-translation.

This guarantees **zero corruption of domain-specific vocabulary**.

> ⚠️ Note for Users
> The protected terms currently hardcoded in `live_en_tr.py` (like `CMS` or `HGCAL`) are specific to my own domain (particle physics).
> You must modify the `GLOSSARY` list inside the script to include the terminology relevant to your own meetings.

---

## Customizing for Other Languages

The pipeline is highly flexible and can be adapted for any language pair supported by Whisper and NLLB-200.

**1. Changing Target Language (MT)**

NLLB-200 supports 200+ languages. To change the output language, modify `TGT_LANG` in `live_en_tr.py`:

* **French:** `TGT_LANG = "fra_Latn"`
* **German:** `TGT_LANG = "deu_Latn"`
* **Spanish:** `TGT_LANG = "spa_Latn"`

**2. Changing Source Language (ASR)**

By default, the system is optimized for English input using `.en` models. If the source language is different (e.g., German to Turkish):

* **Language Setting:** Inside `ASRWorker`, change `language="en"` to your source language code (e.g., `language="de"`). Alternatively, set `language=None` to enable **auto-detection**.
* **Model Selection:** You must update the `WHISPER_SIZE` constant to a multilingual model. Change it from `"small.en"` to `"small"` (or `"medium"`, `"large-v3"` depending on your hardware) because `.en` models only understand English.

---



### 1. Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### 2. Prepare NLLB Model

To ensure reproducibility, download the exact CTranslate2 quantized version of the NLLB-200 model.

Install Hugging Face CLI:

```bash
pip install -U "huggingface_hub[cli]"
```

Download the model:

```bash
huggingface-cli download MuntasirHasan/nllb-200-distilled-600M-ct2 --local-dir nllb-200-ct2
```

---

## Directory Structure

```
project-root/
│
├── live_en_tr.py
├── requirements.txt
├── nllb-200-ct2/
└── README.md
```

---

## Run

```bash
python live_en_tr.py
```

---

## Performance Characteristics

- Execution mode: `cpu`
- Quantization: `int8`
- Thread queues use bounded `maxsize` to enforce backpressure

If processing latency exceeds real-time audio rate:

- Older frames are safely dropped
- Memory leaks are prevented
- OOM crashes are prevented

The system is optimized for **stability over maximum throughput**.
