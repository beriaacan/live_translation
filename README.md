# Hi everyone,

I’ve realized that my focus tends to evaporate during meetings when the discussion isn’t in my native language. Instead of pretending I catch every word, I decided to build a small real-time translation pipeline to compensate for both the language barrier and my occasionally wandering attention span.

I’m sharing the code here in case it’s useful to anyone else navigating multilingual meetings. Hopefully it saves you a few cognitive cycles.

# Real-Time English → Turkish Translation Pipeline

This project implements a real-time English-to-Turkish speech translation system designed for live meetings.
It was built to address focus loss and comprehension issues caused by non-native language discussions.

The system performs:

* 🎙️ Real-time speech capture
* 🧠 Speech-to-text transcription (ASR)
* 🌍 Machine translation (MT)
* 🛡️ Terminology preservation via glossary masking

---

## System Architecture

The pipeline follows **a** **producer–consumer architecture** with three non-blocking components:

### 1. Hardware Interface & Voice Activity Detection (VAD)

* Microphone input is read asynchronously on the main thread.
* **Silero VAD** (pinned to static revision  **`v4.0` to prevent arbitrary code execution risks) processes audio in** **512-sample frames** .
* When silence is detected, accumulated speech segments are pushed to the ASR queue.

This prevents unnecessary transcription calls and reduces compute load.

---

### 2. ASR Worker (Faster-Whisper)

* Consumes raw audio chunks from the queue.
* Uses  ****Faster-Whisper** running on** **CTranslate2 backend** .
* Maintains a rolling historical context window to reduce hallucination and improve transcription consistency.

Output: English text segments.

---

### 3. MT Worker (NLLB + Dynamic Buffering)

* Buffers incoming English text until:
  * A sentence boundary is detected (`.`,`?`,`!`)
  * OR a hard limit of **30 words** is reached

This ensures translation operates on complete semantic structures instead of fragmented input.

The translation model:

* **NLLB-200** converted to CTranslate2 format
* Runs in  **`cpu` mode with** `int8` quantization

---

## Terminology Protection (Glossary Mechanism)

Multilingual models often corrupt proper nouns or domain-specific terms due to subword tokenization.

To prevent this:

1. Protected terms (e.g. **`CMS`,** **`trackster`,** **`HGCAL`)
   → replaced with deterministic placeholders (QQA,QQB)**
2. Translation runs on masked text
3. Placeholders are restored post-translation

This guarantees **zero corruption of domain-specific vocabulary** .

---

## Installation

### 1. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare NLLB Model

Convert or download the NLLB model in **CTranslate2 format**
and place it in the project root as:

```
nllb-200-ct2/
```

Directory structure example:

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

* Execution mode:`cpu`
* Quantization: `int8`
* Thread queues use bounded  `maxsize` to enforce backpressure
* If processing latency exceeds real-time audio rate:
  * Older frames are safely dropped
  * Prevents memory leak
  * Prevents OOM crashes

The system is optimized for stability rather than maximum throughput.
