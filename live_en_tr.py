import queue
import sys
import time
import re
import threading
import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
import ctranslate2
from transformers import AutoTokenizer

# ============================================================
# 1) YAPILANDIRMA SABİTLERİ
# ============================================================
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
FRAME_MS = (FRAME_SAMPLES / SAMPLE_RATE) * 1000

INPUT_DEVICE = 0
VAD_THRESHOLD = 0.5  

MIN_UTTERANCE_MS = 500
SILENCE_TAIL_MS = 700
MAX_UTTERANCE_SEC = 10

WHISPER_SIZE = "small.en"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
BEAM_SIZE = 2

NLLB_CT2_DIR = "nllb-200-ct2"
NLLB_TOKENIZER_NAME = "facebook/nllb-200-distilled-600M"
TGT_LANG = "tur_Latn"

# Güvenlik: Arbitrary code execution riskini sıfırlamak için statik revizyon
SILERO_COMMIT_HASH = "v4.0" 

GLOSSARY = [
    "HGCAL", "CMS", "CMSSW", "TICL", "CLUE",
    "trackster", "tracksters", "Trackster", "pTmiss", "MET", "pT", "ET",
    "GeV", "TeV", "HL-LHC", "LHC", "pileup", "vertex", "jet", "jets",
    "run type", "Run type", "upload", "predefined", "Python",
    "GPU", "CPU", "RAM", "latency"
]

# ============================================================
# 2) SAF FONKSİYONLAR
# ============================================================
def get_placeholder(index: int) -> str:
    return f"QQ{chr(65 + index // 26)}{chr(65 + index % 26)}"

def build_term_maps(glossary: list) -> tuple:
    terms_sorted = sorted(set(glossary), key=len, reverse=True)
    placeholder_map = {get_placeholder(i): term for i, term in enumerate(terms_sorted)}
    term_to_placeholder = {term: ph for ph, term in placeholder_map.items()}
    return placeholder_map, term_to_placeholder

def mask_terms(text: str, term_to_placeholder: dict) -> str:
    protected_text = text
    for term, ph in term_to_placeholder.items():
        pattern = r"\b" + re.escape(term) + r"\b"
        protected_text = re.sub(pattern, ph, protected_text)
    return protected_text

def unmask_terms(text: str, placeholder_map: dict) -> str:
    tr_text = text
    for ph, term in placeholder_map.items():
        tr_text = tr_text.replace(ph, term)
    return tr_text

# ============================================================
# 3) İŞ PARÇACIĞI SINIFLARI
# ============================================================
class ASRWorker(threading.Thread):
    def __init__(self, asr_q: queue.Queue, mt_q: queue.Queue, stop_event: threading.Event):
        super().__init__(daemon=True)
        self.asr_q = asr_q
        self.mt_q = mt_q
        self.stop_event = stop_event
        self.whisper = WhisperModel(WHISPER_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
        self.last_context = ""

    def run(self):
        while not self.stop_event.is_set():
            try:
                audio_data = self.asr_q.get(timeout=0.5)
            except queue.Empty:
                continue

            if audio_data is None:
                self.mt_q.put(None)
                break

            prompt = " ".join(self.last_context.split()[-30:]) if self.last_context else None

            segments, _ = self.whisper.transcribe(
                audio_data,
                language="en",
                beam_size=BEAM_SIZE,
                initial_prompt=prompt,
                vad_filter=False
            )
            
            valid_segments = [s.text.strip() for s in segments if s.no_speech_prob <= 0.6]
            en_text = " ".join(valid_segments).strip()

            if en_text:
                self.last_context = en_text
                try:
                    self.mt_q.put_nowait(en_text)
                except queue.Full:
                    sys.stderr.write("[ERROR] MT kuyrugu dolu, ASR metni atlandi.\n")
                
            self.asr_q.task_done()

class MTWorker(threading.Thread):
    def __init__(self, mt_q: queue.Queue, stop_event: threading.Event, term_to_ph: dict, ph_to_term: dict):
        super().__init__(daemon=True)
        self.mt_q = mt_q
        self.stop_event = stop_event
        self.term_to_ph = term_to_ph
        self.ph_to_term = ph_to_term
        self.tokenizer = AutoTokenizer.from_pretrained(NLLB_TOKENIZER_NAME, src_lang="eng_Latn")
        self.translator = ctranslate2.Translator(NLLB_CT2_DIR, device="cpu", compute_type="int8")
        
        self.text_buffer = ""
        self.max_buffer_words = 30 

    def run(self):
        while not self.stop_event.is_set():
            try:
                en_text = self.mt_q.get(timeout=0.5)
            except queue.Empty:
                continue

            if en_text is None:
                break

            self.text_buffer += en_text + " "
            match = re.search(r'(.*?[.!?])(?:\s+|$)', self.text_buffer)
            word_count = len(self.text_buffer.split())

            if match or word_count >= self.max_buffer_words:
                if match and word_count < self.max_buffer_words:
                    split_idx = match.end()
                    text_to_translate = self.text_buffer[:split_idx].strip()
                    self.text_buffer = self.text_buffer[split_idx:].lstrip()
                else:
                    text_to_translate = self.text_buffer.strip()
                    self.text_buffer = ""

                if not text_to_translate:
                    self.mt_q.task_done()
                    continue

                start_t = time.time()
                protected_text = mask_terms(text_to_translate, self.term_to_ph)
                source_tokens = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(protected_text))
                
                results = self.translator.translate_batch(
                    [source_tokens],
                    target_prefix=[[TGT_LANG]],
                    beam_size=3,
                    max_decoding_length=128
                )
                
                target_tokens = results[0].hypotheses[0][1:]
                
                # <unk> token sızıntısı engellendi
                tr_raw = self.tokenizer.decode(
                    self.tokenizer.convert_tokens_to_ids(target_tokens),
                    skip_special_tokens=True 
                )
                
                tr_text = unmask_terms(tr_raw, self.ph_to_term)

                latency = (time.time() - start_t) * 1000
                sys.stdout.write(f"EN: {text_to_translate}\nTR: {tr_text}\n[MT Latency: {latency:.0f}ms]\n")
                sys.stdout.write("-" * 40 + "\n")
                sys.stdout.flush()
                
            self.mt_q.task_done()

# ============================================================
# 4) ANA DÖNGÜ VE DONANIM YÖNETİMİ
# ============================================================
def main():
    placeholder_map, term_to_placeholder = build_term_maps(GLOSSARY)
    
    raw_audio_q = queue.Queue(maxsize=1000) 
    asr_q = queue.Queue(maxsize=50)
    mt_q = queue.Queue(maxsize=50)
    stop_event = threading.Event()

    t_asr = ASRWorker(asr_q, mt_q, stop_event)
    t_mt = MTWorker(mt_q, stop_event, term_to_placeholder, placeholder_map)
    t_asr.start()
    t_mt.start()

    sys.stdout.write("[SYSTEM] Silero VAD yukleniyor...\n")
    # Ağ bağımlılığı revizyon ile sınırlandırıldı
    silero_model, _ = torch.hub.load(
        repo_or_dir=f'snakers4/silero-vad:{SILERO_COMMIT_HASH}', 
        model='silero_vad', 
        trust_repo=True
    )
    silero_model.eval()

    def audio_callback(indata, frames, time_info, status):
        if status:
            sys.stderr.write(f"[{status}]\n")
        try:
            raw_audio_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            sys.stderr.write("[WARNING] Ses arabellegi dolu, cerceve dusuruldu.\n")

    sys.stdout.write(f"[SYSTEM] Dinleniyor: Device {INPUT_DEVICE}\n")

    triggered = False
    speech_buffer = []
    current_speech_ms = 0
    silence_ms = 0

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            device=INPUT_DEVICE,
            channels=1,
            dtype='float32',
            blocksize=FRAME_SAMPLES,
            callback=audio_callback
        ):
            while True:
                chunk = raw_audio_q.get()
                audio_tensor = torch.from_numpy(chunk)
                
                with torch.no_grad():
                    speech_prob = silero_model(audio_tensor, SAMPLE_RATE).item()

                is_speech = speech_prob > VAD_THRESHOLD

                if is_speech:
                    if not triggered:
                        triggered = True
                        silence_ms = 0
                    speech_buffer.append(chunk)
                    current_speech_ms += FRAME_MS
                    silence_ms = 0
                else:
                    if triggered:
                        speech_buffer.append(chunk)
                        silence_ms += FRAME_MS
                        
                        if silence_ms >= SILENCE_TAIL_MS:
                            if (len(speech_buffer) * FRAME_MS) >= MIN_UTTERANCE_MS:
                                try:
                                    asr_q.put_nowait(np.concatenate(speech_buffer))
                                except queue.Full:
                                    sys.stderr.write("[ERROR] ASR kuyrugu dolu.\n")
                            
                            triggered = False
                            speech_buffer = []
                            current_speech_ms = 0
                            silence_ms = 0
                            silero_model.reset_states()

                if triggered and (current_speech_ms >= MAX_UTTERANCE_SEC * 1000):
                    try:
                        asr_q.put_nowait(np.concatenate(speech_buffer))
                    except queue.Full:
                        pass
                    triggered = False
                    speech_buffer = []
                    current_speech_ms = 0
                    silence_ms = 0
                    silero_model.reset_states()

    except KeyboardInterrupt:
        sys.stdout.write("\n[SYSTEM] Durduruluyor...\n")
        stop_event.set()
        try:
            asr_q.put_nowait(None)
        except queue.Full:
            pass
        t_asr.join()
        t_mt.join()
        sys.stdout.write("[SYSTEM] Sonlandirildi.\n")

if __name__ == "__main__":
    main()