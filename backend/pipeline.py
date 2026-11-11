import os
import math
import logging
import subprocess
import numpy as np
import soundfile as sf
import torch
import numba
from typing import List, Dict, Any, Tuple, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import fuzz

from backend.device import (
    DEVICE, TORCH_DTYPE, COMPUTE_TYPE,
    get_num_workers, get_threads_per_worker,
    get_default_model_choice, CPU_CONFIG
)
from backend.quran_data import normalize_arabic, get_surah_data
from backend.audio_utils import get_audio_duration_sec

logger = logging.getLogger(__name__)

AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "tarteel-base": {
        "id": "tarteel-base",
        "name": "Tarteel Base (Official SOTA • 100% Stable)",
        "hf_repo": "tarteel-ai/whisper-base-ar-quran",
        "params": "74M",
        "ram_estimate_gb": 0.15,
        "badge": "Recommended • Production SOTA",
        "description": "74M params • Official Tarteel Production Model • Zero Hallucinations • ~150 MB RAM",
        "recommended": True,
        "speed_estimate": "30×–50× Real Time on Apple M4"
    },
    "tarteel-large-v3": {
        "id": "tarteel-large-v3",
        "name": "Tarteel Large-v3 (Community Experimental)",
        "hf_repo": "ijyad/whisper-large-v3-Tarteel",
        "params": "1.55B",
        "ram_estimate_gb": 3.1,
        "badge": "Experimental (High WER)",
        "description": "1.55B params • Experimental 5k-step fine-tune (48% WER) • High Memory • Prone to hallucinations",
        "recommended": False,
        "speed_estimate": "1×–3× Real Time on CPU"
    }
}

# Global singletons for loaded models to avoid re-allocating memory
_VAD_MODEL = None
_VAD_UTILS = None
_WHISPER_STABLE_MODEL = None
_CURRENT_MODEL_NAME: Optional[str] = None

@numba.njit
def needleman_wunsch_dp(sim_matrix: np.ndarray, gap_penalty: float = -0.5) -> np.ndarray:
    """
    Optimized Needleman-Wunsch Dynamic Programming for global sequence alignment.
    Executes in milliseconds via Numba JIT.
    """
    N, M = sim_matrix.shape
    dp = np.zeros((N + 1, M + 1), dtype=np.float32)
    for i in range(1, N + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_penalty
    for j in range(1, M + 1):
        dp[0, j] = dp[0, j - 1] + gap_penalty

    for i in range(1, N + 1):
        for j in range(1, M + 1):
            m = dp[i - 1, j - 1] + sim_matrix[i - 1, j - 1]
            d = dp[i - 1, j] + gap_penalty
            ins = dp[i, j - 1] + gap_penalty
            if m >= d and m >= ins:
                dp[i, j] = m
            elif d >= ins:
                dp[i, j] = d
            else:
                dp[i, j] = ins
    return dp

@numba.njit
def backtrack_alignment(dp: np.ndarray, sim_matrix: np.ndarray, gap_penalty: float = -0.5) -> np.ndarray:
    """
    Backtracks the optimal alignment path from the DP matrix.
    Returns: Nx2 array of (canonical_word_idx, transcribed_word_idx) pairs.
    """
    N, M = sim_matrix.shape
    pairs = np.empty((N + M, 2), dtype=np.int32)
    pair_count = 0

    i, j = N, M
    while i > 0 and j > 0:
        score = dp[i, j]
        m = dp[i - 1, j - 1] + sim_matrix[i - 1, j - 1]
        d = dp[i - 1, j] + gap_penalty

        if abs(score - m) < 1e-4:
            pairs[pair_count, 0] = i - 1
            pairs[pair_count, 1] = j - 1
            pair_count += 1
            i -= 1
            j -= 1
        elif abs(score - d) < 1e-4:
            i -= 1
        else:
            j -= 1

    result = np.empty((pair_count, 2), dtype=np.int32)
    for k in range(pair_count):
        result[k, 0] = pairs[pair_count - 1 - k, 0]
        result[k, 1] = pairs[pair_count - 1 - k, 1]
    return result

def get_vad_model():
    """Lazy-loads Silero VAD model."""
    global _VAD_MODEL, _VAD_UTILS
    if _VAD_MODEL is None:
        logger.info("Loading Silero VAD model...")
        try:
            from silero_vad import load_silero_vad, get_speech_timestamps
            _VAD_MODEL = load_silero_vad()
            _VAD_UTILS = {"get_speech_timestamps": get_speech_timestamps}
            logger.info("Silero VAD loaded via silero_vad package.")
        except Exception as e:
            logger.warning(f"Could not load via silero_vad package ({e}). Trying torch.hub...")
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False
            )
            _VAD_MODEL = model
            (get_speech_timestamps, _, _, _, _) = utils
            _VAD_UTILS = {"get_speech_timestamps": get_speech_timestamps}
            logger.info("Silero VAD loaded via torch.hub.")
    return _VAD_MODEL, _VAD_UTILS

class UnifiedWhisperWrapper:
    """
    Standardizes interface across CTranslate2 (faster-whisper) and PyTorch (WhisperHF).
    Ensures .transcribe_original() and .align() work uniformly across all pipeline stages.
    """
    def __init__(self, model, model_type="faster", model_name="tarteel-large-v3"):
        self._model = model
        self.model_type = model_type
        self.model_name = model_name

    def transcribe_original(self, audio, **kwargs):
        if self.model_type == "faster":
            return self._model.transcribe_original(audio, **kwargs)
        else:
            hf_kwargs = kwargs.copy()
            hf_kwargs.pop("condition_on_previous_text", None)
            res = self._model.transcribe(audio, **hf_kwargs)
            return getattr(res, "segments", []), None

    def align(self, audio, text, language="ar", **kwargs):
        return self._model.align(audio, text, language=language, **kwargs)

    def __getattr__(self, name):
        return getattr(self._model, name)


def _load_tarteel_large_v3() -> UnifiedWhisperWrapper:
    """
    Loads ijyad/whisper-large-v3-Tarteel (1.55B parameters).
    Prioritizes Apple Silicon Metal (MPS) Float16 / CUDA acceleration.
    """
    import stable_whisper
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ct2_large_path = os.path.join(project_root, "models", "tarteel_large_v3_ct2_float16")
    if not os.path.exists(ct2_large_path):
        ct2_large_path = os.path.join(project_root, "models", "tarteel_large_v3_ct2_int8")

    if os.path.exists(ct2_large_path):
        ct2_device = "cpu" if DEVICE == "mps" else DEVICE
        ct2_compute_type = "int8" if ct2_device == "cpu" else COMPUTE_TYPE
        workers = get_num_workers()
        threads = get_threads_per_worker()
        logger.info(f"Loading {ct2_large_path} via faster-whisper on device='{ct2_device}', compute_type='{ct2_compute_type}', workers={workers}, threads={threads}...")
        try:
            m = stable_whisper.load_faster_whisper(
                ct2_large_path,
                device=ct2_device,
                compute_type=ct2_compute_type,
                cpu_threads=threads,
                num_workers=workers
            )
            return UnifiedWhisperWrapper(m, model_type="faster", model_name="tarteel-large-v3")
        except Exception as e:
            logger.warning(f"Failed loading CT2 large-v3 ({e}). Retrying with HuggingFace PyTorch pipeline...")

    local_hf_dir = os.path.join(project_root, "models", "whisper_large_v3_tarteel")
    if os.path.exists(local_hf_dir) and os.path.exists(os.path.join(local_hf_dir, "model.safetensors.index.json")):
        hf_model_id = local_hf_dir
        logger.info(f"Using local Hugging Face model directory: {hf_model_id}")
    else:
        hf_model_id = "ijyad/whisper-large-v3-Tarteel"

    hf_device = "mps" if DEVICE == "mps" else ("cuda" if DEVICE == "cuda" else "cpu")
    logger.info(f"Loading {hf_model_id} (1.55B params) on {hf_device} (TORCH_DTYPE={TORCH_DTYPE})...")
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        dtype = TORCH_DTYPE if hf_device in ("mps", "cuda") else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            hf_model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True
        ).to(hf_device)

        processor = AutoProcessor.from_pretrained(hf_model_id)
        pipe = pipeline(
            task="automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            max_new_tokens=128,
            chunk_length_s=30,
            torch_dtype=dtype,
            device=hf_device
        )
        m = stable_whisper.load_hf_whisper(
            hf_model_id,
            device=hf_device,
            pipeline=pipe
        )
        logger.info(f"Successfully loaded {hf_model_id} on {hf_device} (dtype={dtype}).")
        return UnifiedWhisperWrapper(m, model_type="hf", model_name="tarteel-large-v3")
    except Exception as e:
        logger.error(f"Failed to load {hf_model_id} on {hf_device}: {e}. Retrying with base fallback...", exc_info=True)
        return _load_tarteel_base()


def _load_tarteel_base() -> UnifiedWhisperWrapper:
    """
    Lazy-loads tarteel-ai/whisper-base-ar-quran wrapped with stable-ts and CTranslate2.
    Uses multi-worker INT8 parallel execution across CPU threads.
    """
    import stable_whisper

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ct2_local_path = os.path.join(project_root, "models", "tarteel_base_ct2_int8")
    if not os.path.exists(ct2_local_path):
        legacy_path = os.path.join(project_root, "models", "tarteel_whisper_ct2_int8")
        if os.path.exists(legacy_path):
            ct2_local_path = legacy_path

    if not os.path.exists(ct2_local_path):
        logger.info("Local CT2 model not found. Converting tarteel-ai/whisper-base-ar-quran to INT8...")
        try:
            os.makedirs(os.path.dirname(ct2_local_path), exist_ok=True)
            cmd = [
                "ct2-transformers-converter",
                "--model", "tarteel-ai/whisper-base-ar-quran",
                "--output_dir", ct2_local_path,
                "--quantization", "int8",
                "--low_cpu_mem_usage",
                "--force"
            ]
            subprocess.run(cmd, check=True)
            logger.info("Successfully converted model to CTranslate2 INT8 format.")
        except Exception as e:
            logger.warning(f"Could not convert local CT2 model: {e}. Falling back to standard model path.")
            ct2_local_path = "Systran/faster-whisper-base"

    model_target = ct2_local_path if os.path.exists(ct2_local_path) else "base"
    ct2_device = "cpu" if DEVICE == "mps" else DEVICE
    ct2_compute_type = "int8" if ct2_device == "cpu" else COMPUTE_TYPE
    workers = get_num_workers()
    threads = get_threads_per_worker()

    logger.info(f"Loading {model_target} via faster-whisper on device='{ct2_device}', compute_type='{ct2_compute_type}', workers={workers}, threads={threads}...")
    try:
        m = stable_whisper.load_faster_whisper(
            model_target,
            device=ct2_device,
            compute_type=ct2_compute_type,
            cpu_threads=threads,
            num_workers=workers
        )
        logger.info(f"Successfully loaded faster-whisper model ({model_target}) with {workers} parallel workers.")
        return UnifiedWhisperWrapper(m, model_type="faster", model_name="tarteel-base")
    except Exception as e:
        logger.warning(f"Failed loading faster-whisper model ({e}). Retrying with base fallback...")
        m = stable_whisper.load_faster_whisper(
            "base",
            device=ct2_device,
            compute_type=ct2_compute_type,
            cpu_threads=threads,
            num_workers=workers
        )
        return UnifiedWhisperWrapper(m, model_type="faster", model_name="tarteel-base")


_CURRENT_MODEL_NAME: Optional[str] = None
_WHISPER_STABLE_MODEL: Optional[UnifiedWhisperWrapper] = None
_CURRENT_WORKERS: Optional[int] = None

def invalidate_model_cache():
    """Frees cached model so changes in worker/thread allocation take effect immediately."""
    global _CURRENT_MODEL_NAME, _WHISPER_STABLE_MODEL, _CURRENT_WORKERS
    _WHISPER_STABLE_MODEL = None
    _CURRENT_MODEL_NAME = None
    _CURRENT_WORKERS = None
    import gc
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
            logger.info("Cleared Apple Silicon MPS cache.")
        except Exception as e:
            logger.warning(f"Error clearing MPS cache: {e}")
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

def get_alignment_model(model_name: str = "tarteel-large-v3"):
    """
    Lazy-loads and caches the requested model ('tarteel-large-v3' or 'tarteel-base').
    When switching models or worker pool sizes, frees previous model memory and clears cache.
    """
    global _CURRENT_MODEL_NAME, _WHISPER_STABLE_MODEL, _CURRENT_WORKERS

    req_name = "tarteel-large-v3" if ("large" in (model_name or "").lower()) else "tarteel-base"
    active_workers = get_num_workers()

    if _WHISPER_STABLE_MODEL is not None and _CURRENT_MODEL_NAME == req_name and _CURRENT_WORKERS == active_workers:
        return _WHISPER_STABLE_MODEL

    if _WHISPER_STABLE_MODEL is not None:
        logger.info(f"Reloading model: releasing '{_CURRENT_MODEL_NAME}' to initialize '{req_name}' with {active_workers} workers...")
        _WHISPER_STABLE_MODEL = None
        import gc
        gc.collect()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
                logger.info("Cleared Apple Silicon MPS cache.")
            except Exception as e:
                logger.warning(f"Error clearing MPS cache: {e}")
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    logger.info(f"Initializing alignment model: '{req_name}' with {active_workers} parallel workers...")
    if req_name == "tarteel-large-v3":
        _WHISPER_STABLE_MODEL = _load_tarteel_large_v3()
    else:
        _WHISPER_STABLE_MODEL = _load_tarteel_base()

    _CURRENT_MODEL_NAME = req_name
    _CURRENT_WORKERS = active_workers
    return _WHISPER_STABLE_MODEL


def get_models_info() -> Dict[str, Any]:
    """Returns available models catalog, active model, and hardware recommendation."""
    rec = get_default_model_choice()
    info = CPU_CONFIG.get_info()
    models_list = []
    for m_id, m_meta in AVAILABLE_MODELS.items():
        m_copy = m_meta.copy()
        m_copy["recommended"] = (m_id == rec)
        models_list.append(m_copy)

    return {
        "models": models_list,
        "active_model": _CURRENT_MODEL_NAME or rec,
        "recommended_model": rec,
        "hardware_recommendation": rec,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "device_name": info.get("cpu_model", "Apple Silicon")
    }

def trim_trailing_silence_rms(
    audio_np: np.ndarray,
    sr: int = 16000,
    threshold_db: float = -38.0,
    frame_ms: int = 25
) -> float:
    """
    Calculates the true speech end time by finding the drop in RMS energy
    to avoid reverb / room decay stretching the end of the last word.
    """
    if len(audio_np) == 0:
        return 0.0

    frame_len = int(sr * (frame_ms / 1000.0))
    if len(audio_np) < frame_len:
        return float(len(audio_np) / sr)

    total_frames = len(audio_np) // frame_len
    rms_values = []
    for i in range(total_frames):
        frame = audio_np[i * frame_len : (i + 1) * frame_len]
        rms = np.sqrt(np.mean(frame**2) + 1e-12)
        rms_db = 20 * np.log10(rms + 1e-9)
        rms_values.append(rms_db)

    last_active_idx = total_frames - 1
    for idx in range(total_frames - 1, -1, -1):
        if rms_values[idx] >= threshold_db:
            last_active_idx = idx
            break

    cushion_frames = int(100 / frame_ms)
    trim_frame = min(total_frames, last_active_idx + cushion_frames + 1)
    trimmed_duration = (trim_frame * frame_len) / sr
    return min(float(len(audio_np) / sr), max(0.1, trimmed_duration))

def reconcile_word_segments(
    detected_segments: List[Dict[str, Any]],
    expected_words: List[str],
    ayah_start_ms: int,
    ayah_end_ms: int
) -> List[Dict[str, Any]]:
    """
    Mandatory Word-Count Reconciliation:
    The canonical Quran text is sacred and MUST match the exact Uthmani word list 100%:
      - If len(detected) > len(expected): iteratively merge the two adjacent word segments
        that have the smallest time gap between them until counts match.
      - If len(detected) < len(expected): iteratively split the longest duration word segment
        into two equal halves until counts match.
      - If detected is empty: uniformly partition [ayah_start_ms, ayah_end_ms] across expected words.
      - Zip reconciled [start_ms, end_ms] with expected_words so every single canonical word
        has a guaranteed, continuous start and end timestamp.
    """
    num_expected = len(expected_words)
    if num_expected == 0:
        return []

    if not detected_segments:
        total_span = max(100, ayah_end_ms - ayah_start_ms)
        step = total_span / num_expected
        reconciled = []
        for i, word in enumerate(expected_words):
            w_start = int(round(ayah_start_ms + i * step))
            w_end = int(round(ayah_start_ms + (i + 1) * step))
            reconciled.append({
                "word_index": i + 1,
                "text_uthmani": word,
                "start_ms": w_start,
                "end_ms": w_end
            })
        return reconciled

    segs = [{"start_ms": float(s["start_ms"]), "end_ms": float(s["end_ms"])} for s in detected_segments]
    segs.sort(key=lambda s: s["start_ms"])

    while len(segs) > num_expected:
        min_gap = float("inf")
        merge_idx = 0
        for i in range(len(segs) - 1):
            gap = segs[i + 1]["start_ms"] - segs[i]["end_ms"]
            if gap < min_gap:
                min_gap = gap
                merge_idx = i

        merged_seg = {
            "start_ms": segs[merge_idx]["start_ms"],
            "end_ms": max(segs[merge_idx]["end_ms"], segs[merge_idx + 1]["end_ms"])
        }
        segs = segs[:merge_idx] + [merged_seg] + segs[merge_idx + 2 :]

    while len(segs) < num_expected:
        max_dur = -1.0
        split_idx = 0
        for i, s in enumerate(segs):
            dur = s["end_ms"] - s["start_ms"]
            if dur > max_dur:
                max_dur = dur
                split_idx = i

        target = segs[split_idx]
        mid = (target["start_ms"] + target["end_ms"]) / 2.0
        seg1 = {"start_ms": target["start_ms"], "end_ms": mid}
        seg2 = {"start_ms": mid, "end_ms": target["end_ms"]}
        segs = segs[:split_idx] + [seg1, seg2] + segs[split_idx + 1 :]

    # Strictly monotonic proportional distribution inside [ayah_start_ms, ayah_end_ms]
    raw_durations = [max(50.0, s["end_ms"] - s["start_ms"]) for s in segs]
    total_raw_dur = sum(raw_durations)
    available_span = max(float(num_expected * 60), float(ayah_end_ms - ayah_start_ms))
    scale_factor = available_span / total_raw_dur if total_raw_dur > 0 else 1.0

    curr_t = float(ayah_start_ms)
    result = []
    for i, word in enumerate(expected_words):
        w_dur = raw_durations[i] * scale_factor
        w_start = curr_t
        w_end = curr_t + w_dur
        curr_t = w_end
        result.append({
            "word_index": i + 1,
            "text_uthmani": word,
            "start_ms": int(round(w_start)),
            "end_ms": int(round(w_end))
        })
    if result:
        result[-1]["end_ms"] = ayah_end_ms

    return result

def is_standalone_istiadha(text: str) -> bool:
    norm = normalize_arabic(text)
    has_refuge = any(w in norm for w in ["اعوذ", "اوز", "استعيذ", "نعوذ", "اعود", "اود"])
    has_shaitan = any(w in norm for w in ["شيطان", "شيطن"])
    if not (has_refuge or has_shaitan):
        return False
    has_allah = any(w in norm for w in ["بالله", "بلله", "الله"])
    has_rajim = any(w in norm for w in ["رجيم", "الرجيم", "رجم"])
    if (has_refuge and has_allah) or (has_shaitan and has_rajim) or (has_refuge and has_shaitan):
        return True
    return fuzz.ratio("اعوذ بالله من الشيطان الرجيم", norm) >= 60

def is_standalone_basmala(text: str) -> bool:
    norm = normalize_arabic(text)
    has_bism = any(w in norm for w in ["بسم", "باسم", "بسمالله"])
    has_allah = any(w in norm for w in ["بالله", "بلله", "الله"])
    has_rah = any(w in norm for w in ["الرحمن", "الرحيم", "رحمن", "رحيم"])
    if (has_bism and has_allah and has_rah) or ("بسم الله" in norm and ("الرحمن" in norm or "الرحيم" in norm)):
        return True
    return fuzz.ratio("بسم الله الرحمن الرحيم", norm) >= 70

def run_alignment_pipeline(
    normalized_wav_path: str,
    surah_number: int,
    parts_meta: List[Dict[str, Any]],
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    recitation_start_sec: Optional[float] = None,
    start_ayah: int = 1,
    end_ayah: Optional[int] = None,
    expect_istiadha: bool = True,
    expect_basmala: bool = True,
    model_choice: str = "tarteel-large-v3"
) -> Dict[str, Any]:
    """
    Executes the Global Dynamic Programming Forced Alignment Architecture:
      Stage 1: Audio Loading & Initial Preamble Inspection (Isti'adha / Basmala)
      Stage 2: Full-Stream Word Transcription via Tarteel Whisper (condition_on_previous_text=False)
      Stage 3: Global Sequence Alignment (Needleman-Wunsch DP) to establish rock-solid Ayah boundaries
      Stage 4: Parallel Micro Forced Alignment (Stable-TS) & 100% Uthmani Word Reconciliation
    """
    def notify(stage: str, percent: int, msg: str, extra: Dict[str, Any] = None):
        if progress_callback:
            payload = {"stage": stage, "percent": percent, "message": msg}
            if extra:
                payload.update(extra)
            progress_callback(payload)
        logger.info(f"[{percent}%] ({stage}): {msg}")

    # Load canonical Quran data
    surah_data = get_surah_data(surah_number)
    all_canonical_ayahs = surah_data["ayahs"]
    surah_total_ayahs = len(all_canonical_ayahs)

    start_a = max(1, min(start_ayah or 1, surah_total_ayahs))
    end_a = max(start_a, min(end_ayah or surah_total_ayahs, surah_total_ayahs))

    canonical_ayahs = [a for a in all_canonical_ayahs if start_a <= a["number_in_surah"] <= end_a]
    total_ayahs = len(canonical_ayahs)
    total_audio_duration_sec = get_audio_duration_sec(normalized_wav_path)

    range_desc = f"Ayahs {start_a}–{end_a}" if (start_a > 1 or end_a < surah_total_ayahs) else "Full Surah"
    notify("init", 5, f"Loaded Surah {surah_number} ({surah_data['surah_name_en']}) — {range_desc} ({total_ayahs} Ayahs).")

    # Load audio into memory
    audio_np, sr = sf.read(normalized_wav_path, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)

    req_model = "tarteel-large-v3" if ("large" in (model_choice or "").lower()) else "tarteel-base"
    model_info = AVAILABLE_MODELS.get(req_model, AVAILABLE_MODELS["tarteel-large-v3"])
    notify("model_load", 10, f"Loading {model_info['name']} ({model_info['params']}) on {DEVICE.upper()} ({COMPUTE_TYPE})...")
    whisper_model = get_alignment_model(req_model)

    # Pre-warm numba DP functions
    dummy_sim = np.eye(2, dtype=np.float32)
    backtrack_alignment(needleman_wunsch_dp(dummy_sim), dummy_sim)

    preamble_meta = {
        "has_istiadha": False,
        "istiadha": None,
        "has_basmala": False,
        "basmala": None
    }

    # Stage 1: Inspect opening audio (first 12 seconds) for Isti'adha / Basmala
    rec_offset_sec = recitation_start_sec or 0.0
    if expect_istiadha or expect_basmala:
        notify("preamble", 15, "Inspecting opening audio for Isti'adha and Basmala...")
        head_dur = min(12.0, total_audio_duration_sec)
        head_audio = audio_np[: int(head_dur * sr)]
        try:
            head_segs, _ = whisper_model.transcribe_original(
                head_audio,
                language="ar",
                word_timestamps=True,
                condition_on_previous_text=False
            )
            head_words = []
            for s in head_segs:
                if hasattr(s, "words") and s.words:
                    head_words.extend(s.words)

            norm_head = [normalize_arabic(w.word) for w in head_words]

            # Isti'adha check
            if expect_istiadha:
                for i, w in enumerate(norm_head):
                    if w in ["الرجيم", "رجيم", "الرجم"] and i >= 1:
                        prefix = " ".join(norm_head[:i + 1])
                        if any(k in prefix for k in ["اعوذ", "اوز", "استعيذ", "نعوذ", "شيطان", "شيطن"]):
                            ist_end = int(round(head_words[i].end * 1000))
                            preamble_meta["has_istiadha"] = True
                            preamble_meta["istiadha"] = {
                                "text": "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَانِ ٱلرَّجِيمِ",
                                "start_ms": 0,
                                "end_ms": ist_end,
                                "duration_ms": ist_end
                            }
                            rec_offset_sec = max(rec_offset_sec, head_words[i].end)
                            logger.info(f"Detected Isti'adha preamble: [0ms - {ist_end}ms]")
                            break

            # Basmala check (only as unnumbered preamble if surah_number > 1 or start_a > 1)
            is_basmala_preamble_context = (surah_number > 1 or start_a > 1)
            if expect_basmala and is_basmala_preamble_context:
                bas_found = False
                for i, w in enumerate(norm_head):
                    if w in ["الرحيم", "رحيم"] and i >= 1:
                        prefix = " ".join(norm_head[:i + 1])
                        if any(k in prefix for k in ["بسم", "باسم"]) and any(k in prefix for k in ["رحمن", "الرحمن"]):
                            bas_start = int(round(head_words[0].start * 1000)) if not preamble_meta["has_istiadha"] else preamble_meta["istiadha"]["end_ms"]
                            bas_end = int(round(head_words[i].end * 1000))
                            preamble_meta["has_basmala"] = True
                            preamble_meta["basmala"] = {
                                "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
                                "start_ms": bas_start,
                                "end_ms": bas_end,
                                "duration_ms": max(100, bas_end - bas_start)
                            }
                            rec_offset_sec = max(rec_offset_sec, head_words[i].end)
                            bas_found = True
                            logger.info(f"Detected Basmala preamble from head words: [{bas_start}ms - {bas_end}ms]")
                            break

                # If not matched directly from words but expected: will anchor before first Ayah
                if not bas_found and expect_basmala:
                    logger.info("Basmala marked by user: will anchor before first Ayah start.")
        except Exception as e:
            logger.warning(f"Error inspecting preambles: {e}")

    # Stage 2: Transcribe Full Recitation Audio with faster-whisper
    all_transcribed_words = []
    num_workers = get_num_workers()

    parallel_tasks = []
    if len(parts_meta) > 1:
        # User explicitly specified split points in Web Studio
        for p in parts_meta:
            s_sec = float(p["start_sec"])
            e_sec = float(p["end_sec"])
            s_idx = int(s_sec * sr)
            e_idx = int(e_sec * sr)
            parallel_tasks.append({
                "part_index": p["part_index"],
                "start_sec": s_sec,
                "end_sec": e_sec,
                "audio": audio_np[s_idx:e_idx] if s_idx < len(audio_np) else p["part_file"]
            })
    else:
        # Auto-partition audio into parallel chunks matching allocated worker threads
        # Ensures 100% CPU multi-core utilization instead of stalling on a single thread
        chunk_count = min(num_workers, max(2, int(total_audio_duration_sec // 45.0))) if total_audio_duration_sec > 45.0 else 1
        if chunk_count > 1:
            step = total_audio_duration_sec / chunk_count
            overlap = 1.0  # 1.0s overlap to avoid cutting words at boundaries
            for i in range(chunk_count):
                s_sec = max(0.0, i * step - (overlap if i > 0 else 0.0))
                e_sec = min(total_audio_duration_sec, (i + 1) * step + (overlap if i < chunk_count - 1 else 0.0))
                s_idx = int(s_sec * sr)
                e_idx = int(e_sec * sr)
                parallel_tasks.append({
                    "part_index": i + 1,
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "audio": audio_np[s_idx:e_idx]
                })
        else:
            parallel_tasks.append({
                "part_index": 1,
                "start_sec": 0.0,
                "end_sec": total_audio_duration_sec,
                "audio": audio_np
            })

    total_chunks = len(parallel_tasks)
    notify(
        "transcribe_start",
        20,
        f"Transcribing audio stream across {total_chunks} parallel workers ({num_workers} threads allocated)..."
    )

    def transcribe_chunk_task(task):
        t_audio = task["audio"]
        t_offset = task["start_sec"]
        words_out = []
        try:
            segs, _ = whisper_model.transcribe_original(
                t_audio,
                language="ar",
                word_timestamps=True,
                condition_on_previous_text=False
            )
            for s in segs:
                if hasattr(s, "words") and s.words:
                    for w in s.words:
                        g_start = round(w.start + t_offset, 3)
                        g_end = round(w.end + t_offset, 3)
                        words_out.append({
                            "word": w.word.strip(),
                            "start": g_start,
                            "end": g_end
                        })
        except Exception as e:
            logger.error(f"Error transcribing chunk {task['part_index']}: {e}")
        return task["part_index"], words_out

    part_results = []
    completed_chunks = 0
    with ThreadPoolExecutor(max_workers=min(num_workers, total_chunks)) as executor:
        futures = {executor.submit(transcribe_chunk_task, t): t for t in parallel_tasks}
        for fut in as_completed(futures):
            res = fut.result()
            part_results.append(res)
            completed_chunks += 1
            pct = 20 + int((completed_chunks / total_chunks) * 24)
            notify(
                "transcribing",
                min(44, pct),
                f"Transcribing audio stream: Chunk {completed_chunks}/{total_chunks} completed...",
                extra={"completed_chunks": completed_chunks, "total_chunks": total_chunks}
            )

    # Sort parts by part_index and merge words
    part_results.sort(key=lambda x: x[0])
    for _, p_words in part_results:
        for w in p_words:
            # Respect user-specified or preamble offset
            if w["end"] <= rec_offset_sec:
                continue
            # Deduplicate any overlap across parts
            if all_transcribed_words and w["start"] < all_transcribed_words[-1]["end"] - 0.8:
                continue
            all_transcribed_words.append(w)

    notify("transcribe_done", 45, f"Transcribed {len(all_transcribed_words)} spoken words across recording.")

    # Stage 3: Flatten Canonical Words (excluding pure waqf signs for matching)
    canon_flat = []
    for a_idx, a in enumerate(canonical_ayahs):
        a_num = a["number_in_surah"]
        for w_idx, w in enumerate(a["words"]):
            norm = normalize_arabic(w)
            if norm:  # skip pure waqf marks during similarity alignment
                canon_flat.append({
                    "ayah_idx": a_idx,
                    "ayah_number": a_num,
                    "word_idx": w_idx + 1,
                    "text_uthmani": w,
                    "norm": norm
                })

    N = len(canon_flat)
    M = len(all_transcribed_words)
    logger.info(f"Running Global Sequence Alignment: {N} canonical words against {M} transcribed words...")

    # Fast Similarity Matrix
    sim_matrix = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        c_w = canon_flat[i]["norm"]
        for j in range(M):
            t_w = normalize_arabic(all_transcribed_words[j]["word"])
            if c_w == t_w:
                sim_matrix[i, j] = 2.0
            elif abs(len(c_w) - len(t_w)) <= 3:
                r = fuzz.ratio(c_w, t_w)
                if r >= 75:
                    sim_matrix[i, j] = 1.0 + (r - 75) / 25.0
                elif r >= 50:
                    sim_matrix[i, j] = (r - 50) / 50.0
                else:
                    sim_matrix[i, j] = -1.0
            else:
                sim_matrix[i, j] = -1.0

    # Execute Needleman-Wunsch DP
    dp = needleman_wunsch_dp(sim_matrix, gap_penalty=-0.5)
    aligned_pairs = backtrack_alignment(dp, sim_matrix, gap_penalty=-0.5)
    logger.info(f"Global Alignment completed: {len(aligned_pairs)} matched word pairs.")

    # Group matched words by Ayah number
    ayah_matched_words = {a["number_in_surah"]: [] for a in canonical_ayahs}
    for c_idx, t_idx in aligned_pairs:
        a_num = canon_flat[c_idx]["ayah_number"]
        ayah_matched_words[a_num].append(all_transcribed_words[t_idx])

    # Finalize Basmala anchor if marked by user and not yet detected
    first_ayah_num = canonical_ayahs[0]["number_in_surah"]
    first_ayah_matches = ayah_matched_words.get(first_ayah_num, [])
    if expect_basmala and (surah_number > 1 or start_a > 1) and not preamble_meta["has_basmala"]:
        if first_ayah_matches and first_ayah_matches[0]["start"] > 1.2:
            bas_end_ms = int(round(first_ayah_matches[0]["start"] * 1000))
            preamble_meta["has_basmala"] = True
            preamble_meta["basmala"] = {
                "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
                "start_ms": preamble_meta["istiadha"]["end_ms"] if preamble_meta["has_istiadha"] else 0,
                "end_ms": bas_end_ms,
                "duration_ms": bas_end_ms - (preamble_meta["istiadha"]["end_ms"] if preamble_meta["has_istiadha"] else 0)
            }
            logger.info(f"Anchored Basmala preamble before Ayah {first_ayah_num}: [{preamble_meta['basmala']['start_ms']}ms - {bas_end_ms}ms]")

    # Stage 4: Determine Ayah Boundaries & Parallel Micro-Alignment
    notify("alignment_start", 50, f"Aligning {total_ayahs} Ayahs in parallel across {num_workers} workers...")

    # Determine baseline boundary [start_sec, end_sec] for each Ayah
    ayah_tasks = []
    prev_boundary_sec = 0.0
    if preamble_meta["has_basmala"]:
        prev_boundary_sec = preamble_meta["basmala"]["end_ms"] / 1000.0
    elif preamble_meta["has_istiadha"]:
        prev_boundary_sec = preamble_meta["istiadha"]["end_ms"] / 1000.0

    # Pre-extract clean word clusters for each Ayah to enable lookahead boundary planning
    ayah_clusters = []
    for idx, a in enumerate(canonical_ayahs):
        a_num = a["number_in_surah"]
        m_words = ayah_matched_words.get(a_num, [])
        valid_words = []
        if m_words:
            clusters = [[m_words[0]]]
            for w in m_words[1:]:
                if w["start"] - clusters[-1][-1]["end"] < 4.0:
                    clusters[-1].append(w)
                else:
                    clusters.append([w])
            valid_words = max(clusters, key=len)
        ayah_clusters.append(valid_words)

    for idx, a in enumerate(canonical_ayahs):
        a_num = a["number_in_surah"]
        exp_words = a["words"]
        canon_text = a["text_uthmani"]
        exp_count = max(1, len(exp_words))

        # Expected duration bounds: typical Quranic recitation rate is 0.4s - 2.8s per word
        min_expected_dur = max(1.5, exp_count * 0.40)
        max_expected_dur = max(4.0, exp_count * 2.80)

        c = ayah_clusters[idx]
        if idx == 0:
            a_start_sec = max(prev_boundary_sec, (c[0]["start"] - 0.20) if c else prev_boundary_sec)
        else:
            cand_s = (c[0]["start"] - 0.20) if c else prev_boundary_sec
            a_start_sec = max(prev_boundary_sec, cand_s)

        # Look ahead for the onset of the next matched Ayah
        next_s = None
        for k in range(idx + 1, len(canonical_ayahs)):
            if ayah_clusters[k]:
                next_s = ayah_clusters[k][0]["start"] - 0.15
                break

        if idx == len(canonical_ayahs) - 1:
            # Final Ayah: extend to natural conclusion of the recording
            a_end_sec = total_audio_duration_sec
        elif next_s is not None and next_s > a_start_sec:
            # Lookahead boundary: extend audio slice up to next Ayah's onset so prolonged madd/tajweed is captured
            a_end_sec = min(total_audio_duration_sec - 0.5, max(a_start_sec + min_expected_dur, next_s))
        else:
            raw_e = c[-1]["end"] if c else (a_start_sec + exp_count * 1.5)
            a_end_sec = min(total_audio_duration_sec - 0.5, max(a_start_sec + min_expected_dur, raw_e + 0.5))

        prev_boundary_sec = a_end_sec

        ayah_tasks.append({
            "ayah_number": a_num,
            "canonical_text": canon_text,
            "expected_words": exp_words,
            "start_sec": a_start_sec,
            "end_sec": a_end_sec,
            "audio_slice": audio_np[int(a_start_sec * sr) : int(a_end_sec * sr)]
        })

    # Parallel Micro Forced Alignment with Stable-TS
    def align_single_ayah_task(task):
        a_num = task["ayah_number"]
        canon = task["canonical_text"]
        exp_words = task["expected_words"]
        a_start_ms = int(round(task["start_sec"] * 1000))
        a_end_ms = int(round(task["end_sec"] * 1000))
        a_audio = task["audio_slice"]

        detected = []
        try:
            aligned = whisper_model.align(a_audio, canon, language="ar")
            if hasattr(aligned, "all_words"):
                for w in aligned.all_words():
                    w_s = a_start_ms + int(round(w.start * 1000))
                    w_e = a_start_ms + int(round(w.end * 1000))
                    detected.append({"text": w.word, "start_ms": w_s, "end_ms": w_e})
        except Exception as e:
            logger.warning(f"Micro-alignment error on Ayah {a_num}: {e}")

        # If micro-align failed or returned no words, fall back to global DP matched words
        if not detected and a_num in ayah_matched_words and ayah_matched_words[a_num]:
            for w in ayah_matched_words[a_num]:
                detected.append({
                    "text": w["word"],
                    "start_ms": int(round(w["start"] * 1000)),
                    "end_ms": int(round(w["end"] * 1000))
                })

        reconciled = reconcile_word_segments(detected, exp_words, a_start_ms, a_end_ms)
        return {
            "ayah_number": a_num,
            "text_uthmani": canon,
            "start_ms": a_start_ms,
            "end_ms": a_end_ms,
            "duration_ms": max(100, a_end_ms - a_start_ms),
            "word_count": len(reconciled),
            "words": reconciled
        }

    aligned_ayahs_output = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        align_futures = {executor.submit(align_single_ayah_task, t): t["ayah_number"] for t in ayah_tasks}
        completed_ayahs = 0
        for fut in as_completed(align_futures):
            res = fut.result()
            aligned_ayahs_output.append(res)
            completed_ayahs += 1
            pct = 50 + int((completed_ayahs / max(1, total_ayahs)) * 48)
            notify(
                "ayah_aligned",
                min(98, pct),
                f"Aligned Ayah {res['ayah_number']}/{total_ayahs} ({res['word_count']} words)",
                {"current_ayah": res["ayah_number"], "total_ayahs": total_ayahs}
            )

    # Sort in Quranic sequence
    aligned_ayahs_output.sort(key=lambda x: x["ayah_number"])

    notify("complete", 100, "Alignment complete! Ready for karaoke verification and export.")

    final_result = {
        "surah_number": surah_number,
        "surah_name_ar": surah_data["surah_name_ar"],
        "surah_name_en": surah_data["surah_name_en"],
        "start_ayah": start_a,
        "end_ayah": end_a,
        "is_partial": (start_a > 1 or end_a < surah_total_ayahs),
        "total_duration_ms": int(round(total_audio_duration_sec * 1000)),
        "parts_processed": total_chunks,
        "model_used": f"{model_info['hf_repo']} ({model_info['name']})",
        "model_choice": req_model,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "preamble": preamble_meta,
        "ayahs": aligned_ayahs_output
    }

    return final_result


def run_multi_segment_pipeline(
    normalized_wav_path: str,
    segments: List[Dict[str, Any]],
    work_dir: str,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    model_choice: str = "tarteel-base"
) -> Dict[str, Any]:
    """
    Executes Forced Alignment for Salat Jama'ah / Multi-Surah Recitation.
    Takes a single continuous audio/video file and a list of user-defined segments,
    such as:
      Segment 1: [00:04 - 00:48] -> Surah 1 (Al-Fatihah), Ayahs 1-7
      Segment 2: [00:52 - 02:30] -> Surah 67 (Al-Mulk), Ayahs 1-10
      Segment 3: [03:45 - 04:30] -> Surah 1 (Al-Fatihah), Ayahs 1-7 (Rak'ah 2)
      Segment 4: [04:32 - 06:10] -> Surah 67 (Al-Mulk), Ayahs 11-20

    For each segment:
      1. Slices the pristine audio WAV in memory.
      2. Runs the 4-Stage Needleman-Wunsch DP alignment for that segment's Surah & Ayahs.
      3. Offsets all word & ayah timestamps by the segment's start time in milliseconds,
         yielding global timeline positions.
      4. Merges into a unified Salat JSON output containing both structured segments
         and a flat chronological `all_ayahs` stream for direct karaoke playback.
    """
    def notify(stage: str, percent: int, msg: str, extra: Dict[str, Any] = None):
        if progress_callback:
            payload = {"stage": stage, "percent": percent, "message": msg}
            if extra:
                payload.update(extra)
            progress_callback(payload)
        logger.info(f"[{percent}%] (Salat Multi-Segment): {msg}")

    if not segments:
        raise ValueError("At least one recitation segment must be specified for Salat Jama'ah alignment.")

    # Sort segments by start time
    sorted_segments = sorted(segments, key=lambda s: float(s.get("start_sec", 0.0)))
    total_segments = len(sorted_segments)

    notify("init", 2, f"Preparing Salat Jama'ah alignment for {total_segments} recitation segment(s)...")

    # Read the full recording
    audio_np, sr = sf.read(normalized_wav_path, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    total_audio_duration_sec = len(audio_np) / float(sr)

    os.makedirs(work_dir, exist_ok=True)
    processed_segments: List[Dict[str, Any]] = []
    all_ayahs: List[Dict[str, Any]] = []
    last_model_used = ""

    for idx, seg in enumerate(sorted_segments):
        seg_id = seg.get("segment_id", idx + 1)
        seg_label = seg.get("label") or f"Segment {idx + 1}"
        surah_num = int(seg.get("surah_number", 1))
        start_ayah = int(seg.get("start_ayah", 1))
        end_ayah = int(seg["end_ayah"]) if seg.get("end_ayah") is not None else None
        has_istiadha = bool(seg.get("has_istiadha", True))
        has_basmala = bool(seg.get("has_basmala", True))

        s_sec = max(0.0, float(seg.get("start_sec", 0.0)))
        e_sec = min(total_audio_duration_sec, float(seg.get("end_sec", total_audio_duration_sec)))
        if e_sec <= s_sec + 0.5:
            logger.warning(f"Segment {seg_label} has invalid duration [{s_sec}s - {e_sec}s]. Adjusting end to {s_sec + 2.0}s.")
            e_sec = min(total_audio_duration_sec, s_sec + 2.0)

        seg_start_idx = int(s_sec * sr)
        seg_end_idx = int(e_sec * sr)
        seg_audio = audio_np[seg_start_idx:seg_end_idx]

        seg_wav_path = os.path.join(work_dir, f"segment_{seg_id}.wav")
        sf.write(seg_wav_path, seg_audio, sr)

        base_pct = 5 + int((idx / total_segments) * 90)
        seg_pct_span = int(90 / total_segments)

        def make_segment_progress_cb(seg_idx=idx, s_label=seg_label, b_pct=base_pct, p_span=seg_pct_span):
            def cb(p_info: Dict[str, Any]):
                sub_pct = p_info.get("percent", 0)
                curr_pct = b_pct + int((sub_pct / 100.0) * p_span)
                sub_msg = p_info.get("message", "")
                sub_stage = p_info.get("stage", "aligning")
                # Prevent intermediate segments from signaling overall job completion
                if sub_stage in ("complete", "completed"):
                    sub_stage = "aligning"
                    sub_msg = f"Segment {seg_idx + 1}/{total_segments} aligned"
                notify(
                    sub_stage,
                    min(96, curr_pct),
                    f"[{seg_idx + 1}/{total_segments}] {s_label}: {sub_msg}",
                    extra={
                        "current_segment": seg_idx + 1,
                        "total_segments": total_segments,
                        "segment_label": s_label,
                        "current_ayah": p_info.get("current_ayah"),
                        "total_ayahs": p_info.get("total_ayahs")
                    }
                )
            return cb

        logger.info(f"Processing segment {seg_id} '{seg_label}' (Surah {surah_num}) [{s_sec:.2f}s - {e_sec:.2f}s]...")
        seg_result = run_alignment_pipeline(
            normalized_wav_path=seg_wav_path,
            surah_number=surah_num,
            parts_meta=[],
            progress_callback=make_segment_progress_cb(),
            recitation_start_sec=0.0,
            start_ayah=start_ayah,
            end_ayah=end_ayah,
            expect_istiadha=has_istiadha,
            expect_basmala=has_basmala,
            model_choice=model_choice
        )

        last_model_used = seg_result.get("model_used", last_model_used)
        offset_ms = int(round(s_sec * 1000))

        # Adjust preamble timestamps with global offset
        preamble = seg_result.get("preamble") or {}
        if preamble.get("has_istiadha") and preamble.get("istiadha"):
            preamble["istiadha"]["start_ms"] += offset_ms
            preamble["istiadha"]["end_ms"] += offset_ms

        if preamble.get("has_basmala") and preamble.get("basmala"):
            preamble["basmala"]["start_ms"] += offset_ms
            preamble["basmala"]["end_ms"] += offset_ms

        # Adjust ayah & word timestamps with global offset
        seg_ayahs = seg_result.get("ayahs") or []
        for ayah in seg_ayahs:
            ayah["start_ms"] += offset_ms
            ayah["end_ms"] += offset_ms
            ayah["segment_id"] = seg_id
            ayah["segment_label"] = seg_label
            ayah["surah_number"] = surah_num
            ayah["surah_name_en"] = seg_result["surah_name_en"]
            ayah["surah_name_ar"] = seg_result["surah_name_ar"]

            if ayah.get("words"):
                for w in ayah["words"]:
                    w["start_ms"] += offset_ms
                    w["end_ms"] += offset_ms

            all_ayahs.append(ayah)

        processed_seg = {
            "segment_id": seg_id,
            "label": seg_label,
            "surah_number": surah_num,
            "surah_name_ar": seg_result["surah_name_ar"],
            "surah_name_en": seg_result["surah_name_en"],
            "start_ayah": seg_result["start_ayah"],
            "end_ayah": seg_result["end_ayah"],
            "is_partial": seg_result["is_partial"],
            "start_sec": s_sec,
            "end_sec": e_sec,
            "start_ms": offset_ms,
            "end_ms": int(round(e_sec * 1000)),
            "duration_ms": int(round((e_sec - s_sec) * 1000)),
            "preamble": preamble,
            "ayahs": seg_ayahs
        }
        processed_segments.append(processed_seg)

    # Sort flat ayahs by start_ms
    all_ayahs.sort(key=lambda a: a["start_ms"])

    notify("complete", 100, f"Salat recitation alignment complete! Aligned {len(all_ayahs)} Ayahs across {total_segments} segment(s).")

    final_result = {
        "mode": "salat_jammat",
        "total_duration_ms": int(round(total_audio_duration_sec * 1000)),
        "segments_count": len(processed_segments),
        "model_used": last_model_used or model_choice,
        "model_choice": model_choice,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "segments": processed_segments,
        "all_ayahs": all_ayahs
    }

    return final_result

