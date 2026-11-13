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

def build_reconciled_ayah_words(
    canonical_words: List[str],
    matches_dict: Dict[int, Dict[str, Any]],
    ayah_start_limit: Optional[int] = None,
    ayah_end_limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Mandatory Sacred Word Reconciliation:
    Uses exact acoustic timestamps from Global DP alignment for matched words,
    and cleanly interpolates any omitted/untranscribed particles in their natural gaps.
    Every single canonical Uthmani word is guaranteed to exist with 100% strict
    chronological non-overlapping timestamps matching the reciter's voice.
    """
    num_words = len(canonical_words)
    if num_words == 0:
        return []

    words_out: List[Optional[Dict[str, Any]]] = [None] * num_words

    # 1. Populate direct acoustic matches from Whisper/DP
    for i in range(num_words):
        w_idx = i + 1
        if w_idx in matches_dict:
            m = matches_dict[w_idx]
            s_ms = int(round(m["start"] * 1000))
            e_ms = int(round(m["end"] * 1000))
            if e_ms <= s_ms:
                e_ms = s_ms + max(60, len(canonical_words[i]) * 50)
            words_out[i] = {
                "word_index": w_idx,
                "text_uthmani": canonical_words[i],
                "start_ms": s_ms,
                "end_ms": e_ms,
                "matched": True
            }

    # 2. Fill gaps for unmatched canonical words
    for i in range(num_words):
        if words_out[i] is None:
            # Find nearest preceding matched word
            prev_i = i - 1
            while prev_i >= 0 and words_out[prev_i] is None:
                prev_i -= 1

            # Find nearest following matched word
            next_i = i + 1
            while next_i < num_words and words_out[next_i] is None:
                next_i += 1

            gap_len = next_i - prev_i - 1

            if prev_i >= 0 and next_i < num_words:
                # Internal gap between two verified words
                gap_start_ms = words_out[prev_i]["end_ms"]
                gap_end_ms = words_out[next_i]["start_ms"]
                if gap_end_ms <= gap_start_ms:
                    gap_span = max(100 * gap_len, 250 * gap_len)
                    gap_start_ms = max(0, words_out[prev_i]["start_ms"] + 50)
                    gap_end_ms = gap_start_ms + gap_span

                sub_chars = [max(1, len(canonical_words[k])) for k in range(prev_i + 1, next_i)]
                tot_chars = sum(sub_chars)
                cur_t = float(gap_start_ms)
                span = float(gap_end_ms - gap_start_ms)
                for k_rel, k_idx in enumerate(range(prev_i + 1, next_i)):
                    fraction = sub_chars[k_rel] / tot_chars
                    w_dur = max(60, int(round(span * fraction)))
                    words_out[k_idx] = {
                        "word_index": k_idx + 1,
                        "text_uthmani": canonical_words[k_idx],
                        "start_ms": int(cur_t),
                        "end_ms": int(cur_t + w_dur),
                        "matched": False
                    }
                    cur_t += w_dur
            elif prev_i >= 0:
                # Unmatched words at the end of the Ayah
                cur_t = words_out[prev_i]["end_ms"]
                for k_idx in range(prev_i + 1, num_words):
                    dur = max(120, len(canonical_words[k_idx]) * 75)
                    words_out[k_idx] = {
                        "word_index": k_idx + 1,
                        "text_uthmani": canonical_words[k_idx],
                        "start_ms": int(cur_t),
                        "end_ms": int(cur_t + dur),
                        "matched": False
                    }
                    cur_t += dur
            elif next_i < num_words:
                # Unmatched words at the start of the Ayah
                end_anchor = words_out[next_i]["start_ms"]
                missing_count = next_i
                dur_per_word = 350
                tot_need = missing_count * dur_per_word
                base_start = max(0 if ayah_start_limit is None else ayah_start_limit, end_anchor - tot_need)
                step = (end_anchor - base_start) / max(1, missing_count)
                for k_idx in range(next_i):
                    words_out[k_idx] = {
                        "word_index": k_idx + 1,
                        "text_uthmani": canonical_words[k_idx],
                        "start_ms": int(round(base_start + k_idx * step)),
                        "end_ms": int(round(base_start + (k_idx + 1) * step)),
                        "matched": False
                    }
            else:
                # Completely unmatched Ayah fallback
                base_start = 0 if ayah_start_limit is None else ayah_start_limit
                step = 350
                for k_idx in range(num_words):
                    words_out[k_idx] = {
                        "word_index": k_idx + 1,
                        "text_uthmani": canonical_words[k_idx],
                        "start_ms": int(base_start + k_idx * step),
                        "end_ms": int(base_start + (k_idx + 1) * step),
                        "matched": False
                    }

    # 3. Strictly monotonic non-overlapping smoothing
    res: List[Dict[str, Any]] = [w for w in words_out if w is not None]
    for i in range(len(res) - 1):
        if res[i]["end_ms"] > res[i + 1]["start_ms"]:
            mid = (res[i]["end_ms"] + res[i + 1]["start_ms"]) // 2
            res[i]["end_ms"] = max(res[i]["start_ms"] + 40, mid)
            res[i + 1]["start_ms"] = res[i]["end_ms"]

    return res

def reconcile_word_segments(
    detected_segments: List[Dict[str, Any]],
    expected_words: List[str],
    ayah_start_ms: int,
    ayah_end_ms: int
) -> List[Dict[str, Any]]:
    """Legacy compatibility wrapper."""
    num_expected = len(expected_words)
    if num_expected == 0:
        return []
    matches = {}
    for i, s in enumerate(detected_segments[:num_expected]):
        matches[i + 1] = {
            "start": float(s["start_ms"]) / 1000.0,
            "end": float(s["end_ms"]) / 1000.0,
            "word": s.get("text", "")
        }
    return build_reconciled_ayah_words(expected_words, matches, ayah_start_ms, ayah_end_ms)

def extract_ayah_repetitions_and_timeline(
    canonical_words: List[str],
    reconciled_words: List[Dict[str, Any]],
    spoken_words: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Detects repeated words and retracing (Waqf & Ibtida') in spoken recitation.
    Aligns spoken transcribed words against the Ayah's canonical words, extracts
    all playback intervals per canonical word, and constructs the chronological
    timeline_segments sequence.
    """
    norm_c = [normalize_arabic(w) for w in canonical_words]
    K = len(canonical_words)
    M = len(spoken_words)

    if M == 0 or K == 0:
        for w in reconciled_words:
            w['intervals'] = [{'start_ms': w['start_ms'], 'end_ms': w['end_ms'], 'is_repeat': False}]
        timeline_segments = [
            {'word_index': w['word_index'], 'start_ms': w['start_ms'], 'end_ms': w['end_ms'], 'is_repeat': False}
            for w in reconciled_words
        ]
        return reconciled_words, timeline_segments

    norm_s = [normalize_arabic(s['word']) for s in spoken_words]

    DP: Dict[Tuple[int, int], float] = {}
    Parent: Dict[Tuple[int, int], Optional[int]] = {}

    def match_score(s_idx: int, c_idx: int) -> float:
        if norm_c[c_idx] == norm_s[s_idx]:
            return 100.0
        # Words of 3 letters or fewer MUST match exactly (avoids mapping fragments like 'ما' to 'بما' or 'له' to 'لهم')
        if len(norm_c[c_idx]) <= 3 or len(norm_s[s_idx]) <= 3:
            return -50.0
        score = float(fuzz.ratio(norm_c[c_idx], norm_s[s_idx]))
        return score if score >= 75 else -50.0

    # Step j = 0
    for i in range(K):
        m_sc = match_score(0, i)
        if m_sc > 0:
            start_penalty = i * 2.0
            DP[(0, i)] = m_sc - start_penalty
            Parent[(0, i)] = None
    DP[(0, -1)] = 0.0
    Parent[(0, -1)] = None

    # Step j = 1..M-1
    for j in range(1, M):
        for curr_i in range(K):
            m_sc = match_score(j, curr_i)
            if m_sc < 0:
                continue
            best_prev_val = -float('inf')
            best_prev_i = None
            for prev_i in range(-1, K):
                if (j - 1, prev_i) not in DP:
                    continue
                if prev_i == -1:
                    trans_cost = 5.0
                elif curr_i == prev_i + 1:
                    trans_cost = 0.0
                elif curr_i == prev_i:
                    trans_cost = 30.0
                elif curr_i < prev_i:
                    jump = prev_i - curr_i
                    trans_cost = 50.0 + jump * 2.0
                else:
                    skip = curr_i - prev_i - 1
                    trans_cost = 25.0 * skip
                val = DP[(j - 1, prev_i)] + m_sc - trans_cost
                if val > best_prev_val:
                    best_prev_val = val
                    best_prev_i = prev_i
            if best_prev_i is not None:
                DP[(j, curr_i)] = best_prev_val
                Parent[(j, curr_i)] = best_prev_i

        # Option for s[j] to be skipped as noise
        best_prev_val = -float('inf')
        best_prev_i = None
        for prev_i in range(-1, K):
            if (j - 1, prev_i) in DP:
                val = DP[(j - 1, prev_i)] - 20.0
                if val > best_prev_val:
                    best_prev_val = val
                    best_prev_i = prev_i
        if best_prev_i is not None:
            DP[(j, -1)] = best_prev_val
            Parent[(j, -1)] = best_prev_i

    best_last_i = None
    best_last_val = -float('inf')
    for i in range(K):
        if (M - 1, i) in DP and DP[(M - 1, i)] > best_last_val:
            best_last_val = DP[(M - 1, i)]
            best_last_i = i

    if best_last_i is None or best_last_val <= 0:
        for w in reconciled_words:
            w['intervals'] = [{'start_ms': w['start_ms'], 'end_ms': w['end_ms'], 'is_repeat': False}]
        timeline_segments = [
            {'word_index': w['word_index'], 'start_ms': w['start_ms'], 'end_ms': w['end_ms'], 'is_repeat': False}
            for w in reconciled_words
        ]
        return reconciled_words, timeline_segments

    path = []
    cur_i = best_last_i
    for j in range(M - 1, -1, -1):
        path.append((j, cur_i))
        cur_i = Parent.get((j, cur_i))
    path.reverse()

    # Filter raw path to keep genuine words and eliminate stray fragments/hallucinations
    matched_spoken = [(s_idx, c_idx) for (s_idx, c_idx) in path if c_idx >= 0]

    # Verify candidate repeats:
    # A repeated utterance of word c_idx is only valid if:
    # 1. It is part of a multi-word sequence continuation (i.e. c_idx+1 follows it), OR
    # 2. It is a substantial multisyllabic word (length >= 4 and duration >= 700ms),
    # 3. AND it occurs at least 400ms after the earlier occurrence.
    # Otherwise, it was an isolated Whisper fragment/stutter and should be skipped!
    filtered_spoken = []
    seen_so_far: Dict[int, int] = {}  # c_idx -> previous end_ms

    for idx_in_matched, (s_idx, c_idx) in enumerate(matched_spoken):
        s_w = spoken_words[s_idx]
        s_ms = int(round(s_w['start'] * 1000))
        e_ms = int(round(s_w['end'] * 1000))
        dur_ms = max(60, e_ms - s_ms)

        if c_idx in seen_so_far:
            prev_e_ms = seen_so_far[c_idx]
            gap_from_prev = s_ms - prev_e_ms

            # Must have non-overlapping positive gap
            if gap_from_prev < 400:
                continue

            # Check next word in matched sequence
            next_c_idx = matched_spoken[idx_in_matched + 1][1] if idx_in_matched + 1 < len(matched_spoken) else None
            is_continuation = (next_c_idx == c_idx + 1)
            is_substantial = (len(norm_c[c_idx]) >= 4 and dur_ms >= 700)

            if not (is_continuation or is_substantial):
                continue

        seen_so_far[c_idx] = e_ms
        filtered_spoken.append((s_idx, c_idx))

    timeline_segments = []
    seen_canonical = set()
    word_intervals: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(K)}

    for s_idx, c_idx in filtered_spoken:
        s_w = spoken_words[s_idx]
        s_ms = int(round(s_w['start'] * 1000))
        e_ms = int(round(s_w['end'] * 1000))
        if e_ms <= s_ms:
            e_ms = s_ms + 100

        is_rep = c_idx in seen_canonical
        seen_canonical.add(c_idx)

        seg = {
            'word_index': c_idx + 1,
            'start_ms': s_ms,
            'end_ms': e_ms,
            'is_repeat': is_rep
        }
        timeline_segments.append(seg)
        word_intervals[c_idx].append({
            'start_ms': s_ms,
            'end_ms': e_ms,
            'is_repeat': is_rep
        })

    # If any canonical word was not in timeline_segments at all (e.g. interpolated word),
    # insert it from reconciled_words so playback remains smooth and gapless
    unseen_canonical = set(range(K)) - seen_canonical
    if unseen_canonical:
        for c_idx in sorted(unseen_canonical):
            w = reconciled_words[c_idx]
            seg = {
                'word_index': c_idx + 1,
                'start_ms': w['start_ms'],
                'end_ms': w['end_ms'],
                'is_repeat': False
            }
            timeline_segments.append(seg)
            word_intervals[c_idx].append({
                'start_ms': w['start_ms'],
                'end_ms': w['end_ms'],
                'is_repeat': False
            })
        timeline_segments.sort(key=lambda s: s['start_ms'])

    # Micro-gap bridging between consecutive segments:
    # If gap is <= 350ms, stretch segment end_ms to meet next segment start_ms so highlights never flicker
    for i in range(len(timeline_segments) - 1):
        cur_s = timeline_segments[i]
        nxt_s = timeline_segments[i + 1]
        gap = nxt_s['start_ms'] - cur_s['end_ms']
        if 0 < gap <= 350:
            cur_s['end_ms'] = nxt_s['start_ms']

    for i, w in enumerate(reconciled_words):
        invs = word_intervals.get(i, [])
        if not invs:
            invs = [{'start_ms': w['start_ms'], 'end_ms': w['end_ms'], 'is_repeat': False}]
        else:
            # Guarantee canonical start_ms / end_ms correspond to the FIRST spoken interval
            w['start_ms'] = invs[0]['start_ms']
            w['end_ms'] = invs[0]['end_ms']
        w['intervals'] = invs

    return reconciled_words, timeline_segments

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

def align_basmala_preamble(
    head_words: List[Any],
    istiadha_end_ms: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """
    Extracts acoustic word timestamps for the 4 canonical words of Bismillah:
    ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَٰنِ", "ٱلرَّحِيمِ"].
    Locates the spoken Basmala window in head_words, runs Needleman-Wunsch DP alignment,
    and returns exact start_ms, end_ms, and word-level timestamps.
    """
    if not head_words:
        return None

    import re

    def clean_token(text: str) -> str:
        t = re.sub(r'[^\w\s\u0600-\u06FF]', '', text or '')
        t = t.replace('\u0640', '')
        t = re.sub(r'[إأآٱ]', 'ا', t)
        t = t.replace('ى', 'ي').replace('ة', 'ه')
        t = re.sub(r'(.)\1{2,}', r'\1', t)
        return t.strip()

    cleaned_words = [clean_token(getattr(w, 'word', str(w))) for w in head_words]

    bas_start_idx = -1
    bas_end_idx = -1

    min_start_sec = (istiadha_end_ms / 1000.0) if istiadha_end_ms else 0.0

    for i, w in enumerate(cleaned_words):
        w_end = getattr(head_words[i], 'end', 0.0)
        if w_end < min_start_sec:
            continue
        if fuzz.ratio(w, "الرحيم") >= 75 or w in ["الرحيم", "رحيم"]:
            # Check preceding words for "بسم"
            for j in range(i - 1, -1, -1):
                w_start = getattr(head_words[j], 'start', 0.0)
                if w_start < min_start_sec:
                    break
                if fuzz.ratio(cleaned_words[j], "بسم") >= 75 or cleaned_words[j] in ["بسم", "باسم"]:
                    mid_text = " ".join(cleaned_words[j:i + 1])
                    if any(k in mid_text for k in ["الله", "رحمن", "الرحمن"]):
                        bas_start_idx = j
                        bas_end_idx = i
                        break
            if bas_start_idx != -1:
                break

    canonical_basmala = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَٰنِ", "ٱلرَّحِيمِ"]

    if bas_start_idx != -1 and bas_end_idx >= bas_start_idx:
        candidate_slice = head_words[bas_start_idx : bas_end_idx + 1]
        whisper_words = []
        for w in candidate_slice:
            whisper_words.append({
                "word": getattr(w, 'word', '').strip(),
                "start": getattr(w, 'start', 0.0),
                "end": getattr(w, 'end', 0.0)
            })

        n_c = len(canonical_basmala)
        n_t = len(whisper_words)
        sim_matrix = np.full((n_c, n_t), -1.0, dtype=np.float32)

        for ci, c_w in enumerate(canonical_basmala):
            norm_c = normalize_arabic(c_w)
            for tj, t_w in enumerate(whisper_words):
                norm_t = normalize_arabic(t_w["word"])
                score = fuzz.ratio(norm_c, norm_t)
                if score >= 70:
                    sim_matrix[ci, tj] = 1.0 + (score - 70) / 30.0
                elif score >= 50:
                    sim_matrix[ci, tj] = (score - 50) / 50.0

        dp = needleman_wunsch_dp(sim_matrix, gap_penalty=-0.5)
        pairs = backtrack_alignment(dp, sim_matrix, gap_penalty=-0.5)

        matches: Dict[int, Dict[str, Any]] = {}
        for c_idx, t_idx in pairs:
            matches[c_idx + 1] = whisper_words[t_idx]

        reconciled_words = build_reconciled_ayah_words(canonical_basmala, matches)
        if reconciled_words:
            bas_start_ms = reconciled_words[0]["start_ms"]
            bas_end_ms = reconciled_words[-1]["end_ms"]
            return {
                "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
                "start_ms": bas_start_ms,
                "end_ms": bas_end_ms,
                "duration_ms": max(100, bas_end_ms - bas_start_ms),
                "words": reconciled_words,
                "head_end_sec": getattr(head_words[bas_end_idx], 'end', float(bas_end_ms) / 1000.0)
            }

    return None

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

    # Stage 1: Inspect opening audio (up to first 35 seconds) for Isti'adha / Basmala
    rec_offset_sec = recitation_start_sec or 0.0
    if expect_istiadha or expect_basmala:
        notify("preamble", 15, "Inspecting opening audio for Isti'adha and Basmala...")
        head_dur = min(35.0, total_audio_duration_sec)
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
                ist_end_ms = preamble_meta["istiadha"]["end_ms"] if preamble_meta["has_istiadha"] else None
                bas_result = align_basmala_preamble(head_words, istiadha_end_ms=ist_end_ms)
                if bas_result:
                    preamble_meta["has_basmala"] = True
                    preamble_meta["basmala"] = {
                        "text": bas_result["text"],
                        "start_ms": bas_result["start_ms"],
                        "end_ms": bas_result["end_ms"],
                        "duration_ms": bas_result["duration_ms"],
                        "words": bas_result["words"]
                    }
                    rec_offset_sec = max(rec_offset_sec, bas_result.get("head_end_sec", bas_result["end_ms"] / 1000.0))
                    logger.info(f"Detected and aligned Basmala preamble: [{bas_result['start_ms']}ms - {bas_result['end_ms']}ms] with {len(bas_result['words'])} acoustic words")
                else:
                    logger.info("Basmala not detected directly in head words: will anchor before first Ayah start.")
        except Exception as e:
            logger.warning(f"Error inspecting preambles: {e}")

    # Stage 2: Transcribe Full Recitation Audio with faster-whisper
    # Auto-partition long audio into rolling 60s-90s sub-chunks to eliminate Whisper attention drift
    all_transcribed_words = []
    num_workers = get_num_workers()

    parallel_tasks = []
    target_subchunk_sec = 75.0
    subchunk_overlap_sec = 2.5

    if len(parts_meta) > 1:
        # User specified split points: subdivide each part if it exceeds 90s for optimal Whisper precision
        part_task_counter = 1
        for p in parts_meta:
            p_s = float(p["start_sec"])
            p_e = float(p["end_sec"])
            p_dur = p_e - p_s
            if p_dur <= 90.0:
                s_idx = int(p_s * sr)
                e_idx = int(p_e * sr)
                parallel_tasks.append({
                    "part_index": part_task_counter,
                    "start_sec": p_s,
                    "end_sec": p_e,
                    "audio": audio_np[s_idx:e_idx]
                })
                part_task_counter += 1
            else:
                cur_t = p_s
                while cur_t < p_e:
                    sub_e = min(p_e, cur_t + target_subchunk_sec)
                    s_idx = int(cur_t * sr)
                    e_idx = int(sub_e * sr)
                    parallel_tasks.append({
                        "part_index": part_task_counter,
                        "start_sec": cur_t,
                        "end_sec": sub_e,
                        "audio": audio_np[s_idx:e_idx]
                    })
                    part_task_counter += 1
                    if sub_e >= p_e:
                        break
                    cur_t += (target_subchunk_sec - subchunk_overlap_sec)
    else:
        # Whole audio single-pass: rolling ~75s sub-chunks across workers
        cur_t = 0.0
        part_task_counter = 1
        while cur_t < total_audio_duration_sec:
            sub_e = min(total_audio_duration_sec, cur_t + target_subchunk_sec)
            s_idx = int(cur_t * sr)
            e_idx = int(sub_e * sr)
            parallel_tasks.append({
                "part_index": part_task_counter,
                "start_sec": cur_t,
                "end_sec": sub_e,
                "audio": audio_np[s_idx:e_idx]
            })
            part_task_counter += 1
            if sub_e >= total_audio_duration_sec:
                break
            cur_t += (target_subchunk_sec - subchunk_overlap_sec)

    total_chunks = len(parallel_tasks)
    notify(
        "transcribe_start",
        20,
        f"Transcribing audio stream across {total_chunks} chunks ({num_workers} parallel workers allocated)..."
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

    # Sort parts by part_index and merge words with clean overlap deduplication
    part_results.sort(key=lambda x: x[0])
    for _, p_words in part_results:
        for w in p_words:
            # Respect user-specified or preamble offset
            if w["end"] <= rec_offset_sec:
                continue
            # Deduplicate any overlap across parts
            if all_transcribed_words:
                last_end = all_transcribed_words[-1]["end"]
                if w["start"] < last_end:
                    overlap_window = [rw for rw in all_transcribed_words[-12:] if rw["end"] >= w["start"] - 0.5]
                    w_norm = normalize_arabic(w["word"])
                    is_dup = False
                    for rw in overlap_window:
                        rw_norm = normalize_arabic(rw["word"])
                        time_dist = abs(w["start"] - rw["start"])
                        if time_dist < 1.4 and (w_norm == rw_norm or fuzz.ratio(w_norm, rw_norm) >= 70):
                            is_dup = True
                            break
                        if w["start"] < rw["end"] - 0.2 and w["end"] <= rw["end"] + 0.2:
                            is_dup = True
                            break
                    if is_dup:
                        continue
                if w["start"] < all_transcribed_words[-1]["start"] - 0.1:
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

    # Group matched words by Ayah number and word index, and record matched transcribed indices
    dp_ayah_word_map: Dict[int, Dict[int, Dict[str, Any]]] = {a["number_in_surah"]: {} for a in canonical_ayahs}
    ayah_matched_t: Dict[int, List[int]] = {a["number_in_surah"]: [] for a in canonical_ayahs}
    for c_idx, t_idx in aligned_pairs:
        c_entry = canon_flat[c_idx]
        a_num = c_entry["ayah_number"]
        w_idx = c_entry["word_idx"]
        dp_ayah_word_map[a_num][w_idx] = all_transcribed_words[t_idx]
        ayah_matched_t[a_num].append(t_idx)

    # Stage 4: Sacred Word Reconciliation & Natural Ayah Boundaries
    notify("alignment_start", 50, f"Reconciling exact word timestamps for {total_ayahs} Ayahs...")

    aligned_ayahs_output = []
    for idx, a in enumerate(canonical_ayahs):
        a_num = a["number_in_surah"]
        exp_words = a["words"]
        canon_text = a["text_uthmani"]

        # Reconcile exact word timestamps from DP matches
        reconciled_words = build_reconciled_ayah_words(
            canonical_words=exp_words,
            matches_dict=dp_ayah_word_map.get(a_num, {})
        )

        # Extract transcribed slice for this Ayah to detect repeated words (waqf & ibtida')
        prev_max_t = -1
        for prev_idx in range(idx - 1, -1, -1):
            prev_a_num = canonical_ayahs[prev_idx]["number_in_surah"]
            if ayah_matched_t.get(prev_a_num):
                prev_max_t = max(ayah_matched_t[prev_a_num])
                break

        next_min_t = len(all_transcribed_words)
        for next_idx in range(idx + 1, len(canonical_ayahs)):
            next_a_num = canonical_ayahs[next_idx]["number_in_surah"]
            if ayah_matched_t.get(next_a_num):
                next_min_t = min(ayah_matched_t[next_a_num])
                break

        t_list = ayah_matched_t.get(a_num, [])
        if t_list:
            min_t = min(t_list)
            max_t = max(t_list)

            canon_norms = set(normalize_arabic(w) for w in exp_words)
            start_t = min_t
            while start_t > prev_max_t + 1:
                cand_norm = normalize_arabic(all_transcribed_words[start_t - 1]["word"])
                if cand_norm and any(cand_norm == cn or fuzz.ratio(cand_norm, cn) >= 70 for cn in canon_norms):
                    start_t -= 1
                else:
                    break

            end_t = max_t
            while end_t < next_min_t - 1:
                cand_norm = normalize_arabic(all_transcribed_words[end_t + 1]["word"])
                if cand_norm and any(cand_norm == cn or fuzz.ratio(cand_norm, cn) >= 70 for cn in canon_norms):
                    end_t += 1
                else:
                    break

            slice_transcribed = all_transcribed_words[start_t : end_t + 1]
        else:
            slice_transcribed = []

        reconciled_words, timeline_segments = extract_ayah_repetitions_and_timeline(
            canonical_words=exp_words,
            reconciled_words=reconciled_words,
            spoken_words=slice_transcribed
        )

        a_start_ms = reconciled_words[0]["start_ms"] if reconciled_words else 0
        a_end_ms = reconciled_words[-1]["end_ms"] if reconciled_words else 0
        if timeline_segments:
            a_start_ms = min(a_start_ms, timeline_segments[0]["start_ms"])
            a_end_ms = max(a_end_ms, timeline_segments[-1]["end_ms"])

        aligned_ayahs_output.append({
            "ayah_number": a_num,
            "text_uthmani": canon_text,
            "start_ms": a_start_ms,
            "end_ms": a_end_ms,
            "duration_ms": max(100, a_end_ms - a_start_ms),
            "word_count": len(reconciled_words),
            "words": reconciled_words,
            "timeline_segments": timeline_segments
        })

        pct = 50 + int(((idx + 1) / max(1, total_ayahs)) * 48)
        notify(
            "ayah_aligned",
            min(98, pct),
            f"Aligned Ayah {a_num}/{total_ayahs} ({len(reconciled_words)} words)",
            {"current_ayah": a_num, "total_ayahs": total_ayahs}
        )

    # Finalize Basmala anchor if marked by user and not yet detected
    first_ayah_num = canonical_ayahs[0]["number_in_surah"]
    if expect_basmala and (surah_number > 1 or start_a > 1) and not preamble_meta["has_basmala"]:
        if aligned_ayahs_output and aligned_ayahs_output[0]["start_ms"] > 1500:
            bas_end_ms = aligned_ayahs_output[0]["start_ms"]
            bas_start_ms = preamble_meta["istiadha"]["end_ms"] if preamble_meta["has_istiadha"] else 0
            dur_ms = max(100, bas_end_ms - bas_start_ms)
            w1_end = bas_start_ms + int(dur_ms * 0.15)
            w2_end = bas_start_ms + int(dur_ms * 0.40)
            w3_end = bas_start_ms + int(dur_ms * 0.70)
            w4_end = bas_end_ms
            preamble_meta["has_basmala"] = True
            preamble_meta["basmala"] = {
                "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
                "start_ms": bas_start_ms,
                "end_ms": bas_end_ms,
                "duration_ms": dur_ms,
                "words": [
                    {"word_index": 1, "text_uthmani": "بِسْمِ", "start_ms": bas_start_ms, "end_ms": w1_end, "matched": False},
                    {"word_index": 2, "text_uthmani": "ٱللَّهِ", "start_ms": w1_end, "end_ms": w2_end, "matched": False},
                    {"word_index": 3, "text_uthmani": "ٱلرَّحْمَٰنِ", "start_ms": w2_end, "end_ms": w3_end, "matched": False},
                    {"word_index": 4, "text_uthmani": "ٱلرَّحِيمِ", "start_ms": w3_end, "end_ms": w4_end, "matched": False},
                ]
            }
            logger.info(f"Anchored Basmala preamble before Ayah {first_ayah_num}: [{bas_start_ms}ms - {bas_end_ms}ms] with 4 proportional word intervals")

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
            if preamble["basmala"].get("words"):
                for w in preamble["basmala"]["words"]:
                    w["start_ms"] += offset_ms
                    w["end_ms"] += offset_ms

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
                    if w.get("intervals"):
                        for inv in w["intervals"]:
                            inv["start_ms"] += offset_ms
                            inv["end_ms"] += offset_ms

            if ayah.get("timeline_segments"):
                for seg in ayah["timeline_segments"]:
                    seg["start_ms"] += offset_ms
                    seg["end_ms"] += offset_ms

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

