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
    get_default_model_choice, CPU_CONFIG,
    ensure_vulkan_icd_env, get_cohere_gguf_path,
    get_cohere_runtime_info,
)
from backend.quran_data import normalize_arabic, get_surah_data
from backend.audio_utils import get_audio_duration_sec

logger = logging.getLogger(__name__)

# Phonetic spellings emitted by general Arabic ASR (e.g. Cohere Transcribe 2.0)
# mapped onto canonical normalized Uthmani forms for similarity matching only.
_MUQATTAAT_NORM_ALIASES: Dict[str, str] = {
    "ياسين": "يس",
    "طاها": "طه",
    "حاميم": "حم",
    "طاسين": "طس",
    "طاسينميم": "طسم",
}


def _match_norm(word: str) -> str:
    n = normalize_arabic(word)
    return _MUQATTAAT_NORM_ALIASES.get(n, n)


AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "cohere-2b": {
        "id": "cohere-2b",
        "name": "Cohere Transcribe 2.0 (2B • Best Accuracy)",
        "hf_repo": "CohereLabs/cohere-transcribe-2.0",
        "gguf_repo": "cstr/cohere-transcribe-2.0-GGUF",
        "gguf_file": "cohere-transcribe-2-q4_k.gguf",
        "params": "2.15B",
        "ram_estimate_gb": 1.35,
        "vram_gtt_gb": 1.7,
        "badge": "Recommended • Highest Accuracy",
        "description": "2.15B GGUF Q4_K • CrispASR Vulkan GPU • 99.5% Surah 93 / 96.3% Surah 36 exact key • Catches Waqf repetitions verbatim",
        "recommended": True,
        "speed_estimate": "11×–12× RT (Radeon Vega Vulkan) • ~10.5m / 2h"
    },
    "cohere-nano": {
        "id": "cohere-nano",
        "name": "Cohere Transcribe 2.0 Nano (450M • Fastest)",
        "hf_repo": "CohereLabs/cohere-transcribe-2.0-nano",
        "gguf_repo": "cstr/cohere-transcribe-2.0-nano-GGUF",
        "gguf_file": "cohere-transcribe-2-nano-q8_0.gguf",
        "params": "450M",
        "ram_estimate_gb": 0.63,
        "vram_gtt_gb": 1.0,
        "badge": "Fastest • 3× Speed",
        "description": "450M GGUF Q8_0 • CrispASR Vulkan GPU • ~630 MB RAM + ~1 GB GTT • 97.1% Surah 93 / 95.6% Surah 36 exact key",
        "recommended": False,
        "speed_estimate": "30×–32× RT (Radeon Vega Vulkan) • ~3.7m / 2h"
    },
    "tarteel-base": {
        "id": "tarteel-base",
        "name": "Tarteel Base (Quran Whisper • Fallback)",
        "hf_repo": "tarteel-ai/whisper-base-ar-quran",
        "params": "74M",
        "ram_estimate_gb": 0.15,
        "badge": "Fallback • Always Available",
        "description": "74M params • Official Tarteel Production Model • ~150 MB RAM • Automatic fallback if CrispASR/GGUF unavailable",
        "recommended": False,
        "speed_estimate": "10×–11× RT (CPU 12t) • 30×–50× RT (Apple M4)"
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


def resolve_model_choice(model_choice: Optional[str]) -> str:
    """Normalizes any incoming model choice string to a canonical AVAILABLE_MODELS key."""
    mc = (model_choice or "").strip().lower()
    if not mc:
        return get_default_model_choice()
    if mc == "cohere-nano" or "nano" in mc:
        return "cohere-nano"
    if mc == "cohere-2b" or "cohere" in mc:
        return "cohere-2b"
    if "large" in mc:
        return "tarteel-large-v3"
    return "tarteel-base"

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

class _SimpleWord:
    __slots__ = ("word", "start", "end", "probability")

    def __init__(self, word: str, start: float, end: float, probability: float = 1.0):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _SimpleSegment:
    __slots__ = ("text", "start", "end", "words")

    def __init__(self, text: str, start: float, end: float, words: List[_SimpleWord]):
        self.text = text
        self.start = start
        self.end = end
        self.words = words


class _SimpleAlignResult:
    __slots__ = ("segments",)

    def __init__(self, segments: List[_SimpleSegment]):
        self.segments = segments


_COHERE_PUNCT_STRIP = " \t\r\n.,،؛:?؟!\"'()[]{}«»…—–-"


class CrispASRCohereWrapper:
    """
    Wraps a CrispASR Cohere Transcribe 2.0 GGUF Session (Vulkan GPU or CPU fallback)
    behind the same .transcribe_original() / .align() interface as UnifiedWhisperWrapper.
    Always runs in transcript_mode='verbatim' with native 10 ms word timestamps enabled
    so Waqf & Ibtida' repetitions are preserved for downstream RMS Madd/pause refinement.
    """
    def __init__(self, session: Any, model_name: str, backend_device: str, compute_type: str):
        import threading
        self._session = session
        self.model_type = "crispasr"
        self.model_name = model_name
        self.device_label = backend_device
        self.compute_type = compute_type
        self.is_fallback = False
        self._lock = threading.Lock()

    def transcribe_original(self, audio, **kwargs):
        if isinstance(audio, np.ndarray):
            pcm = np.ascontiguousarray(audio, dtype=np.float32)
        else:
            pcm = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        if len(pcm) == 0:
            return [], None

        lang = kwargs.get("language", "ar") or "ar"
        with self._lock:
            raw_segs = self._session.transcribe(pcm, sample_rate=16000, language=lang)

        out_segs: List[_SimpleSegment] = []
        for seg in raw_segs:
            words_out: List[_SimpleWord] = []
            for w in getattr(seg, "words", []) or []:
                w_txt = str(getattr(w, "text", "") or "").strip(_COHERE_PUNCT_STRIP)
                if not w_txt:
                    continue
                ws = getattr(w, "start", None)
                we = getattr(w, "end", None)
                if ws is None or we is None:
                    continue
                ws_f = float(ws)
                we_f = max(ws_f, float(we))
                conf = float(getattr(w, "confidence", 1.0))
                words_out.append(_SimpleWord(w_txt, ws_f, we_f, conf))
            seg_txt = str(getattr(seg, "text", "") or "").strip()
            s_start = float(getattr(seg, "start", 0.0))
            s_end = float(getattr(seg, "end", s_start))
            out_segs.append(_SimpleSegment(seg_txt, s_start, s_end, words_out))
        return out_segs, None

    def align(self, audio, text, language="ar", **kwargs):
        """
        Aligns a short audio slice (e.g. preamble window) using Cohere's native
        10 ms word timestamps. Downstream _dp_align_canonical_words reconciles
        canonical Uthmani tokens onto these exact acoustic boundaries.
        """
        segs, _ = self.transcribe_original(audio, language=language)
        return _SimpleAlignResult(segs)

    def close(self):
        sess = self._session
        self._session = None
        if sess is not None:
            try:
                sess.close()
            except Exception as e:
                logger.warning(f"Error closing CrispASR session: {e}")


def _configure_cohere_env(model_id: str) -> None:
    """
    Applies benchmark-proven CrispASR cohere_v2 backend flags.
    Nano Q8_0 benefits slightly from enc_flash/fused_glu/graph_cache/batch=4 (~32x RT),
    while 2B Q4_K is fastest with default flags (~11.5x RT vs ~10.5x RT tuned).
    Explicitly resets flags on every load so switching models never leaks settings.
    """
    if model_id == "cohere-nano":
        os.environ["CRISPASR_COHERE_V2_ENC_FLASH"] = "1"
        os.environ["CRISPASR_COHERE_V2_FUSED_GLU"] = "1"
        os.environ["CRISPASR_COHERE_V2_GRAPH_CACHE"] = "1"
        os.environ["CRISPASR_COHERE_V2_BATCH"] = "4"
    else:
        os.environ["CRISPASR_COHERE_V2_ENC_FLASH"] = "0"
        os.environ["CRISPASR_COHERE_V2_FUSED_GLU"] = "0"
        os.environ["CRISPASR_COHERE_V2_GRAPH_CACHE"] = "0"
        os.environ["CRISPASR_COHERE_V2_BATCH"] = "1"


def _load_cohere_model(model_id: str):
    """
    Loads a Cohere Transcribe 2.0 GGUF model via CrispASR (Vulkan GPU preferred,
    CPU multi-thread fallback, then automatic fallback to tarteel-base if
    crispasr or GGUF weights are unavailable).
    """
    ensure_vulkan_icd_env()
    gguf_path = get_cohere_gguf_path(model_id)
    compute_label = "q8_0" if model_id == "cohere-nano" else "q4_k"

    if not os.path.exists(gguf_path):
        logger.warning(
            f"Cohere GGUF model not found at '{gguf_path}'. "
            f"Falling back to tarteel-base."
        )
        fb = _load_tarteel_base()
        fb.is_fallback = True
        return fb

    try:
        import crispasr
    except Exception as e:
        logger.warning(f"CrispASR is not installed/importable ({e}). Falling back to tarteel-base.")
        fb = _load_tarteel_base()
        fb.is_fallback = True
        return fb

    _configure_cohere_env(model_id)
    n_threads = max(1, int(CPU_CONFIG.active_threads))

    import platform
    gpu_candidates = (("metal", True), ("cpu", False)) if platform.system() == "Darwin" else (("vulkan", True), ("cpu", False))
    for gpu_backend, use_gpu in gpu_candidates:
        try:
            crispasr.set_gpu_backend(gpu_backend)
            logger.info(
                f"Loading Cohere Transcribe 2.0 ({model_id}) from '{gguf_path}' "
                f"via CrispASR backend='{gpu_backend}' (threads={n_threads})..."
            )
            sess = crispasr.Session(
                gguf_path,
                n_threads=n_threads,
                backend="cohere_v2",
                use_gpu=use_gpu,
                verbosity=0,
            )
            sess.set_transcript_mode("verbatim")
            sess.set_word_timestamps(True)
            logger.info(
                f"Successfully loaded '{model_id}' via CrispASR ({gpu_backend.upper()}, {compute_label}, verbatim + 10ms word timestamps)."
            )
            return CrispASRCohereWrapper(sess, model_name=model_id, backend_device=gpu_backend, compute_type=compute_label)
        except Exception as e:
            logger.warning(f"CrispASR '{model_id}' failed on backend='{gpu_backend}': {e}")

    logger.error(f"All CrispASR backends failed for '{model_id}'. Falling back to tarteel-base.")
    fb = _load_tarteel_base()
    fb.is_fallback = True
    return fb


class UnifiedWhisperWrapper:
    """
    Standardizes interface across CTranslate2 (faster-whisper) and PyTorch (WhisperHF).
    Ensures .transcribe_original() and .align() work uniformly across all pipeline stages.
    """
    def __init__(self, model, model_type="faster", model_name="tarteel-large-v3"):
        self._model = model
        self.model_type = model_type
        self.model_name = model_name
        self.device_label = "cpu" if (model_type == "faster" and DEVICE in ("mps", "vulkan")) else DEVICE
        self.compute_type = "int8" if self.device_label == "cpu" else COMPUTE_TYPE
        self.is_fallback = False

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
    models_root = os.environ.get("RECITATION_MODELS_DIR") or os.environ.get("RECITATION_DATA_DIR") or project_root
    ct2_large_path = os.path.join(models_root, "models", "tarteel_large_v3_ct2_float16")
    if not os.path.exists(ct2_large_path):
        ct2_large_path = os.path.join(models_root, "models", "tarteel_large_v3_ct2_int8")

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

    local_hf_dir = os.path.join(models_root, "models", "whisper_large_v3_tarteel")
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
    models_root = os.environ.get("RECITATION_MODELS_DIR") or os.environ.get("RECITATION_DATA_DIR") or project_root
    ct2_local_path = os.path.join(models_root, "models", "tarteel_base_ct2_int8")
    if not os.path.exists(ct2_local_path):
        legacy_path = os.path.join(models_root, "models", "tarteel_whisper_ct2_int8")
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
    ct2_device = "cpu" if DEVICE in ("mps", "vulkan") else DEVICE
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

def _release_cached_model():
    global _CURRENT_MODEL_NAME, _WHISPER_STABLE_MODEL, _CURRENT_WORKERS
    if _WHISPER_STABLE_MODEL is not None and hasattr(_WHISPER_STABLE_MODEL, "close"):
        try:
            _WHISPER_STABLE_MODEL.close()
        except Exception as e:
            logger.warning(f"Error closing cached model: {e}")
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


def invalidate_model_cache():
    """Frees cached model so changes in worker/thread allocation take effect immediately."""
    _release_cached_model()


def get_alignment_model(model_name: str = "cohere-2b"):
    """
    Lazy-loads and caches the requested model:
      - 'cohere-2b' (primary, CrispASR Vulkan Q4_K -> CPU -> tarteel-base fallback)
      - 'cohere-nano' (fast alternative, CrispASR Vulkan Q8_0 -> CPU -> tarteel-base fallback)
      - 'tarteel-base' (CTranslate2 INT8 fallback)
      - 'tarteel-large-v3' (experimental)
    """
    global _CURRENT_MODEL_NAME, _WHISPER_STABLE_MODEL, _CURRENT_WORKERS

    req_name = resolve_model_choice(model_name)
    active_workers = get_num_workers()

    if _WHISPER_STABLE_MODEL is not None and _CURRENT_MODEL_NAME == req_name and _CURRENT_WORKERS == active_workers:
        return _WHISPER_STABLE_MODEL

    if _WHISPER_STABLE_MODEL is not None:
        logger.info(f"Reloading model: releasing '{_CURRENT_MODEL_NAME}' to initialize '{req_name}' with {active_workers} workers...")
        _release_cached_model()

    logger.info(f"Initializing alignment model: '{req_name}' with {active_workers} parallel workers...")
    if req_name in ("cohere-2b", "cohere-nano"):
        _WHISPER_STABLE_MODEL = _load_cohere_model(req_name)
    elif req_name == "tarteel-large-v3":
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
    rt = get_cohere_runtime_info()
    models_list = []
    for m_id, m_meta in AVAILABLE_MODELS.items():
        m_copy = m_meta.copy()
        m_copy["recommended"] = (m_id == rec)
        if m_id == "cohere-2b":
            m_copy["available"] = rt["cohere_2b_available"]
        elif m_id == "cohere-nano":
            m_copy["available"] = rt["cohere_nano_available"]
        else:
            m_copy["available"] = True
        models_list.append(m_copy)

    active_id = getattr(_WHISPER_STABLE_MODEL, "model_name", None) or _CURRENT_MODEL_NAME or rec
    fallback_active = bool(getattr(_WHISPER_STABLE_MODEL, "is_fallback", False))

    return {
        "models": models_list,
        "active_model": active_id,
        "recommended_model": rec,
        "hardware_recommendation": rec,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "device_name": rt.get("vulkan_device") or info.get("cpu_model", "CPU"),
        "vulkan_available": rt["vulkan_available"],
        "vulkan_device": rt["vulkan_device"],
        "crispasr_installed": rt["crispasr_installed"],
        "fallback_active": fallback_active,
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


def _compute_rms_db_25ms(audio_np: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Computes a vectorized 25ms frame-level RMS dB envelope for audio_np."""
    if audio_np is None or len(audio_np) == 0 or sr <= 0:
        return np.array([], dtype=np.float32)
    frame_len = max(1, int(round(sr * 0.025)))
    usable = (len(audio_np) // frame_len) * frame_len
    if usable == 0:
        rms = float(np.sqrt(np.mean(audio_np * audio_np) + 1e-12))
        return np.array([20.0 * np.log10(rms + 1e-9)], dtype=np.float32)
    frames = audio_np[:usable].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)


def _local_pause_thresh_db(
    rms_db: np.ndarray,
    start_ms: int,
    end_ms: int,
    frame_ms: int = 25,
    window_pad_ms: int = 8000,
) -> float:
    """Computes an adaptive local dB pause threshold around [start_ms, end_ms]."""
    if len(rms_db) == 0:
        return -32.0
    i_s = max(0, (start_ms - window_pad_ms) // frame_ms)
    i_e = min(len(rms_db), max(i_s + 1, (end_ms + window_pad_ms) // frame_ms))
    win = rms_db[i_s:i_e]
    p50 = float(np.percentile(win, 50))
    p75 = float(np.percentile(win, 75))
    return max(-50.0, min(p75 - 6.5, p50 - 5.0))


def _interval_has_pause(
    rms_db: np.ndarray,
    gap_start_ms: int,
    gap_end_ms: int,
    pause_thresh_db: float,
    min_pause_ms: int = 250,
    frame_ms: int = 25,
) -> bool:
    """Returns True if [gap_start_ms, gap_end_ms] contains >= min_pause_ms below threshold."""
    if len(rms_db) == 0 or gap_end_ms - gap_start_ms < min_pause_ms:
        return False
    i_s = max(0, gap_start_ms // frame_ms)
    i_e = min(len(rms_db), gap_end_ms // frame_ms)
    need_frames = max(2, min_pause_ms // frame_ms)
    run = 0
    for val in rms_db[i_s:i_e]:
        if val <= pause_thresh_db:
            run += 1
            if run >= need_frames:
                return True
        else:
            run = 0
    return False


def _find_quiet_cut_sec(
    audio_np: np.ndarray,
    sr: int,
    win_start_sec: float,
    win_end_sec: float,
    fallback_sec: float,
) -> float:
    """Finds the quietest 100ms midpoint inside [win_start_sec, win_end_sec] for clean chunking."""
    s_idx = max(0, int(round(win_start_sec * sr)))
    e_idx = min(len(audio_np), int(round(win_end_sec * sr)))
    step = max(1, int(round(0.1 * sr)))
    if e_idx - s_idx < step * 4:
        return fallback_sec
    seg = audio_np[s_idx:e_idx]
    usable = (len(seg) // step) * step
    if usable < step:
        return fallback_sec
    frames = seg[:usable].reshape(-1, step)
    energies = np.mean(frames * frames, axis=1)
    # 3-frame smoothing so we land in real inter-word/inter-ayah pauses
    if len(energies) >= 3:
        smoothed = np.convolve(energies, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    else:
        smoothed = energies
    best_idx = int(np.argmin(smoothed))
    cut_sec = win_start_sec + (best_idx + 0.5) * 0.1
    return float(max(win_start_sec, min(win_end_sec, cut_sec)))


def _sync_ayah_words_from_segments(ayah: Dict[str, Any]) -> None:
    """Synchronizes word start/end/intervals and Ayah bounds from timeline_segments."""
    segs = ayah.get("timeline_segments") or []
    words = ayah.get("words") or []
    if not segs or not words:
        return
    by_word_idx: Dict[int, List[Dict[str, Any]]] = {i + 1: [] for i in range(len(words))}
    for seg in segs:
        wi = seg["word_index"]
        if wi in by_word_idx:
            by_word_idx[wi].append({
                "start_ms": seg["start_ms"],
                "end_ms": seg["end_ms"],
                "is_repeat": bool(seg.get("is_repeat", False)),
            })
    for idx, w in enumerate(words):
        wi = idx + 1
        invs = by_word_idx.get(wi)
        if invs:
            w["intervals"] = invs
            w["start_ms"] = invs[0]["start_ms"]
            w["end_ms"] = invs[0]["end_ms"]
        elif not w.get("intervals"):
            w["intervals"] = [{"start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}]
    ayah["start_ms"] = min(segs[0]["start_ms"], words[0]["start_ms"])
    ayah["end_ms"] = max(segs[-1]["end_ms"], words[-1]["end_ms"])
    ayah["duration_ms"] = max(100, ayah["end_ms"] - ayah["start_ms"])


def _find_rms_pause_runs(
    rms_db_25ms: np.ndarray,
    start_ms: int,
    end_ms: int,
    thresh: float,
    min_frames: int = 9,
    frame_ms: int = 25,
) -> List[Tuple[int, int]]:
    """Returns contiguous (pause_start_ms, pause_end_ms) runs below thresh inside [start_ms, end_ms]."""
    n_frames = len(rms_db_25ms)
    si_s = max(0, start_ms // frame_ms)
    si_e = min(n_frames, end_ms // frame_ms)
    if si_e - si_s < min_frames:
        return []
    runs: List[Tuple[int, int]] = []
    run_s: Optional[int] = None
    for k in range(si_s, si_e):
        if rms_db_25ms[k] <= thresh:
            if run_s is None:
                run_s = k
        else:
            if run_s is not None and (k - run_s) >= min_frames:
                runs.append((run_s * frame_ms, k * frame_ms))
            run_s = None
    if run_s is not None and (si_e - run_s) >= min_frames:
        runs.append((run_s * frame_ms, si_e * frame_ms))
    return runs


def _extend_preamble_madd_tail(
    preamble_seg: Dict[str, Any],
    rms_db_25ms: np.ndarray,
    limit_ms: int,
    frame_ms: int = 25,
) -> None:
    """
    Extends a preamble's final word when sustained melodic Madd continues loudly
    past Silero VAD's voice-end estimate until the genuine pre-Ayah pause.
    """
    if not preamble_seg or len(rms_db_25ms) < 8:
        return
    seg_end = int(preamble_seg["end_ms"])
    if limit_ms - seg_end <= 350:
        return
    thresh = _local_pause_thresh_db(rms_db_25ms, int(preamble_seg["start_ms"]), limit_ms, frame_ms=frame_ms)
    # Check if active speech continues immediately past seg_end (>= 2 of next 6 frames above threshold)
    k0 = max(0, seg_end // frame_ms)
    k1 = min(len(rms_db_25ms), k0 + 6)
    if k1 - k0 < 3 or int(np.sum(rms_db_25ms[k0:k1] > thresh)) < 3:
        return
    runs = _find_rms_pause_runs(rms_db_25ms, seg_end, limit_ms, thresh, min_frames=9, frame_ms=frame_ms)
    if not runs:
        return
    p_start_ms, p_end_ms = runs[0]
    cushion = min(130, max(60, (p_end_ms - p_start_ms) // 3))
    new_end = min(limit_ms, p_start_ms + cushion)
    if new_end <= seg_end + 120:
        return
    words = preamble_seg.get("words") or []
    t_segs = preamble_seg.get("timeline_segments") or []
    if words:
        words[-1]["end_ms"] = new_end
        if words[-1].get("intervals"):
            words[-1]["intervals"][-1]["end_ms"] = new_end
    if t_segs:
        t_segs[-1]["end_ms"] = max(t_segs[-1]["start_ms"] + 80, new_end)
    preamble_seg["end_ms"] = new_end
    preamble_seg["duration_ms"] = max(100, new_end - int(preamble_seg["start_ms"]))


def _refine_isolated_speech_bounds_rms(
    rms_db_25ms: np.ndarray,
    cand_start_ms: int,
    cand_end_ms: int,
    floor_ms: int,
    ceil_ms: int,
    frame_ms: int = 25,
) -> Tuple[int, int]:
    """
    Refines an isolated phrase's [start_ms, end_ms] using local RMS energy so soft
    opening consonants and sustained melodic Madd tails are preserved accurately.
    """
    safe_floor = max(0, int(floor_ms))
    safe_ceil = max(safe_floor + 100, int(ceil_ms))
    s_ms = max(safe_floor, min(safe_ceil - 40, int(cand_start_ms)))
    e_ms = max(s_ms + 40, min(safe_ceil, int(cand_end_ms)))
    if len(rms_db_25ms) < 8:
        return s_ms, e_ms

    n_frames = len(rms_db_25ms)
    thresh = _local_pause_thresh_db(rms_db_25ms, safe_floor, safe_ceil, frame_ms=frame_ms, window_pad_ms=4000)

    lo_idx = max(safe_floor // frame_ms, max(0, (s_ms - 500) // frame_ms))
    hi_idx = min(n_frames, min(safe_ceil // frame_ms, (e_ms + 1200) // frame_ms))
    seed_lo = max(lo_idx, (s_ms - 250) // frame_ms)
    seed_hi = min(hi_idx, max(seed_lo + 1, (e_ms + 250) // frame_ms))

    active_seed = [k for k in range(seed_lo, seed_hi) if rms_db_25ms[k] > thresh]
    if not active_seed:
        return s_ms, e_ms

    # Walk backward from first active seed frame until >= 150ms silence or floor
    first_active = active_seed[0]
    quiet_run = 0
    k = first_active - 1
    while k >= lo_idx:
        if rms_db_25ms[k] > thresh:
            first_active = k
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= 6:  # 150ms
                break
        k -= 1

    # Walk forward from last active seed frame until >= 200ms silence or ceil
    last_active = active_seed[-1]
    quiet_run = 0
    k = last_active + 1
    while k < hi_idx:
        if rms_db_25ms[k] > thresh:
            last_active = k
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= 8:  # 200ms
                break
        k += 1

    ref_start = max(safe_floor, first_active * frame_ms - 60)
    ref_end = min(safe_ceil, (last_active + 1) * frame_ms + 100)
    if ref_end < ref_start + 80:
        return s_ms, e_ms
    return int(ref_start), int(ref_end)


def _extend_leading_speech_onset(
    ayah: Dict[str, Any],
    rms_db_25ms: np.ndarray,
    prev_end_ms: int,
    frame_ms: int = 25,
    max_back_ms: int = 2500,
) -> bool:
    """
    Extends an Ayah's start_ms backward when Whisper begins mid-word on a sustained
    opening Madd/Ghunnah after a clear breath pause (e.g. 'مَآ' or 'تَنزِيلًۭا').
    Only fires when audio immediately before start_ms is continuously voiced AND a
    clear silence run separates the onset from prev_end_ms.
    """
    segs = ayah.get("timeline_segments") or []
    words = ayah.get("words") or []
    if not segs or not words or len(rms_db_25ms) < 8:
        return False

    a_start = int(ayah["start_ms"])
    a_end = int(ayah["end_ms"])
    safe_prev = max(0, int(prev_end_ms))
    if a_start - safe_prev < 300:
        return False

    thresh = _local_pause_thresh_db(rms_db_25ms, max(safe_prev, a_start - 3000), a_end, frame_ms=frame_ms)
    start_idx = min(len(rms_db_25ms), max(0, a_start // frame_ms))
    probe_lo = max(0, start_idx - 6)
    if start_idx - probe_lo < 4:
        return False
    # Require continuous voicing immediately before start_ms (>= 4 of prior 6 frames = 100/150ms)
    if int(np.sum(rms_db_25ms[probe_lo:start_idx] > thresh)) < 4:
        return False

    limit_idx = max(safe_prev // frame_ms, max(0, (a_start - max_back_ms) // frame_ms))
    onset_idx = start_idx - 1
    quiet_run = 0
    found_pause = False
    k = start_idx - 1
    while k >= limit_idx:
        if rms_db_25ms[k] > thresh:
            onset_idx = k
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= 8:  # >= 200ms clear separating silence
                found_pause = True
                break
        k -= 1

    # Also treat hitting start-of-file silence at index 0 as a valid boundary
    if not found_pause and limit_idx == 0 and onset_idx > 0:
        found_pause = True

    if not found_pause:
        return False

    new_start_ms = max(safe_prev, onset_idx * frame_ms - 60)
    if new_start_ms >= a_start - 150:
        return False

    segs[0]["start_ms"] = int(new_start_ms)
    _sync_ayah_words_from_segments(ayah)
    return True


def _apply_recovered_ayah_span(
    ayah: Dict[str, Any],
    exp_words: List[str],
    start_ms: int,
    end_ms: int,
    matched: bool,
) -> None:
    """Rebuilds an unmatched Ayah's words/segments proportionally inside [start_ms, end_ms]."""
    num_words = len(exp_words)
    if num_words == 0:
        return
    s_ms = max(0, int(start_ms))
    e_ms = max(s_ms + 80 * num_words, int(end_ms))
    span = float(e_ms - s_ms)
    weights = [max(1, len(normalize_arabic(w))) for w in exp_words]
    total_w = float(sum(weights))

    cur_t = float(s_ms)
    words_out: List[Dict[str, Any]] = []
    segs_out: List[Dict[str, Any]] = []
    for idx, w in enumerate(exp_words):
        w_start = int(round(cur_t))
        if idx == num_words - 1:
            w_end = e_ms
        else:
            w_end = min(e_ms - 40 * (num_words - 1 - idx), max(w_start + 40, int(round(cur_t + span * (weights[idx] / total_w)))))
        inv = {"start_ms": w_start, "end_ms": w_end, "is_repeat": False}
        words_out.append({
            "word_index": idx + 1,
            "text_uthmani": w,
            "start_ms": w_start,
            "end_ms": w_end,
            "matched": bool(matched),
            "intervals": [inv],
        })
        segs_out.append({
            "word_index": idx + 1,
            "start_ms": w_start,
            "end_ms": w_end,
            "is_repeat": False,
        })
        cur_t = float(w_end)

    ayah["words"] = words_out
    ayah["timeline_segments"] = segs_out
    ayah["start_ms"] = s_ms
    ayah["end_ms"] = e_ms
    ayah["duration_ms"] = max(100, e_ms - s_ms)


def _match_tokens_in_window(
    canonical_words: List[str],
    candidate_words: List[Dict[str, Any]],
    floor_sec: float,
    ceil_sec: float,
) -> Optional[Tuple[int, int, Dict[int, Dict[str, Any]]]]:
    """
    Matches canonical words of a missing Ayah against candidate ASR tokens inside
    [floor_sec, ceil_sec]. Returns (start_ms, end_ms, matches_dict) if matched.
    """
    canon_entries = [
        (idx + 1, _match_norm(w))
        for idx, w in enumerate(canonical_words)
        if _match_norm(w)
    ]
    if not canon_entries:
        return None

    win_tokens = [
        w for w in candidate_words
        if w["end"] > floor_sec - 0.15 and w["start"] < ceil_sec + 0.15
    ]
    if not win_tokens:
        return None

    N = len(canon_entries)
    M = len(win_tokens)
    sim = np.full((N, M), -1.0, dtype=np.float32)
    for i, (_, c_norm) in enumerate(canon_entries):
        for j, tw in enumerate(win_tokens):
            t_norm = _match_norm(tw["word"])
            if not t_norm:
                continue
            if c_norm == t_norm:
                sim[i, j] = 2.0
            elif len(c_norm) <= 2 or len(t_norm) <= 2:
                # Short Muqatta'at / particles require exact match to avoid false positives
                sim[i, j] = -1.0
            else:
                r = fuzz.ratio(c_norm, t_norm)
                if r >= 72:
                    sim[i, j] = 1.0 + (r - 72.0) / 28.0

    dp = needleman_wunsch_dp(sim, gap_penalty=-0.5)
    pairs = backtrack_alignment(dp, sim, gap_penalty=-0.5)
    good_matches: Dict[int, Dict[str, Any]] = {}
    for c_i, t_j in pairs:
        if sim[c_i, t_j] >= 1.0:
            w_idx = canon_entries[c_i][0]
            good_matches[w_idx] = win_tokens[t_j]

    if not good_matches:
        return None

    matched_list = list(good_matches.values())
    m_start = max(int(round(floor_sec * 1000)), int(round(min(m["start"] for m in matched_list) * 1000)))
    m_end = min(int(round(ceil_sec * 1000)), int(round(max(m["end"] for m in matched_list) * 1000)))
    if m_end <= m_start:
        return None
    return m_start, m_end, good_matches


def _recover_unmatched_ayahs(
    aligned_ayahs_output: List[Dict[str, Any]],
    ayah_matched_t: Dict[int, List[int]],
    audio_np: np.ndarray,
    sr: int,
    rms_db_25ms: np.ndarray,
    whisper_model: Any,
    head_words: Optional[List[Dict[str, Any]]] = None,
    preamble_end_ms: int = 0,
    total_duration_ms: Optional[int] = None,
) -> None:
    """
    Recovers completely unmatched Ayahs (especially short isolated opening Muqatta'at
    like 'طه', 'يس', 'الم', 'ق', 'ص', 'ن' that Whisper skips on full chunks) by scanning
    the bounded acoustic gap [floor_ms, ceil_ms] with cached Stage 1 VAD words and/or
    fresh Silero VAD + Whisper transcription, then refining onset and Madd tail via RMS.
    """
    n_ayahs = len(aligned_ayahs_output)
    if n_ayahs == 0:
        return
    if total_duration_ms is None:
        total_duration_ms = int(round((len(audio_np) / float(sr)) * 1000)) if sr > 0 else 0

    i = 0
    while i < n_ayahs:
        a_num = aligned_ayahs_output[i]["ayah_number"]
        if ayah_matched_t.get(a_num):
            i += 1
            continue

        run_s = i
        while i < n_ayahs and not ayah_matched_t.get(aligned_ayahs_output[i]["ayah_number"]):
            i += 1
        run_e = i - 1

        floor_ms = aligned_ayahs_output[run_s - 1]["end_ms"] if run_s > 0 else max(0, int(preamble_end_ms))
        ceil_ms = aligned_ayahs_output[run_e + 1]["start_ms"] if run_e + 1 < n_ayahs else int(total_duration_ms)
        if ceil_ms <= floor_ms + 200:
            continue

        floor_sec = float(floor_ms) / 1000.0
        ceil_sec = float(ceil_ms) / 1000.0
        run_len = run_e - run_s + 1

        # Case A: Single unmatched Ayah — fast path using cached Stage 1 opening VAD words
        if run_len == 1:
            ayah = aligned_ayahs_output[run_s]
            exp_words = [w["text_uthmani"] for w in ayah["words"]]
            recovered = False

            if head_words:
                match_res = _match_tokens_in_window(exp_words, head_words, floor_sec, ceil_sec)
                if match_res is not None:
                    m_start, m_end, good_matches = match_res
                    ref_s, ref_e = _refine_isolated_speech_bounds_rms(
                        rms_db_25ms, m_start, m_end, floor_ms, ceil_ms
                    )
                    if len(exp_words) == 1:
                        _apply_recovered_ayah_span(ayah, exp_words, ref_s, ref_e, matched=True)
                    else:
                        rebuilt = build_reconciled_ayah_words(exp_words, good_matches, ref_s, ref_e)
                        for w in rebuilt:
                            w["intervals"] = [{"start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}]
                        ayah["words"] = rebuilt
                        ayah["timeline_segments"] = [
                            {"word_index": w["word_index"], "start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}
                            for w in rebuilt
                        ]
                        ayah["start_ms"] = max(floor_ms, min(ref_s, rebuilt[0]["start_ms"]))
                        ayah["end_ms"] = min(ceil_ms, max(ref_e, rebuilt[-1]["end_ms"]))
                        ayah["duration_ms"] = max(100, ayah["end_ms"] - ayah["start_ms"])
                    logger.info(
                        f"Recovered unmatched Ayah {ayah['ayah_number']} from opening VAD words: "
                        f"[{ayah['start_ms']}ms - {ayah['end_ms']}ms] ({ayah['duration_ms']}ms)"
                    )
                    recovered = True

            if not recovered and whisper_model is not None and len(audio_np) > 0:
                gap_s_idx = max(0, int(round(floor_sec * sr)))
                gap_e_idx = min(len(audio_np), int(round(ceil_sec * sr)))
                gap_audio = audio_np[gap_s_idx:gap_e_idx]
                vad_windows: List[Tuple[float, float]] = []
                gap_tokens: List[Dict[str, Any]] = []
                try:
                    vad_model, vad_utils = get_vad_model()
                    get_speech_ts = vad_utils["get_speech_timestamps"]
                    vad_segs = get_speech_ts(
                        torch.from_numpy(np.ascontiguousarray(gap_audio)),
                        vad_model,
                        sampling_rate=sr,
                        return_seconds=True,
                    )
                    gap_dur = float(len(gap_audio)) / float(sr)
                    for seg in vad_segs:
                        ws = max(0.0, float(seg["start"]) - 0.12)
                        we = min(gap_dur, float(seg["end"]) + 0.12)
                        if we - ws >= 0.25:
                            vad_windows.append((floor_sec + ws, floor_sec + we))
                            sl = gap_audio[int(round(ws * sr)) : int(round(we * sr))]
                            segs, _ = whisper_model.transcribe_original(
                                sl,
                                language="ar",
                                word_timestamps=True,
                                condition_on_previous_text=False,
                            )
                            for s in segs:
                                for w in getattr(s, "words", []) or []:
                                    wt = str(getattr(w, "word", "")).strip()
                                    if wt:
                                        gap_tokens.append({
                                            "word": wt,
                                            "start": floor_sec + ws + float(w.start),
                                            "end": floor_sec + ws + float(w.end),
                                        })
                except Exception as e:
                    logger.warning(f"Gap VAD recovery failed for Ayah {ayah['ayah_number']}: {e}")

                if gap_tokens:
                    match_res = _match_tokens_in_window(exp_words, gap_tokens, floor_sec, ceil_sec)
                    if match_res is not None:
                        m_start, m_end, good_matches = match_res
                        ref_s, ref_e = _refine_isolated_speech_bounds_rms(
                            rms_db_25ms, m_start, m_end, floor_ms, ceil_ms
                        )
                        if len(exp_words) == 1:
                            _apply_recovered_ayah_span(ayah, exp_words, ref_s, ref_e, matched=True)
                        else:
                            rebuilt = build_reconciled_ayah_words(exp_words, good_matches, ref_s, ref_e)
                            for w in rebuilt:
                                w["intervals"] = [{"start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}]
                            ayah["words"] = rebuilt
                            ayah["timeline_segments"] = [
                                {"word_index": w["word_index"], "start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}
                                for w in rebuilt
                            ]
                            ayah["start_ms"] = max(floor_ms, min(ref_s, rebuilt[0]["start_ms"]))
                            ayah["end_ms"] = min(ceil_ms, max(ref_e, rebuilt[-1]["end_ms"]))
                            ayah["duration_ms"] = max(100, ayah["end_ms"] - ayah["start_ms"])
                        logger.info(
                            f"Recovered unmatched Ayah {ayah['ayah_number']} via gap VAD+Whisper: "
                            f"[{ayah['start_ms']}ms - {ayah['end_ms']}ms] ({ayah['duration_ms']}ms)"
                        )
                        recovered = True

                # Isolated VAD fallback if Whisper couldn't transcribe a very short utterance (e.g. 'ص', 'ق', 'ن')
                if not recovered and vad_windows:
                    # Prefer a phrase separated from ceil_sec (avoiding clipped next-ayah onset)
                    isolated = [vw for vw in vad_windows if vw[1] <= ceil_sec - 0.35]
                    if len(isolated) == 1:
                        vw_s, vw_e = isolated[0]
                        ref_s, ref_e = _refine_isolated_speech_bounds_rms(
                            rms_db_25ms,
                            int(round(vw_s * 1000)),
                            int(round(vw_e * 1000)),
                            floor_ms,
                            ceil_ms,
                        )
                        _apply_recovered_ayah_span(ayah, exp_words, ref_s, ref_e, matched=False)
                        logger.info(
                            f"Anchored unmatched Ayah {ayah['ayah_number']} to isolated VAD segment: "
                            f"[{ayah['start_ms']}ms - {ayah['end_ms']}ms] ({ayah['duration_ms']}ms)"
                        )
                        recovered = True

            if not recovered:
                _apply_recovered_ayah_span(ayah, exp_words, floor_ms, ceil_ms, matched=False)
                logger.warning(
                    f"Fallback bounded placement for unmatched Ayah {ayah['ayah_number']}: "
                    f"[{ayah['start_ms']}ms - {ayah['end_ms']}ms]"
                )
        else:
            # Multi-ayah unmatched run: distribute proportionally within [floor_ms, ceil_ms]
            run_weights = [
                max(1, sum(max(1, len(normalize_arabic(w["text_uthmani"]))) for w in aligned_ayahs_output[k]["words"]))
                for k in range(run_s, run_e + 1)
            ]
            tot_w = float(sum(run_weights))
            cur_t = float(floor_ms)
            for rel, k in enumerate(range(run_s, run_e + 1)):
                a_start = int(round(cur_t))
                if k == run_e:
                    a_end = ceil_ms
                else:
                    a_end = int(round(cur_t + (ceil_ms - floor_ms) * (run_weights[rel] / tot_w)))
                exp_words = [w["text_uthmani"] for w in aligned_ayahs_output[k]["words"]]
                _apply_recovered_ayah_span(aligned_ayahs_output[k], exp_words, a_start, a_end, matched=False)
                cur_t = float(a_end)


def _voiced_ratio_ms(
    rms_db_25ms: np.ndarray,
    start_ms: int,
    end_ms: int,
    thresh_db: float,
    frame_ms: int = 25,
) -> float:
    """Returns the fraction of 25ms frames inside [start_ms, end_ms] above thresh_db."""
    if len(rms_db_25ms) == 0 or end_ms <= start_ms:
        return 0.0
    i_s = max(0, int(start_ms) // frame_ms)
    i_e = min(len(rms_db_25ms), max(i_s + 1, int(end_ms) // frame_ms))
    if i_e <= i_s:
        return 0.0
    return float(np.mean(rms_db_25ms[i_s:i_e] > thresh_db))


def _scan_gap_with_vad_whisper(
    audio_np: np.ndarray,
    sr: int,
    floor_sec: float,
    ceil_sec: float,
    whisper_model: Any,
) -> Tuple[List[Tuple[float, float]], List[Dict[str, Any]]]:
    """Runs Silero VAD + Whisper inside [floor_sec, ceil_sec], returning (vad_windows, tokens)."""
    vad_windows: List[Tuple[float, float]] = []
    gap_tokens: List[Dict[str, Any]] = []
    if whisper_model is None or len(audio_np) == 0 or ceil_sec <= floor_sec + 0.2:
        return vad_windows, gap_tokens
    gap_s_idx = max(0, int(round(floor_sec * sr)))
    gap_e_idx = min(len(audio_np), int(round(ceil_sec * sr)))
    gap_audio = audio_np[gap_s_idx:gap_e_idx]
    gap_dur = float(len(gap_audio)) / float(sr)
    if gap_dur < 0.2:
        return vad_windows, gap_tokens
    try:
        vad_model, vad_utils = get_vad_model()
        get_speech_ts = vad_utils["get_speech_timestamps"]
        vad_segs = get_speech_ts(
            torch.from_numpy(np.ascontiguousarray(gap_audio)),
            vad_model,
            sampling_rate=sr,
            return_seconds=True,
        )
        for seg in vad_segs:
            ws = max(0.0, float(seg["start"]) - 0.12)
            we = min(gap_dur, float(seg["end"]) + 0.12)
            if we - ws >= 0.25:
                vad_windows.append((floor_sec + ws, floor_sec + we))
                sl = gap_audio[int(round(ws * sr)) : int(round(we * sr))]
                segs, _ = whisper_model.transcribe_original(
                    sl,
                    language="ar",
                    word_timestamps=True,
                    condition_on_previous_text=False,
                )
                for s in segs:
                    for w in getattr(s, "words", []) or []:
                        wt = str(getattr(w, "word", "")).strip()
                        if wt:
                            gap_tokens.append({
                                "word": wt,
                                "start": floor_sec + ws + float(w.start),
                                "end": floor_sec + ws + float(w.end),
                            })
    except Exception as e:
        logger.warning(f"Gap VAD scan failed for [{floor_sec:.2f}s - {ceil_sec:.2f}s]: {e}")
    return vad_windows, gap_tokens


def _relocate_ghost_matched_ayahs(
    aligned_ayahs_output: List[Dict[str, Any]],
    audio_np: np.ndarray,
    sr: int,
    rms_db_25ms: np.ndarray,
    whisper_model: Any,
    head_words: Optional[List[Dict[str, Any]]] = None,
    preamble_end_ms: int = 0,
    total_duration_ms: Optional[int] = None,
    frame_ms: int = 25,
) -> None:
    """
    Detects and relocates Whisper ghost/misplaced Ayah matches — e.g. when Whisper skips
    a short isolated opening Muqatta'at like 'طه' and hallucinates it inside the silence
    right before Ayah 2 (leaving Ayah 1 with ~0% voiced energy or stranding the real
    utterance earlier in [preamble_end_ms, ayah1_start_ms]).
    """
    n_ayahs = len(aligned_ayahs_output)
    if n_ayahs == 0 or len(rms_db_25ms) < 8:
        return
    if total_duration_ms is None:
        total_duration_ms = len(rms_db_25ms) * frame_ms

    for idx, ayah in enumerate(aligned_ayahs_output):
        a_start = int(ayah["start_ms"])
        a_end = int(ayah["end_ms"])
        floor_ms = int(aligned_ayahs_output[idx - 1]["end_ms"]) if idx > 0 else max(0, int(preamble_end_ms))
        ceil_ms = int(aligned_ayahs_output[idx + 1]["start_ms"]) if idx + 1 < n_ayahs else int(total_duration_ms)
        if ceil_ms <= floor_ms + 250:
            continue

        thresh = _local_pause_thresh_db(
            rms_db_25ms,
            max(0, floor_ms - 1000),
            min(len(rms_db_25ms) * frame_ms, ceil_ms + 1000),
            frame_ms=frame_ms,
        )
        vr = _voiced_ratio_ms(rms_db_25ms, a_start, a_end, thresh, frame_ms=frame_ms)

        is_ghost = (vr < 0.25)
        is_misplaced_opening = False
        if not is_ghost and idx == 0 and len(ayah.get("words") or []) <= 2 and (a_start - floor_ms) >= 800:
            pre_s = max(0, floor_ms // frame_ms)
            pre_e = min(len(rms_db_25ms), a_start // frame_ms)
            pre_voiced_ms = int(np.sum(rms_db_25ms[pre_s:pre_e] > thresh)) * frame_ms if pre_e > pre_s else 0
            if pre_voiced_ms >= 350:
                is_misplaced_opening = True

        if not (is_ghost or is_misplaced_opening):
            continue

        search_floor_ms = floor_ms
        search_ceil_ms = ceil_ms if is_ghost else max(floor_ms + 250, a_start - 150)
        if search_ceil_ms <= search_floor_ms + 200:
            continue

        search_floor_sec = float(search_floor_ms) / 1000.0
        search_ceil_sec = float(search_ceil_ms) / 1000.0
        exp_words = [w["text_uthmani"] for w in ayah["words"]]
        relocated: Optional[Tuple[int, int, bool, Optional[Dict[int, Dict[str, Any]]]]] = None

        # 1. Fast path: check cached Stage 1 opening VAD words
        if head_words:
            match_res = _match_tokens_in_window(exp_words, head_words, search_floor_sec, search_ceil_sec)
            if match_res is not None:
                m_start, m_end, good_matches = match_res
                ref_s, ref_e = _refine_isolated_speech_bounds_rms(
                    rms_db_25ms, m_start, m_end, search_floor_ms, search_ceil_ms, frame_ms=frame_ms
                )
                ref_vr = _voiced_ratio_ms(rms_db_25ms, ref_s, ref_e, thresh, frame_ms=frame_ms)
                if ref_vr >= 0.40 and (is_misplaced_opening or ref_vr > vr + 0.25):
                    relocated = (ref_s, ref_e, True, good_matches)

        # 2. Fresh Silero VAD + Whisper scan inside the bounded gap
        if relocated is None and whisper_model is not None and len(audio_np) > 0:
            vad_windows, gap_tokens = _scan_gap_with_vad_whisper(
                audio_np, sr, search_floor_sec, search_ceil_sec, whisper_model
            )
            if gap_tokens:
                match_res = _match_tokens_in_window(exp_words, gap_tokens, search_floor_sec, search_ceil_sec)
                if match_res is not None:
                    m_start, m_end, good_matches = match_res
                    ref_s, ref_e = _refine_isolated_speech_bounds_rms(
                        rms_db_25ms, m_start, m_end, search_floor_ms, search_ceil_ms, frame_ms=frame_ms
                    )
                    ref_vr = _voiced_ratio_ms(rms_db_25ms, ref_s, ref_e, thresh, frame_ms=frame_ms)
                    if ref_vr >= 0.40 and (is_misplaced_opening or ref_vr > vr + 0.25):
                        relocated = (ref_s, ref_e, True, good_matches)

            # 3. Sole isolated VAD phrase fallback when existing match is pure silence (vr < 0.15)
            if relocated is None and is_ghost and vr < 0.15 and vad_windows:
                isolated = [vw for vw in vad_windows if vw[1] <= search_ceil_sec - 0.30]
                if len(isolated) == 1:
                    vw_s, vw_e = isolated[0]
                    ref_s, ref_e = _refine_isolated_speech_bounds_rms(
                        rms_db_25ms,
                        int(round(vw_s * 1000)),
                        int(round(vw_e * 1000)),
                        search_floor_ms,
                        search_ceil_ms,
                        frame_ms=frame_ms,
                    )
                    ref_vr = _voiced_ratio_ms(rms_db_25ms, ref_s, ref_e, thresh, frame_ms=frame_ms)
                    if ref_vr >= 0.40:
                        relocated = (ref_s, ref_e, False, None)

        if relocated is None:
            continue

        ref_s, ref_e, is_matched, good_matches = relocated
        if len(exp_words) == 1 or not good_matches:
            _apply_recovered_ayah_span(ayah, exp_words, ref_s, ref_e, matched=is_matched)
        else:
            rebuilt = build_reconciled_ayah_words(exp_words, good_matches, ref_s, ref_e)
            for w in rebuilt:
                w["intervals"] = [{"start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}]
            ayah["words"] = rebuilt
            ayah["timeline_segments"] = [
                {"word_index": w["word_index"], "start_ms": w["start_ms"], "end_ms": w["end_ms"], "is_repeat": False}
                for w in rebuilt
            ]
            ayah["start_ms"] = max(search_floor_ms, min(ref_s, rebuilt[0]["start_ms"]))
            ayah["end_ms"] = min(search_ceil_ms, max(ref_e, rebuilt[-1]["end_ms"]))
            ayah["duration_ms"] = max(100, ayah["end_ms"] - ayah["start_ms"])

        logger.info(
            f"Relocated ghost/misplaced Ayah {ayah['ayah_number']} "
            f"[{a_start}ms - {a_end}ms] (voiced={vr:.0%}) -> "
            f"[{ayah['start_ms']}ms - {ayah['end_ms']}ms] ({ayah['duration_ms']}ms)"
        )

        # If relocating freed up audio before the next Ayah (e.g. Ayah 2 onset clipped by stolen 'طه'), snap it back
        if idx + 1 < n_ayahs:
            _extend_leading_speech_onset(
                aligned_ayahs_output[idx + 1], rms_db_25ms, prev_end_ms=ayah["end_ms"], frame_ms=frame_ms
            )


def _refine_ayah_boundaries_with_pauses(
    aligned_ayahs_output: List[Dict[str, Any]],
    audio_np: np.ndarray,
    sr: int,
    rms_db_25ms: Optional[np.ndarray] = None,
) -> None:
    """
    Trims absorbed inter-ayah pauses at Ayah start/end boundaries using adaptive
    local RMS energy while keeping continuous Wasl transitions intact.
    """
    if not aligned_ayahs_output:
        return
    if rms_db_25ms is None:
        rms_db_25ms = _compute_rms_db_25ms(audio_np, sr)
    n_frames = len(rms_db_25ms)
    if n_frames < 8:
        return

    frame_ms = 25
    total_ms = n_frames * frame_ms

    for idx, ayah in enumerate(aligned_ayahs_output):
        segs = ayah.get("timeline_segments") or []
        words = ayah.get("words") or []
        if not segs or not words:
            continue

        a_start = int(ayah["start_ms"])
        a_end = int(ayah["end_ms"])
        if a_end <= a_start + 150:
            continue

        thresh = _local_pause_thresh_db(rms_db_25ms, a_start, a_end, frame_ms=frame_ms)

        # 0. Capture delayed Whisper onset on sustained opening Madd/Ghunnah after a clear pause
        prev_end_ms = int(aligned_ayahs_output[idx - 1]["end_ms"]) if idx > 0 else 0
        if _extend_leading_speech_onset(ayah, rms_db_25ms, prev_end_ms=prev_end_ms, frame_ms=frame_ms):
            segs = ayah["timeline_segments"]
            a_start = int(ayah["start_ms"])
            a_end = int(ayah["end_ms"])

        # 1. Trim genuine leading silence (including brief leaked tail + pause >= 225ms) at start_ms
        max_lead_trim_ms = min(3000, int((a_end - a_start) * 0.45))
        lead_runs = _find_rms_pause_runs(
            rms_db_25ms, a_start, a_start + max_lead_trim_ms, thresh, min_frames=9, frame_ms=frame_ms
        )
        if lead_runs and lead_runs[0][0] <= a_start + 550:
            _, p_end_ms = lead_runs[0]
            first_seg = segs[0]
            cand_start = max(a_start, p_end_ms - 60)
            max_allowed = min(first_seg["end_ms"] - 80, a_end - 150)
            if cand_start <= max_allowed and cand_start > a_start + 120:
                first_seg["start_ms"] = cand_start
                _sync_ayah_words_from_segments(ayah)
                a_start = int(ayah["start_ms"])
                a_end = int(ayah["end_ms"])

        # 2. Trim genuine end-of-ayah pause absorbed into trailing word / a_end (>= 225ms)
        segs = ayah["timeline_segments"]
        last_seg = segs[-1]
        next_start_ms = (
            int(aligned_ayahs_output[idx + 1]["start_ms"])
            if idx + 1 < len(aligned_ayahs_output)
            else total_ms
        )
        search_s_ms = max(a_start + 150, last_seg["start_ms"] + 150, a_end - 3500)
        search_e_ms = min(total_ms, a_end + 400, next_start_ms + 250)
        runs = _find_rms_pause_runs(rms_db_25ms, search_s_ms, search_e_ms, thresh, min_frames=9, frame_ms=frame_ms)
        if runs:
            # Pick the pause run that extends cleanly to/past this Ayah's end boundary
            end_runs = [r for r in runs if r[1] >= a_end - 300]
            if end_runs:
                p_start_ms, p_end_ms = end_runs[-1]
                cushion = min(130, max(60, (p_end_ms - p_start_ms) // 3))
                new_end = min(a_end, p_start_ms + cushion)
                if idx + 1 < len(aligned_ayahs_output):
                    new_end = min(new_end, next_start_ms)
                min_allowed = max(a_start + 150, last_seg["start_ms"] + 150)
                if min_allowed <= new_end < a_end - 80:
                    trimmed_segs: List[Dict[str, Any]] = []
                    for s in segs:
                        if s["start_ms"] >= new_end - 60:
                            continue
                        if s["end_ms"] > new_end:
                            s["end_ms"] = max(s["start_ms"] + 80, new_end)
                        trimmed_segs.append(s)
                    if trimmed_segs:
                        ayah["timeline_segments"] = trimmed_segs
                        _sync_ayah_words_from_segments(ayah)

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
                base_start = 0 if ayah_start_limit is None else int(ayah_start_limit)
                if ayah_end_limit is not None and int(ayah_end_limit) > base_start:
                    span = float(int(ayah_end_limit) - base_start)
                    sub_chars = [max(1, len(canonical_words[k])) for k in range(num_words)]
                    tot_chars = float(sum(sub_chars))
                    cur_t = float(base_start)
                    for k_idx in range(num_words):
                        w_start = int(round(cur_t))
                        if k_idx == num_words - 1:
                            w_end = int(ayah_end_limit)
                        else:
                            w_end = max(w_start + 40, int(round(cur_t + span * (sub_chars[k_idx] / tot_chars))))
                        words_out[k_idx] = {
                            "word_index": k_idx + 1,
                            "text_uthmani": canonical_words[k_idx],
                            "start_ms": w_start,
                            "end_ms": w_end,
                            "matched": False
                        }
                        cur_t = float(w_end)
                else:
                    step = 350
                    for k_idx in range(num_words):
                        words_out[k_idx] = {
                            "word_index": k_idx + 1,
                            "text_uthmani": canonical_words[k_idx],
                            "start_ms": int(base_start + k_idx * step),
                            "end_ms": int(base_start + (k_idx + 1) * step),
                            "matched": False
                        }

    # 3. Strictly monotonic non-overlapping smoothing (guarantees start_ms < end_ms for every word)
    res: List[Dict[str, Any]] = [w for w in words_out if w is not None]
    for w in res:
        if w["end_ms"] < w["start_ms"] + 40:
            w["end_ms"] = w["start_ms"] + 40
    for i in range(len(res) - 1):
        if res[i]["end_ms"] > res[i + 1]["start_ms"]:
            lo = res[i]["start_ms"] + 40
            hi = res[i + 1]["end_ms"] - 40
            if hi >= lo:
                mid = (res[i]["end_ms"] + res[i + 1]["start_ms"]) // 2
                split = max(lo, min(hi, mid))
                res[i]["end_ms"] = split
                res[i + 1]["start_ms"] = split
            else:
                res[i + 1]["start_ms"] = res[i]["end_ms"]
                if res[i + 1]["end_ms"] < res[i + 1]["start_ms"] + 40:
                    res[i + 1]["end_ms"] = res[i + 1]["start_ms"] + 40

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
    spoken_words: List[Dict[str, Any]],
    audio_np: Optional[np.ndarray] = None,
    sr: int = 16000,
    rms_db_25ms: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Detects repeated words and retracing (Waqf & Ibtida') in spoken recitation.
    Aligns spoken transcribed words against the Ayah's canonical words, extracts
    all playback intervals per canonical word, and constructs the chronological
    timeline_segments sequence.
    """
    if rms_db_25ms is None and audio_np is not None:
        rms_db_25ms = _compute_rms_db_25ms(audio_np, sr)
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
    # 1. Consecutive same-word matches with continuous vocalization (no >= 250ms acoustic pause)
    #    are merged into the active Madd interval rather than emitting a false repeat.
    # 2. True repeats require a >= 400ms gap plus either multi-word continuation (c_idx + 1 follows)
    #    or a substantial high-confidence multisyllabic utterance (len >= 4, dur >= 700ms, score >= 82).
    filtered_spans: List[Tuple[int, int, int]] = []  # (start_ms, end_ms, c_idx)
    seen_so_far: Dict[int, int] = {}  # c_idx -> previous end_ms
    ayah_thresh_db: Optional[float] = None
    if rms_db_25ms is not None and len(rms_db_25ms) > 0 and spoken_words:
        span_s_ms = int(round(spoken_words[0]['start'] * 1000))
        span_e_ms = int(round(spoken_words[-1]['end'] * 1000))
        ayah_thresh_db = _local_pause_thresh_db(rms_db_25ms, span_s_ms, span_e_ms)

    for idx_in_matched, (s_idx, c_idx) in enumerate(matched_spoken):
        s_w = spoken_words[s_idx]
        s_ms = int(round(s_w['start'] * 1000))
        e_ms = max(s_ms + 100, int(round(s_w['end'] * 1000)))
        dur_ms = max(60, e_ms - s_ms)

        if c_idx in seen_so_far:
            prev_e_ms = seen_so_far[c_idx]
            gap_from_prev = s_ms - prev_e_ms

            # Merge consecutive same-word tokens split by Whisper across sustained Madd/Ghunnah
            if filtered_spans and filtered_spans[-1][2] == c_idx and gap_from_prev < 3000:
                has_pause = (
                    rms_db_25ms is not None
                    and ayah_thresh_db is not None
                    and gap_from_prev >= 250
                    and _interval_has_pause(rms_db_25ms, prev_e_ms, s_ms, ayah_thresh_db, min_pause_ms=250)
                )
                if not has_pause:
                    prev_s_ms, prev_span_e_ms, _ = filtered_spans[-1]
                    merged_e_ms = max(prev_span_e_ms, e_ms)
                    filtered_spans[-1] = (prev_s_ms, merged_e_ms, c_idx)
                    seen_so_far[c_idx] = merged_e_ms
                    continue

            # Must have non-overlapping positive gap
            if gap_from_prev < 400:
                continue

            # Check next word in matched sequence
            next_c_idx = matched_spoken[idx_in_matched + 1][1] if idx_in_matched + 1 < len(matched_spoken) else None
            is_continuation = (next_c_idx == c_idx + 1)
            is_substantial = (
                len(norm_c[c_idx]) >= 4
                and dur_ms >= 700
                and match_score(s_idx, c_idx) >= 82.0
            )

            if not (is_continuation or is_substantial):
                continue

        seen_so_far[c_idx] = e_ms
        filtered_spans.append((s_ms, e_ms, c_idx))

    timeline_segments = []
    seen_canonical = set()
    word_intervals: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(K)}

    for s_ms, e_ms, c_idx in filtered_spans:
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

    # Enforce strictly valid non-overlapping timeline segments before micro-gap bridging
    for s in timeline_segments:
        if s['end_ms'] < s['start_ms'] + 40:
            s['end_ms'] = s['start_ms'] + 40
    for i in range(len(timeline_segments) - 1):
        cur_s = timeline_segments[i]
        nxt_s = timeline_segments[i + 1]
        if cur_s['end_ms'] > nxt_s['start_ms']:
            lo = cur_s['start_ms'] + 40
            hi = nxt_s['end_ms'] - 40
            if hi >= lo:
                mid = (cur_s['end_ms'] + nxt_s['start_ms']) // 2
                split = max(lo, min(hi, mid))
                cur_s['end_ms'] = split
                nxt_s['start_ms'] = split
            else:
                nxt_s['start_ms'] = cur_s['end_ms']
                if nxt_s['end_ms'] < nxt_s['start_ms'] + 40:
                    nxt_s['end_ms'] = nxt_s['start_ms'] + 40

    # Micro-gap bridging between consecutive segments:
    # If gap is <= 350ms, stretch segment end_ms to meet next segment start_ms so highlights never flicker
    for i in range(len(timeline_segments) - 1):
        cur_s = timeline_segments[i]
        nxt_s = timeline_segments[i + 1]
        gap = nxt_s['start_ms'] - cur_s['end_ms']
        if 0 < gap <= 350:
            cur_s['end_ms'] = nxt_s['start_ms']

    # Rebuild word_intervals from the cleaned timeline_segments so word and segment bounds never drift
    word_intervals = {i: [] for i in range(K)}
    for s in timeline_segments:
        c_idx = s['word_index'] - 1
        if 0 <= c_idx < K:
            word_intervals[c_idx].append({
                'start_ms': s['start_ms'],
                'end_ms': s['end_ms'],
                'is_repeat': s['is_repeat'],
            })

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

CANONICAL_ISTIADHA_WORDS = ["أَعُوذُ", "بِٱللَّهِ", "مِنَ", "ٱلشَّيْطَٰنِ", "ٱلرَّجِيمِ"]
CANONICAL_ISTIADHA_TEXT = " ".join(CANONICAL_ISTIADHA_WORDS)
CANONICAL_BASMALA_WORDS = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَٰنِ", "ٱلرَّحِيمِ"]
CANONICAL_BASMALA_TEXT = " ".join(CANONICAL_BASMALA_WORDS)


def _clean_preamble_token(text: str) -> str:
    import re
    t = normalize_arabic(text or '')
    t = re.sub(r'[^\w\s\u0600-\u06FF]', '', t)
    t = re.sub(r'(.)\1{2,}', r'\1', t)
    return t.strip()


def _words_to_whisper_dicts(words: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for w in words:
        if isinstance(w, dict):
            out.append({
                "word": str(w.get("word", "")).strip(),
                "start": float(w.get("start", 0.0)),
                "end": float(w.get("end", 0.0)),
            })
        else:
            out.append({
                "word": str(getattr(w, "word", "")).strip(),
                "start": float(getattr(w, "start", 0.0)),
                "end": float(getattr(w, "end", 0.0)),
            })
    return out


def _dp_align_canonical_words(
    canonical_words: List[str],
    whisper_words: List[Dict[str, Any]],
    start_limit_ms: Optional[int] = None,
    end_limit_ms: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Aligns Whisper word dicts onto canonical Uthmani words via Needleman-Wunsch DP."""
    if not canonical_words or not whisper_words:
        return []

    n_c = len(canonical_words)
    n_t = len(whisper_words)
    sim_matrix = np.full((n_c, n_t), -1.0, dtype=np.float32)

    for ci, c_w in enumerate(canonical_words):
        norm_c = normalize_arabic(c_w)
        for tj, t_w in enumerate(whisper_words):
            norm_t = normalize_arabic(t_w["word"])
            if norm_c == norm_t:
                sim_matrix[ci, tj] = 2.0
            else:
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

    if not matches:
        return []

    return build_reconciled_ayah_words(
        canonical_words,
        matches,
        ayah_start_limit=start_limit_ms,
        ayah_end_limit=end_limit_ms,
    )


def _build_preamble_payload(
    canonical_words: List[str],
    canonical_text: str,
    reconciled_words: List[Dict[str, Any]],
    transcribed_words: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Normalizes a reconciled preamble word list into the same Ayah-compatible schema
    (`words`, `word_count`, `intervals`, `timeline_segments` with micro-gap bridging).
    """
    spoken_from_reconciled = [
        {
            "word": w["text_uthmani"],
            "start": float(w["start_ms"]) / 1000.0,
            "end": float(w["end_ms"]) / 1000.0,
        }
        for w in reconciled_words
    ]

    # Check if the raw transcription captured genuine repeated preamble words
    final_words = None
    timeline_segments = None
    if transcribed_words and len(transcribed_words) > len(canonical_words):
        rep_words, rep_timeline = extract_ayah_repetitions_and_timeline(
            canonical_words=canonical_words,
            reconciled_words=[dict(w) for w in reconciled_words],
            spoken_words=transcribed_words,
        )
        if any(seg.get("is_repeat") for seg in rep_timeline):
            final_words = rep_words
            timeline_segments = rep_timeline

    if final_words is None or timeline_segments is None:
        final_words, timeline_segments = extract_ayah_repetitions_and_timeline(
            canonical_words=canonical_words,
            reconciled_words=[dict(w) for w in reconciled_words],
            spoken_words=spoken_from_reconciled,
        )

    start_ms = final_words[0]["start_ms"] if final_words else 0
    end_ms = final_words[-1]["end_ms"] if final_words else 0
    if timeline_segments:
        start_ms = min(start_ms, timeline_segments[0]["start_ms"])
        end_ms = max(end_ms, timeline_segments[-1]["end_ms"])

    return {
        "text": canonical_text,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": max(100, end_ms - start_ms),
        "word_count": len(final_words),
        "words": final_words,
        "timeline_segments": timeline_segments,
        "head_end_sec": float(end_ms) / 1000.0,
    }


def _forced_align_preamble_window(
    canonical_words: List[str],
    canonical_text: str,
    audio_np: Optional[np.ndarray],
    sr: int,
    win_start_sec: float,
    win_end_sec: float,
    whisper_model: Optional[Any] = None,
    fallback_whisper_words: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Runs forced alignment (stable_whisper.align) on an isolated preamble speech window,
    falling back to Needleman-Wunsch DP on transcribed words when needed.
    """
    reconciled_words: List[Dict[str, Any]] = []

    if (
        whisper_model is not None
        and audio_np is not None
        and win_end_sec > win_start_sec + 0.25
    ):
        s_idx = max(0, int(round(win_start_sec * sr)))
        e_idx = min(len(audio_np), int(round(win_end_sec * sr)))
        audio_slice = audio_np[s_idx:e_idx]
        if len(audio_slice) > int(0.25 * sr):
            try:
                align_res = whisper_model.align(audio_slice, canonical_text, language="ar")
                aligned_words: List[Dict[str, Any]] = []
                for seg in getattr(align_res, "segments", []) or []:
                    for w in getattr(seg, "words", []) or []:
                        w_text = str(getattr(w, "word", "")).strip()
                        if not w_text:
                            continue
                        w_start = max(win_start_sec, float(getattr(w, "start", 0.0)) + win_start_sec)
                        w_end = min(win_end_sec, float(getattr(w, "end", 0.0)) + win_start_sec)
                        if w_end > w_start:
                            aligned_words.append({
                                "word": w_text,
                                "start": w_start,
                                "end": w_end,
                            })
                if aligned_words:
                    reconciled_words = _dp_align_canonical_words(
                        canonical_words,
                        aligned_words,
                        start_limit_ms=int(round(win_start_sec * 1000)),
                        end_limit_ms=int(round(win_end_sec * 1000)),
                    )
            except Exception as e:
                logger.warning(f"Forced align fallback for preamble '{canonical_text}': {e}")

    if not reconciled_words and fallback_whisper_words:
        reconciled_words = _dp_align_canonical_words(
            canonical_words,
            fallback_whisper_words,
            start_limit_ms=int(round(win_start_sec * 1000)),
            end_limit_ms=int(round(win_end_sec * 1000)),
        )

    if not reconciled_words:
        return None

    return _build_preamble_payload(
        canonical_words=canonical_words,
        canonical_text=canonical_text,
        reconciled_words=reconciled_words,
        transcribed_words=fallback_whisper_words,
    )


def _find_istiadha_span(head_words: List[Dict[str, Any]]) -> Optional[Tuple[int, int]]:
    """Finds (start_idx, end_idx) of Isti'adha in normalized head_words, if present."""
    if not head_words:
        return None

    cleaned = [_clean_preamble_token(w["word"]) for w in head_words]
    refuge_tokens = {"اعوذ", "اوز", "استعيذ", "نعوذ", "اعود", "اود"}

    for j, tok in enumerate(cleaned):
        is_start = tok in refuge_tokens or fuzz.ratio(tok, "اعوذ") >= 72
        if not is_start and tok in {"بالله", "بلله"}:
            # Allow missing first word if followed shortly by الشيطان الرجيم
            is_start = True
        if not is_start:
            continue

        # Search forward within a reasonable window (stopping before Basmala's 'بسم')
        max_i = min(len(cleaned) - 1, j + 10)
        best_end = -1
        for i in range(j + 1, max_i + 1):
            if i > j + 1 and (cleaned[i] in {"بسم", "باسم"} or fuzz.ratio(cleaned[i], "بسم") >= 80):
                break
            if (
                cleaned[i] in {"الرجيم", "رجيم", "الرجم"}
                or ("ج" in cleaned[i] and fuzz.ratio(cleaned[i], "الرجيم") >= 70)
            ):
                best_end = i
                break
            if cleaned[i] in {"الشيطان", "شيطان", "شيطن"} or fuzz.ratio(cleaned[i], "الشيطان") >= 75:
                best_end = i

        if best_end != -1:
            span_text = " ".join(w["word"] for w in head_words[j : best_end + 1])
            if is_standalone_istiadha(span_text):
                return (j, best_end)

    return None


def _find_basmala_span(
    head_words: List[Dict[str, Any]],
    min_idx: int = 0,
    istiadha_end_ms: Optional[int] = None,
) -> Optional[Tuple[int, int]]:
    """Finds (start_idx, end_idx) of Basmala in normalized head_words, if present."""
    if not head_words:
        return None

    cleaned = [_clean_preamble_token(w["word"]) for w in head_words]
    min_start_sec = max(0.0, (istiadha_end_ms / 1000.0) - 0.15) if istiadha_end_ms else 0.0

    for i in range(min_idx, len(cleaned)):
        w_end = head_words[i]["end"]
        if w_end < min_start_sec:
            continue
        is_rahim = (
            cleaned[i] in {"الرحيم", "رحيم"}
            or ("ي" in cleaned[i] and "رحمن" not in cleaned[i] and fuzz.ratio(cleaned[i], "الرحيم") >= 75)
        )
        if is_rahim:
            for j in range(i - 1, min_idx - 1, -1):
                w_start = head_words[j]["start"]
                if w_start < min_start_sec:
                    break
                if fuzz.ratio(cleaned[j], "بسم") >= 75 or cleaned[j] in {"بسم", "باسم"}:
                    mid_text = " ".join(cleaned[j : i + 1])
                    if any(k in mid_text for k in ["الله", "رحمن", "الرحمن"]):
                        return (j, i)

    return None


def _align_preamble_from_span(
    head_words: List[Dict[str, Any]],
    span: Tuple[int, int],
    canonical_words: List[str],
    canonical_text: str,
    floor_sec: float = 0.0,
    audio_np: Optional[np.ndarray] = None,
    sr: int = 16000,
    whisper_model: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Refines a detected preamble span using forced alignment + DP word reconciliation."""
    start_idx, end_idx = span
    whisper_words = head_words[start_idx : end_idx + 1]
    if not whisper_words:
        return None

    win_start = max(floor_sec, whisper_words[0]["start"] - 0.15)
    win_end = whisper_words[-1]["end"] + 0.15
    if end_idx + 1 < len(head_words):
        next_start = head_words[end_idx + 1]["start"]
        if next_start > whisper_words[-1]["start"]:
            win_end = min(win_end, max(whisper_words[-1]["end"], next_start))
    if audio_np is not None:
        win_end = min(float(len(audio_np)) / float(sr), win_end)

    return _forced_align_preamble_window(
        canonical_words=canonical_words,
        canonical_text=canonical_text,
        audio_np=audio_np,
        sr=sr,
        win_start_sec=win_start,
        win_end_sec=win_end,
        whisper_model=whisper_model,
        fallback_whisper_words=whisper_words,
    )


def align_istiadha_preamble(
    head_words: List[Any],
    audio_np: Optional[np.ndarray] = None,
    sr: int = 16000,
    whisper_model: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Extracts acoustic word timestamps for Isti'adha."""
    normalized_words = _words_to_whisper_dicts(head_words)
    span = _find_istiadha_span(normalized_words)
    if not span:
        return None
    return _align_preamble_from_span(
        head_words=normalized_words,
        span=span,
        canonical_words=CANONICAL_ISTIADHA_WORDS,
        canonical_text=CANONICAL_ISTIADHA_TEXT,
        floor_sec=0.0,
        audio_np=audio_np,
        sr=sr,
        whisper_model=whisper_model,
    )


def align_basmala_preamble(
    head_words: List[Any],
    istiadha_end_ms: Optional[int] = None,
    audio_np: Optional[np.ndarray] = None,
    sr: int = 16000,
    whisper_model: Optional[Any] = None,
    min_idx: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Extracts acoustic word timestamps for the 4 canonical words of Bismillah:
    ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَٰنِ", "ٱلرَّحِيمِ"].
    Locates the spoken Basmala window in head_words, runs forced alignment + DP reconciliation,
    and returns exact start_ms, end_ms, word-level timestamps, and timeline_segments.
    """
    normalized_words = _words_to_whisper_dicts(head_words)
    span = _find_basmala_span(normalized_words, min_idx=min_idx, istiadha_end_ms=istiadha_end_ms)
    if not span:
        return None
    ist_floor = (float(istiadha_end_ms) / 1000.0) if istiadha_end_ms else 0.0
    return _align_preamble_from_span(
        head_words=normalized_words,
        span=span,
        canonical_words=CANONICAL_BASMALA_WORDS,
        canonical_text=CANONICAL_BASMALA_TEXT,
        floor_sec=ist_floor,
        audio_np=audio_np,
        sr=sr,
        whisper_model=whisper_model,
    )


def _transcribe_opening_vad_words(
    head_audio: np.ndarray,
    sr: int,
    whisper_model: Any,
    max_vad_chunks: int = 6,
) -> List[Dict[str, Any]]:
    """
    Uses Silero VAD to split opening audio into breath/phrase segments before Whisper transcription.
    Isolating each opening phrase prevents Tarteel Whisper from skipping Basmala/Isti'adha
    when Surah ayahs immediately follow.
    """
    head_dur = float(len(head_audio)) / float(sr)
    speech_windows: List[Tuple[float, float]] = []

    try:
        vad_model, vad_utils = get_vad_model()
        get_speech_ts = vad_utils["get_speech_timestamps"]
        vad_segs = get_speech_ts(
            torch.from_numpy(np.ascontiguousarray(head_audio)),
            vad_model,
            sampling_rate=sr,
            return_seconds=True,
        )
        for seg in vad_segs[:max_vad_chunks]:
            c_start = max(0.0, float(seg["start"]) - 0.12)
            c_end = min(head_dur, float(seg["end"]) + 0.12)
            if c_end - c_start >= 0.25:
                speech_windows.append((c_start, c_end))
    except Exception as e:
        logger.warning(f"VAD opening split failed, falling back to full head scan: {e}")

    if not speech_windows:
        speech_windows = [(0.0, head_dur)]

    collected: List[Dict[str, Any]] = []
    for c_start, c_end in speech_windows:
        s_idx = int(round(c_start * sr))
        e_idx = int(round(c_end * sr))
        chunk_audio = head_audio[s_idx:e_idx]
        segs, _ = whisper_model.transcribe_original(
            chunk_audio,
            language="ar",
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        for s in segs:
            for w in getattr(s, "words", []) or []:
                g_start = round(float(w.start) + c_start, 3)
                g_end = round(float(w.end) + c_start, 3)
                w_text = str(getattr(w, "word", "")).strip()
                if not w_text:
                    continue
                if collected and g_start < collected[-1]["end"] - 0.08:
                    # Skip duplicate boundary token from adjacent padded VAD slice
                    prev_norm = normalize_arabic(collected[-1]["word"])
                    cur_norm = normalize_arabic(w_text)
                    if prev_norm == cur_norm or fuzz.ratio(prev_norm, cur_norm) >= 75:
                        continue
                collected.append({"word": w_text, "start": g_start, "end": g_end})

    return collected


def _trim_window_with_vad(
    audio_slice: np.ndarray,
    sr: int,
    base_offset_sec: float,
) -> Tuple[float, float]:
    """Finds tight speech bounds [start_sec, end_sec] inside a pre-Ayah audio window via Silero VAD."""
    dur = float(len(audio_slice)) / float(sr)
    try:
        vad_model, vad_utils = get_vad_model()
        get_speech_ts = vad_utils["get_speech_timestamps"]
        vad_segs = get_speech_ts(
            torch.from_numpy(np.ascontiguousarray(audio_slice)),
            vad_model,
            sampling_rate=sr,
            return_seconds=True,
        )
        if vad_segs:
            s_t = max(0.0, float(vad_segs[0]["start"]) - 0.1)
            e_t = min(dur, float(vad_segs[-1]["end"]) + 0.1)
            # Extend trailing end using adaptive RMS so sustained melodic Madd isn't clipped early
            slice_rms_25 = _compute_rms_db_25ms(audio_slice, sr)
            if len(slice_rms_25) > 4:
                thresh = _local_pause_thresh_db(slice_rms_25, 0, int(dur * 1000))
                last_active = None
                for k in range(len(slice_rms_25) - 1, -1, -1):
                    if slice_rms_25[k] > thresh:
                        last_active = k
                        break
                if last_active is not None:
                    rms_end_t = min(dur, (last_active + 1) * 0.025 + 0.12)
                    e_t = max(e_t, rms_end_t)
            if e_t > s_t + 0.3:
                return base_offset_sec + s_t, base_offset_sec + e_t
    except Exception as e:
        logger.warning(f"VAD trim inside preamble window failed: {e}")
    return base_offset_sec, base_offset_sec + dur


def _build_proportional_preamble(
    canonical_words: List[str],
    canonical_text: str,
    start_ms: int,
    end_ms: int,
) -> Dict[str, Any]:
    """Proportional fallback when acoustic alignment is unavailable."""
    dur_ms = max(100, end_ms - start_ms)
    weights = [max(1, len(normalize_arabic(w))) for w in canonical_words]
    total_w = float(sum(weights))
    cur_t = float(start_ms)
    reconciled: List[Dict[str, Any]] = []
    for idx, w in enumerate(canonical_words):
        if idx == len(canonical_words) - 1:
            w_end = end_ms
        else:
            w_end = int(round(cur_t + dur_ms * (weights[idx] / total_w)))
        reconciled.append({
            "word_index": idx + 1,
            "text_uthmani": w,
            "start_ms": int(round(cur_t)),
            "end_ms": max(int(round(cur_t)) + 40, w_end),
            "matched": False,
        })
        cur_t = float(reconciled[-1]["end_ms"])
    return _build_preamble_payload(canonical_words, canonical_text, reconciled)


def _offset_segment_timestamps(seg_obj: Dict[str, Any], offset_ms: int) -> None:
    """Applies a global millisecond offset to an Ayah or Preamble segment in-place."""
    seg_obj["start_ms"] += offset_ms
    seg_obj["end_ms"] += offset_ms
    for w in seg_obj.get("words") or []:
        w["start_ms"] += offset_ms
        w["end_ms"] += offset_ms
        for inv in w.get("intervals") or []:
            inv["start_ms"] += offset_ms
            inv["end_ms"] += offset_ms
    for t_seg in seg_obj.get("timeline_segments") or []:
        t_seg["start_ms"] += offset_ms
        t_seg["end_ms"] += offset_ms


def _clamp_preamble_before_first_ayah(
    preamble_seg: Dict[str, Any],
    first_ayah_start_ms: int,
) -> None:
    """Ensures a preamble phrase never overlaps past Ayah 1's start timestamp."""
    if not preamble_seg or preamble_seg["end_ms"] <= first_ayah_start_ms:
        return
    words = preamble_seg.get("words") or []
    if words and first_ayah_start_ms > words[-1]["start_ms"]:
        words[-1]["end_ms"] = first_ayah_start_ms
        if words[-1].get("intervals"):
            words[-1]["intervals"][-1]["end_ms"] = first_ayah_start_ms
        for t_seg in preamble_seg.get("timeline_segments") or []:
            if t_seg["end_ms"] > first_ayah_start_ms:
                t_seg["end_ms"] = max(t_seg["start_ms"] + 40, first_ayah_start_ms)
        preamble_seg["end_ms"] = first_ayah_start_ms
        preamble_seg["duration_ms"] = max(100, preamble_seg["end_ms"] - preamble_seg["start_ms"])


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
    model_choice: str = "cohere-2b"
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

    req_model = resolve_model_choice(model_choice)
    model_info = AVAILABLE_MODELS.get(req_model, AVAILABLE_MODELS["tarteel-base"])
    notify("model_load", 10, f"Loading {model_info['name']} ({model_info['params']}) on {DEVICE.upper()} ({COMPUTE_TYPE})...")
    whisper_model = get_alignment_model(req_model)
    actual_model = getattr(whisper_model, "model_name", req_model)
    actual_model_info = AVAILABLE_MODELS.get(actual_model, model_info)
    actual_device = getattr(whisper_model, "device_label", DEVICE)
    actual_compute = getattr(whisper_model, "compute_type", COMPUTE_TYPE)
    if getattr(whisper_model, "is_fallback", False):
        notify("model_load", 12, f"'{req_model}' unavailable — automatically fell back to {actual_model_info['name']} ({actual_device.upper()}).")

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
    head_words: List[Dict[str, Any]] = []
    rec_offset_sec = recitation_start_sec or 0.0
    is_basmala_preamble_context = (surah_number > 1 or start_a > 1)
    need_istiadha = bool(expect_istiadha)
    need_basmala = bool(expect_basmala and is_basmala_preamble_context)

    if need_istiadha or need_basmala:
        notify("preamble", 15, "Inspecting opening audio for Isti'adha and Basmala...")
        head_dur = min(max(35.0, (recitation_start_sec or 0.0) + 10.0), total_audio_duration_sec)
        head_audio = audio_np[: int(head_dur * sr)]
        try:
            head_words = _transcribe_opening_vad_words(head_audio, sr, whisper_model, max_vad_chunks=6)

            if need_istiadha:
                ist_result = align_istiadha_preamble(
                    head_words,
                    audio_np=audio_np,
                    sr=sr,
                    whisper_model=whisper_model,
                )
                if ist_result:
                    preamble_meta["has_istiadha"] = True
                    preamble_meta["istiadha"] = {k: v for k, v in ist_result.items() if k != "head_end_sec"}
                    rec_offset_sec = max(rec_offset_sec, ist_result.get("head_end_sec", ist_result["end_ms"] / 1000.0))
                    logger.info(
                        f"Detected and aligned Isti'adha preamble: [{ist_result['start_ms']}ms - {ist_result['end_ms']}ms] "
                        f"with {ist_result['word_count']} acoustic words"
                    )

            if need_basmala:
                ist_end_ms = preamble_meta["istiadha"]["end_ms"] if preamble_meta["has_istiadha"] else None
                bas_result = align_basmala_preamble(
                    head_words,
                    istiadha_end_ms=ist_end_ms,
                    audio_np=audio_np,
                    sr=sr,
                    whisper_model=whisper_model,
                )
                if bas_result:
                    preamble_meta["has_basmala"] = True
                    preamble_meta["basmala"] = {k: v for k, v in bas_result.items() if k != "head_end_sec"}
                    rec_offset_sec = max(rec_offset_sec, bas_result.get("head_end_sec", bas_result["end_ms"] / 1000.0))
                    logger.info(
                        f"Detected and aligned Basmala preamble: [{bas_result['start_ms']}ms - {bas_result['end_ms']}ms] "
                        f"with {bas_result['word_count']} acoustic words"
                    )
                else:
                    logger.info("Basmala not detected directly in opening VAD segments: will align before first Ayah start.")
        except Exception as e:
            logger.warning(f"Error inspecting preambles: {e}")

    # Stage 2: Transcribe Full Recitation Audio
    # Whisper uses 60s-90s rolling sub-chunks across parallel CPU workers;
    # CrispASR Cohere auto-chunks internally at 35s, so larger 180s slices give
    # smooth SSE progress updates with minimal overlap and zero GPU contention.
    is_crispasr = getattr(whisper_model, "model_type", "") == "crispasr"
    all_transcribed_words = []
    num_workers = 1 if is_crispasr else get_num_workers()

    parallel_tasks = []
    target_subchunk_sec = 180.0 if is_crispasr else 75.0
    max_single_chunk_sec = 210.0 if is_crispasr else 90.0
    quiet_search_lo = 155.0 if is_crispasr else 62.0
    quiet_search_hi = 195.0 if is_crispasr else 82.0
    subchunk_overlap_sec = 2.0 if is_crispasr else 2.5

    def append_range_subchunks(range_s: float, range_e: float) -> None:
        cur_t = range_s
        while cur_t < range_e:
            nominal_end = cur_t + target_subchunk_sec
            if range_e - cur_t <= max_single_chunk_sec or nominal_end >= range_e:
                sub_e = range_e
            else:
                sub_e = _find_quiet_cut_sec(
                    audio_np,
                    sr,
                    cur_t + quiet_search_lo,
                    min(range_e - 10.0, cur_t + quiet_search_hi),
                    fallback_sec=nominal_end,
                )
            s_idx = int(cur_t * sr)
            e_idx = int(sub_e * sr)
            parallel_tasks.append({
                "part_index": len(parallel_tasks) + 1,
                "start_sec": cur_t,
                "end_sec": sub_e,
                "audio": audio_np[s_idx:e_idx]
            })
            if sub_e >= range_e:
                break
            cur_t = max(cur_t + 10.0, sub_e - subchunk_overlap_sec)

    if len(parts_meta) > 1:
        part_boundary_overlap_sec = 1.5
        for p_idx, p in enumerate(parts_meta):
            raw_s = float(p["start_sec"])
            raw_e = float(p["end_sec"])
            p_s = max(0.0, raw_s - part_boundary_overlap_sec) if p_idx > 0 else raw_s
            p_e = min(total_audio_duration_sec, raw_e + part_boundary_overlap_sec) if p_idx < len(parts_meta) - 1 else raw_e
            append_range_subchunks(p_s, p_e)
    else:
        append_range_subchunks(0.0, total_audio_duration_sec)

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
            norm = _match_norm(w)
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
            t_w = _match_norm(all_transcribed_words[j]["word"])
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
    rms_db_25ms = _compute_rms_db_25ms(audio_np, sr)
    last_claimed_t = -1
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
        prev_max_t = last_claimed_t
        for prev_idx in range(idx - 1, -1, -1):
            prev_a_num = canonical_ayahs[prev_idx]["number_in_surah"]
            if ayah_matched_t.get(prev_a_num):
                prev_max_t = max(prev_max_t, max(ayah_matched_t[prev_a_num]))
                break

        next_min_t = len(all_transcribed_words)
        for next_idx in range(idx + 1, len(canonical_ayahs)):
            next_a_num = canonical_ayahs[next_idx]["number_in_surah"]
            if ayah_matched_t.get(next_a_num):
                next_min_t = min(next_min_t, min(ayah_matched_t[next_a_num]))
                break

        t_list = ayah_matched_t.get(a_num, [])
        if t_list:
            min_t = min(t_list)
            max_t = max(t_list)

            canon_norms = set(normalize_arabic(w) for w in exp_words if normalize_arabic(w))

            def _matches_ayah_vocab(w_idx: int) -> bool:
                cand_norm = normalize_arabic(all_transcribed_words[w_idx]["word"])
                return bool(cand_norm and any(cand_norm == cn or fuzz.ratio(cand_norm, cn) >= 70 for cn in canon_norms))

            # Walk backward from min_t, allowing up to 3 noisy ASR tokens to bridge
            # an opening repetition (e.g. Waqf & Ibtida' across noisy chunk boundaries).
            start_t = min_t
            probe = min_t - 1
            noise_run = 0
            while probe > prev_max_t:
                if _matches_ayah_vocab(probe):
                    start_t = probe
                    noise_run = 0
                else:
                    noise_run += 1
                    if noise_run > 3:
                        break
                probe -= 1

            end_t = max_t
            probe = max_t + 1
            noise_run = 0
            while probe < next_min_t:
                if _matches_ayah_vocab(probe):
                    end_t = probe
                    noise_run = 0
                else:
                    noise_run += 1
                    if noise_run > 2:
                        break
                probe += 1

            last_claimed_t = max(last_claimed_t, end_t)
            slice_transcribed = all_transcribed_words[start_t : end_t + 1]
        else:
            slice_transcribed = []

        reconciled_words, timeline_segments = extract_ayah_repetitions_and_timeline(
            canonical_words=exp_words,
            reconciled_words=reconciled_words,
            spoken_words=slice_transcribed,
            audio_np=audio_np,
            sr=sr,
            rms_db_25ms=rms_db_25ms,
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

    # Sort in Quranic sequence, recover any completely unmatched Ayahs (e.g. skipped Muqatta'at like 'طه'),
    # and refine inter-ayah pauses at boundaries
    aligned_ayahs_output.sort(key=lambda x: x["ayah_number"])
    preamble_floor_ms = int(round(rec_offset_sec * 1000))
    if preamble_meta["has_basmala"] and preamble_meta["basmala"]:
        preamble_floor_ms = max(preamble_floor_ms, int(preamble_meta["basmala"]["end_ms"]))
    elif preamble_meta["has_istiadha"] and preamble_meta["istiadha"]:
        preamble_floor_ms = max(preamble_floor_ms, int(preamble_meta["istiadha"]["end_ms"]))
    _recover_unmatched_ayahs(
        aligned_ayahs_output=aligned_ayahs_output,
        ayah_matched_t=ayah_matched_t,
        audio_np=audio_np,
        sr=sr,
        rms_db_25ms=rms_db_25ms,
        whisper_model=whisper_model,
        head_words=head_words,
        preamble_end_ms=preamble_floor_ms,
        total_duration_ms=int(round(total_audio_duration_sec * 1000)),
    )
    _refine_ayah_boundaries_with_pauses(aligned_ayahs_output, audio_np, sr, rms_db_25ms=rms_db_25ms)
    _relocate_ghost_matched_ayahs(
        aligned_ayahs_output=aligned_ayahs_output,
        audio_np=audio_np,
        sr=sr,
        rms_db_25ms=rms_db_25ms,
        whisper_model=whisper_model,
        head_words=head_words,
        preamble_end_ms=preamble_floor_ms,
        total_duration_ms=int(round(total_audio_duration_sec * 1000)),
    )

    # Stage 4b: Recover & force-align any missed preamble inside the isolated pre-Ayah-1 window
    first_ayah_start_ms = aligned_ayahs_output[0]["start_ms"] if aligned_ayahs_output else 0
    first_ayah_num = aligned_ayahs_output[0]["ayah_number"] if aligned_ayahs_output else start_a

    if aligned_ayahs_output and first_ayah_start_ms > 1200:
        missing_ist = need_istiadha and not preamble_meta["has_istiadha"]
        missing_bas = need_basmala and not preamble_meta["has_basmala"]

        if missing_ist or missing_bas:
            pre_ceil_sec = float(first_ayah_start_ms) / 1000.0
            if missing_ist and preamble_meta["has_basmala"] and preamble_meta["basmala"]:
                pre_ceil_sec = min(pre_ceil_sec, float(preamble_meta["basmala"]["start_ms"]) / 1000.0)

            if pre_ceil_sec > 1.0:
                try:
                    pre_audio = audio_np[: int(round(pre_ceil_sec * sr))]
                    pre_words = _transcribe_opening_vad_words(pre_audio, sr, whisper_model, max_vad_chunks=4)

                    if missing_ist:
                        ist_res = align_istiadha_preamble(
                            pre_words,
                            audio_np=audio_np,
                            sr=sr,
                            whisper_model=whisper_model,
                        )
                        if ist_res:
                            preamble_meta["has_istiadha"] = True
                            preamble_meta["istiadha"] = {k: v for k, v in ist_res.items() if k != "head_end_sec"}
                            logger.info(
                                f"Stage 4b recovered Isti'adha preamble: [{ist_res['start_ms']}ms - {ist_res['end_ms']}ms] "
                                f"with {ist_res['word_count']} acoustic words"
                            )

                    if missing_bas:
                        ist_end_ms = preamble_meta["istiadha"]["end_ms"] if preamble_meta["has_istiadha"] else None
                        bas_res = align_basmala_preamble(
                            pre_words,
                            istiadha_end_ms=ist_end_ms,
                            audio_np=audio_np,
                            sr=sr,
                            whisper_model=whisper_model,
                        )
                        if bas_res:
                            preamble_meta["has_basmala"] = True
                            preamble_meta["basmala"] = {k: v for k, v in bas_res.items() if k != "head_end_sec"}
                            logger.info(
                                f"Stage 4b recovered Basmala preamble: [{bas_res['start_ms']}ms - {bas_res['end_ms']}ms] "
                                f"with {bas_res['word_count']} acoustic words"
                            )
                except Exception as e:
                    logger.warning(f"Stage 4b pre-Ayah preamble scan failed: {e}")

        # If Basmala is still missing after Stage 4b transcription scan, force-align on VAD-trimmed pre-Ayah-1 window
        if need_basmala and not preamble_meta["has_basmala"] and first_ayah_start_ms > 1500:
            bas_floor_sec = (
                float(preamble_meta["istiadha"]["end_ms"]) / 1000.0
                if preamble_meta["has_istiadha"] and preamble_meta["istiadha"]
                else 0.0
            )
            bas_ceil_sec = float(first_ayah_start_ms) / 1000.0
            if bas_ceil_sec - bas_floor_sec > 0.8:
                slice_audio = audio_np[int(round(bas_floor_sec * sr)) : int(round(bas_ceil_sec * sr))]
                win_start_sec, win_end_sec = _trim_window_with_vad(slice_audio, sr, bas_floor_sec)
                forced_bas = _forced_align_preamble_window(
                    canonical_words=CANONICAL_BASMALA_WORDS,
                    canonical_text=CANONICAL_BASMALA_TEXT,
                    audio_np=audio_np,
                    sr=sr,
                    win_start_sec=win_start_sec,
                    win_end_sec=win_end_sec,
                    whisper_model=whisper_model,
                )
                if forced_bas:
                    preamble_meta["has_basmala"] = True
                    preamble_meta["basmala"] = {k: v for k, v in forced_bas.items() if k != "head_end_sec"}
                    logger.info(
                        f"Forced-aligned Basmala preamble before Ayah {first_ayah_num}: "
                        f"[{forced_bas['start_ms']}ms - {forced_bas['end_ms']}ms] with {forced_bas['word_count']} acoustic words"
                    )
                else:
                    bas_start_ms = max(int(round(bas_floor_sec * 1000)), int(round(win_start_sec * 1000)))
                    bas_end_ms = min(first_ayah_start_ms, int(round(win_end_sec * 1000)))
                    if bas_end_ms - bas_start_ms < 800:
                        bas_start_ms = int(round(bas_floor_sec * 1000))
                        bas_end_ms = first_ayah_start_ms
                    preamble_meta["has_basmala"] = True
                    preamble_meta["basmala"] = {
                        k: v
                        for k, v in _build_proportional_preamble(
                            CANONICAL_BASMALA_WORDS,
                            CANONICAL_BASMALA_TEXT,
                            bas_start_ms,
                            bas_end_ms,
                        ).items()
                        if k != "head_end_sec"
                    }
                    logger.info(
                        f"Anchored Basmala preamble before Ayah {first_ayah_num}: "
                        f"[{bas_start_ms}ms - {bas_end_ms}ms] with proportional word intervals"
                    )

    # Extend sustained melodic Madd tails and guarantee non-overlapping preamble -> Ayah 1 boundaries
    if aligned_ayahs_output:
        if preamble_meta["has_basmala"] and preamble_meta["basmala"]:
            _extend_preamble_madd_tail(preamble_meta["basmala"], rms_db_25ms, first_ayah_start_ms)
            _clamp_preamble_before_first_ayah(preamble_meta["basmala"], first_ayah_start_ms)
        if preamble_meta["has_istiadha"] and preamble_meta["istiadha"]:
            ist_ceil = (
                preamble_meta["basmala"]["start_ms"]
                if preamble_meta["has_basmala"] and preamble_meta["basmala"]
                else first_ayah_start_ms
            )
            _extend_preamble_madd_tail(preamble_meta["istiadha"], rms_db_25ms, ist_ceil)
            _clamp_preamble_before_first_ayah(preamble_meta["istiadha"], ist_ceil)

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
        "model_used": f"{actual_model_info['hf_repo']} ({actual_model_info['name']})",
        "model_choice": actual_model,
        "requested_model_choice": req_model,
        "fallback_used": bool(getattr(whisper_model, "is_fallback", False)),
        "device": actual_device,
        "compute_type": actual_compute,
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
            _offset_segment_timestamps(preamble["istiadha"], offset_ms)

        if preamble.get("has_basmala") and preamble.get("basmala"):
            _offset_segment_timestamps(preamble["basmala"], offset_ms)

        # Adjust ayah & word timestamps with global offset
        seg_ayahs = seg_result.get("ayahs") or []
        for ayah in seg_ayahs:
            _offset_segment_timestamps(ayah, offset_ms)
            ayah["segment_id"] = seg_id
            ayah["segment_label"] = seg_label
            ayah["surah_number"] = surah_num
            ayah["surah_name_en"] = seg_result["surah_name_en"]
            ayah["surah_name_ar"] = seg_result["surah_name_ar"]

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

