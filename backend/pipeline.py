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
    get_num_workers, get_threads_per_worker
)
from backend.quran_data import normalize_arabic, get_surah_data
from backend.audio_utils import get_audio_duration_sec

logger = logging.getLogger(__name__)

# Global singletons for loaded models to avoid re-allocating memory
_VAD_MODEL = None
_VAD_UTILS = None
_WHISPER_STABLE_MODEL = None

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

def get_alignment_model():
    """
    Lazy-loads tarteel-ai/whisper-base-ar-quran wrapped with stable-ts and CTranslate2.
    Uses multi-worker INT8 parallel execution across CPU threads.
    """
    global _WHISPER_STABLE_MODEL
    if _WHISPER_STABLE_MODEL is None:
        import stable_whisper

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ct2_local_path = os.path.join(project_root, "models", "tarteel_whisper_ct2_int8")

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
        ct2_compute_type = "int8" if DEVICE == "cpu" else COMPUTE_TYPE
        workers = get_num_workers()
        threads = get_threads_per_worker()

        logger.info(f"Loading {model_target} via faster-whisper on device='{ct2_device}', compute_type='{ct2_compute_type}', workers={workers}, threads={threads}...")
        try:
            _WHISPER_STABLE_MODEL = stable_whisper.load_faster_whisper(
                model_target,
                device=ct2_device,
                compute_type=ct2_compute_type,
                cpu_threads=threads,
                num_workers=workers
            )
            logger.info(f"Successfully loaded faster-whisper model ({model_target}) with {workers} parallel workers.")
        except Exception as e:
            logger.warning(f"Failed loading faster-whisper model ({e}). Retrying with base fallback...")
            _WHISPER_STABLE_MODEL = stable_whisper.load_faster_whisper(
                "base",
                device=ct2_device,
                compute_type=ct2_compute_type,
                cpu_threads=threads,
                num_workers=workers
            )
    return _WHISPER_STABLE_MODEL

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

    for i in range(len(segs)):
        if i == 0:
            segs[i]["start_ms"] = max(ayah_start_ms, segs[i]["start_ms"])
        else:
            if segs[i]["start_ms"] < segs[i - 1]["end_ms"]:
                segs[i]["start_ms"] = segs[i - 1]["end_ms"]
        if segs[i]["end_ms"] <= segs[i]["start_ms"]:
            segs[i]["end_ms"] = segs[i]["start_ms"] + 50.0

    if segs[-1]["end_ms"] > ayah_end_ms:
        segs[-1]["end_ms"] = ayah_end_ms
        if segs[-1]["start_ms"] >= segs[-1]["end_ms"]:
            segs[-1]["start_ms"] = max(ayah_start_ms, segs[-1]["end_ms"] - 50.0)

    result = []
    for i, word in enumerate(expected_words):
        result.append({
            "word_index": i + 1,
            "text_uthmani": word,
            "start_ms": int(round(segs[i]["start_ms"])),
            "end_ms": int(round(segs[i]["end_ms"]))
        })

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
    expect_basmala: bool = True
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

    notify("model_load", 10, "Loading Tarteel Whisper CTranslate2 INT8 model...")
    whisper_model = get_alignment_model()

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
    total_parts = len(parts_meta)
    all_transcribed_words = []
    num_workers = get_num_workers()

    notify("transcribe_start", 20, f"Transcribing audio stream across {num_workers} CPU worker threads...")

    def transcribe_part_task(p):
        p_file = p["part_file"]
        p_offset = p["start_sec"]
        words_out = []
        try:
            segs, _ = whisper_model.transcribe_original(
                p_file,
                language="ar",
                word_timestamps=True,
                condition_on_previous_text=False
            )
            for s in segs:
                if hasattr(s, "words") and s.words:
                    for w in s.words:
                        g_start = round(w.start + p_offset, 3)
                        g_end = round(w.end + p_offset, 3)
                        words_out.append({
                            "word": w.word.strip(),
                            "start": g_start,
                            "end": g_end
                        })
        except Exception as e:
            logger.error(f"Error transcribing part {p_file}: {e}")
        return p["part_index"], words_out

    with ThreadPoolExecutor(max_workers=min(num_workers, total_parts)) as executor:
        part_futures = [executor.submit(transcribe_part_task, p) for p in parts_meta]
        part_results = []
        for fut in as_completed(part_futures):
            part_results.append(fut.result())

    # Sort parts by part_index and merge words
    part_results.sort(key=lambda x: x[0])
    for _, p_words in part_results:
        for w in p_words:
            # Respect user-specified or preamble offset
            if w["end"] <= rec_offset_sec:
                continue
            # Deduplicate any overlap across parts
            if all_transcribed_words and w["start"] < all_transcribed_words[-1]["end"] - 1.5:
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

    for idx, a in enumerate(canonical_ayahs):
        a_num = a["number_in_surah"]
        m_words = ayah_matched_words[a_num]
        exp_words = a["words"]
        canon_text = a["text_uthmani"]

        if m_words:
            raw_s = m_words[0]["start"]
            raw_e = m_words[-1]["end"]
        else:
            raw_s = prev_boundary_sec
            raw_e = prev_boundary_sec + 5.0

        a_start_sec = max(prev_boundary_sec, raw_s - 0.15)
        a_end_sec = max(a_start_sec + 0.5, raw_e + 0.15)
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
        "parts_processed": total_parts,
        "model_used": "tarteel-ai/whisper-base-ar-quran (CTranslate2 INT8 Multi-Core)",
        "preamble": preamble_meta,
        "ayahs": aligned_ayahs_output
    }

    return final_result
