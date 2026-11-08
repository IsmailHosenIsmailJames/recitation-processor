import os
import math
import logging
import subprocess
import numpy as np
import soundfile as sf
import torch
from typing import List, Dict, Any, Tuple, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from rapidfuzz import fuzz

from backend.device import DEVICE, TORCH_DTYPE, COMPUTE_TYPE, NUM_WORKERS, CPU_THREADS_PER_WORKER
from backend.quran_data import normalize_arabic, get_surah_data
from backend.audio_utils import get_audio_duration_sec

logger = logging.getLogger(__name__)

# Global singletons for loaded models to avoid re-allocating memory
_VAD_MODEL = None
_VAD_UTILS = None
_WHISPER_STABLE_MODEL = None

def get_vad_model():
    """Lazy-loads Silero VAD model."""
    global _VAD_MODEL, _VAD_UTILS
    if _VAD_MODEL is None:
        logger.info("Loading Silero VAD model...")
        try:
            # Try official silero_vad package first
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

        # Check if converted CTranslate2 INT8 model is available, or convert it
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

        logger.info(f"Loading {model_target} via faster-whisper on device='{ct2_device}', compute_type='{ct2_compute_type}', workers={NUM_WORKERS}, threads={CPU_THREADS_PER_WORKER}...")
        try:
            _WHISPER_STABLE_MODEL = stable_whisper.load_faster_whisper(
                model_target,
                device=ct2_device,
                compute_type=ct2_compute_type,
                cpu_threads=CPU_THREADS_PER_WORKER,
                num_workers=NUM_WORKERS
            )
            logger.info(f"Successfully loaded faster-whisper model ({model_target}) with {NUM_WORKERS} parallel workers.")
        except Exception as e:
            logger.warning(f"Failed loading faster-whisper model ({e}). Retrying with base fallback...")
            _WHISPER_STABLE_MODEL = stable_whisper.load_faster_whisper(
                "base",
                device=ct2_device,
                compute_type=ct2_compute_type,
                cpu_threads=CPU_THREADS_PER_WORKER,
                num_workers=NUM_WORKERS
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
    Returns:
        float: trimmed duration in seconds (relative to start of audio_np)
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

    # Scan backwards from the end to find the first frame exceeding threshold_db
    last_active_idx = total_frames - 1
    for idx in range(total_frames - 1, -1, -1):
        if rms_values[idx] >= threshold_db:
            last_active_idx = idx
            break

    # Add a 100ms cushion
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
    The canonical Quran text is sacred and MUST match the exact Uthmani word list
    (expected_words = canonical_uthmani_text.split()) 100%:
      - If len(detected) > len(expected): iteratively merge the two adjacent word segments
        that have the smallest time gap between them until counts match.
      - If len(detected) < len(expected): iteratively split the longest duration word segment
        into two equal halves until counts match.
      - If detected is empty: uniformly partition [ayah_start_ms, ayah_end_ms] across expected words.
      - Zip reconciled [start_ms, end_ms] with expected_words so every single canonical word
        has a guaranteed, gap-normalized start and end timestamp.
    """
    num_expected = len(expected_words)
    if num_expected == 0:
        return []

    # If no detected segments or invalid bounds, uniformly distribute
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

    # Make working copy of segments with float start and end in ms
    segs = [{"start_ms": float(s["start_ms"]), "end_ms": float(s["end_ms"])} for s in detected_segments]

    # 1. If len(segs) > num_expected: iteratively merge adjacent segments with smallest gap
    while len(segs) > num_expected:
        min_gap = float("inf")
        merge_idx = 0
        for i in range(len(segs) - 1):
            gap = segs[i + 1]["start_ms"] - segs[i]["end_ms"]
            # prioritize overlapping or minimal gap
            if gap < min_gap:
                min_gap = gap
                merge_idx = i

        # Merge merge_idx and merge_idx + 1
        merged_seg = {
            "start_ms": segs[merge_idx]["start_ms"],
            "end_ms": max(segs[merge_idx]["end_ms"], segs[merge_idx + 1]["end_ms"])
        }
        segs = segs[:merge_idx] + [merged_seg] + segs[merge_idx + 2 :]

    # 2. If len(segs) < num_expected: iteratively split the longest segment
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

    # Ensure monotonic continuity without negative gaps or out of bounds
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

    # 3. Zip with canonical expected words
    result = []
    for i, word in enumerate(expected_words):
        result.append({
            "word_index": i + 1,
            "text_uthmani": word,
            "start_ms": int(round(segs[i]["start_ms"])),
            "end_ms": int(round(segs[i]["end_ms"]))
        })

    return result

def detect_preambles_and_split(words: list) -> Tuple[Optional[str], Optional[float], Optional[int]]:
    """
    Given a list of word objects from stable-ts (with .word, .start, .end in seconds relative to chunk),
    checks if a preamble (Isti'adha or Basmala) is present and where it ends.
    Returns:
      (preamble_type, split_time_sec, end_word_index)
    """
    if not words:
        return None, None, None

    norm_words = [normalize_arabic(w.word) for w in words]

    # 1. Isti'adha check: look for 'الرجيم' / 'رجيم' preceded by refuge/shaitan tokens
    for i, w in enumerate(norm_words):
        if w in ["الرجيم", "رجيم", "الرجم"] and i >= 1:
            prefix = " ".join(norm_words[:i + 1])
            if any(k in prefix for k in ["اعوذ", "اوز", "استعيذ", "نعوذ", "اعود", "اود", "شيطان", "شيطن"]):
                split_time = words[i].end
                if i + 1 < len(words):
                    split_time = (words[i].end + words[i + 1].start) / 2.0
                return "istiadha", split_time, i

    # Fallback for Isti'adha if 'الرجيم' was slightly mispronounced
    if len(norm_words) >= 3:
        for i in range(2, min(7, len(norm_words))):
            prefix = " ".join(norm_words[:i + 1])
            if any(k in prefix for k in ["اعوذ", "اوز", "استعيذ", "اعود"]) and fuzz.ratio("اعوذ بالله من الشيطان الرجيم", prefix) >= 60:
                split_time = words[i].end
                if i + 1 < len(words):
                    split_time = (words[i].end + words[i + 1].start) / 2.0
                return "istiadha", split_time, i

    # 2. Basmala check: look for 'الرحيم' / 'رحيم' preceded by 'بسم' and 'الرحمن'
    for i, w in enumerate(norm_words):
        if w in ["الرحيم", "رحيم"] and i >= 2:
            prefix = " ".join(norm_words[:i + 1])
            if any(k in prefix for k in ["بسم", "باسم"]) and any(k in prefix for k in ["رحمن", "الرحمن"]):
                split_time = words[i].end
                if i + 1 < len(words):
                    split_time = (words[i].end + words[i + 1].start) / 2.0
                return "basmala", split_time, i

    # Fallback for Basmala
    if len(norm_words) >= 3:
        for i in range(2, min(6, len(norm_words))):
            prefix = " ".join(norm_words[:i + 1])
            if any(k in prefix for k in ["بسم", "باسم"]) and fuzz.ratio("بسم الله الرحمن الرحيم", prefix) >= 70:
                split_time = words[i].end
                if i + 1 < len(words):
                    split_time = (words[i].end + words[i + 1].start) / 2.0
                return "basmala", split_time, i

    return None, None, None

def is_standalone_istiadha(text: str) -> bool:
    """
    Fuzzy and phonetic check for Isti'adha (أعوذ بالله من الشيطان الرجيم).
    Requires at least one refuge keyword OR shaitan keyword to avoid false positives.
    """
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
    """
    Checks if text is Basmala (بسم الله الرحمن الرحيم).
    """
    norm = normalize_arabic(text)
    has_bism = any(w in norm for w in ["بسم", "باسم", "بسمالله"])
    has_allah = any(w in norm for w in ["بالله", "بلله", "الله"])
    has_rah = any(w in norm for w in ["الرحمن", "الرحيم", "رحمن", "رحيم"])
    if (has_bism and has_allah and has_rah) or ("بسم الله" in norm and ("الرحمن" in norm or "الرحيم" in norm)):
        return True
    return fuzz.ratio("بسم الله الرحمن الرحيم", norm) >= 70

def find_subchunk_ayah_split(words: list, canonical_norm: str, expected_words: list) -> Optional[float]:
    """
    Checks if a chunk contains the complete current Ayah followed by words belonging to the next Ayah.
    Returns split_time in seconds relative to chunk start if found, else None.
    """
    if not words or not expected_words or len(words) <= len(expected_words):
        return None
    last_exp_norm = normalize_arabic(expected_words[-1])
    norm_words = [normalize_arabic(w.word) for w in words]
    for i in range(len(expected_words) - 1, len(words) - 1):
        if norm_words[i] == last_exp_norm:
            prefix_norm = " ".join(norm_words[:i + 1])
            if fuzz.ratio(canonical_norm, prefix_norm) >= 60:
                split_time = words[i].end
                if i + 1 < len(words):
                    split_time = (words[i].end + words[i + 1].start) / 2.0
                return split_time
    return None

def is_preamble(text: str) -> Optional[str]:
    """Legacy helper maintained for compatibility."""
    if is_standalone_istiadha(text):
        return "istiadha"
    if is_standalone_basmala(text):
        return "basmala"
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
    expect_basmala: bool = True
) -> Dict[str, Any]:
    """
    Executes the 4-Stage AI Pipeline:
      Stage 1: Audio Normalization & Part Slicing (pre-done in parts_meta)
      Stage 2: Silero VAD speech chunking (2s to 25s)
      Stage 3: Ayah Identification & Constraint Propagation via Tarteel Whisper
      Stage 4: Word-by-Word Forced Alignment & Word-Count Reconciliation via stable-ts
    Supports partial recitations (e.g., Ayahs 250 to 260 of Surah 2).
    """
    def notify(stage: str, percent: int, msg: str, extra: Dict[str, Any] = None):
        if progress_callback:
            payload = {"stage": stage, "percent": percent, "message": msg}
            if extra:
                payload.update(extra)
            progress_callback(payload)
        logger.info(f"[{percent}%] ({stage}): {msg}")

    # Load Surah canonical Uthmani data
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
    notify("vad", 10, "Loading Silero VAD model...")
    vad_model, vad_utils = get_vad_model()
    get_speech_timestamps = vad_utils["get_speech_timestamps"]

    notify("model_load", 15, "Loading Tarteel Whisper + Stable-TS alignment model...")
    whisper_model = get_alignment_model()

    aligned_ayahs_output = []
    current_ayah_idx = 0  # 0-indexed in canonical_ayahs

    preamble_meta = {
        "has_istiadha": False,
        "istiadha": None,
        "has_basmala": False,
        "basmala": None
    }

    total_parts = len(parts_meta)

    for part_idx, part in enumerate(parts_meta):
        part_num = part["part_index"]
        part_file = part["part_file"]
        part_offset_sec = part["start_sec"]
        part_global_offset_ms = part["part_global_offset_ms"]

        part_progress_base = 20 + int((part_idx / total_parts) * 70)
        notify(
            "part_start",
            part_progress_base,
            f"Processing Part {part_num}/{total_parts} (Offset: {part_offset_sec:.1f}s)",
            {"part_index": part_num, "total_parts": total_parts}
        )

        # Read part audio via soundfile
        audio_np, sr = sf.read(part_file, dtype="float32")
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)

        # Stage 2: Silero VAD Chunking
        audio_tensor = torch.from_numpy(audio_np)
        speech_timestamps = get_speech_timestamps(
            audio_tensor,
            vad_model,
            sampling_rate=16000,
            threshold=0.5,
            min_silence_duration_ms=450,
            speech_pad_ms=100
        )

        # Convert sample indexes to seconds
        chunks_sec = []
        for st in speech_timestamps:
            c_start = st["start"] / 16000.0
            c_end = st["end"] / 16000.0
            if (c_end - c_start) >= 0.5:
                chunks_sec.append({"start_sec": c_start, "end_sec": c_end})

        if not chunks_sec:
            # Fallback if VAD found no distinct chunks: treat entire part as one chunk
            chunks_sec.append({"start_sec": 0.0, "end_sec": float(len(audio_np) / 16000.0)})

        logger.info(f"Part {part_num}: Silero VAD identified {len(chunks_sec)} speech chunks.")

        # Stage 3: Parallel Pre-Transcription of Speech Chunks
        total_chunks = len(chunks_sec)
        chunk_cache = {}

        notify(
            "chunk_transcribe",
            part_progress_base + 2,
            f"Transcribing {total_chunks} speech chunks in parallel across {NUM_WORKERS} workers...",
            {"total_chunks": total_chunks}
        )

        def transcribe_single_chunk(idx_and_ch):
            idx, ch_data = idx_and_ch
            dur = ch_data["end_sec"] - ch_data["start_sec"]
            if dur < 0.2:
                return idx, "", []
            c_audio = audio_np[int(ch_data["start_sec"] * 16000) : int(ch_data["end_sec"] * 16000)]
            try:
                res = whisper_model.transcribe(c_audio, language="ar", vad=False)
                c_text = res.text.strip()
                c_words = list(res.all_words()) if hasattr(res, "all_words") else []
                return idx, c_text, c_words
            except Exception as e:
                logger.warning(f"Whisper transcribe error on chunk {idx}: {e}")
                return idx, "", []

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
            transcribe_futures = [
                executor.submit(transcribe_single_chunk, (i, ch))
                for i, ch in enumerate(chunks_sec)
            ]
            completed_count = 0
            for fut in as_completed(transcribe_futures):
                idx, c_text, c_words = fut.result()
                chunk_cache[idx] = (c_text, c_words)
                completed_count += 1
                if completed_count % max(1, total_chunks // 4) == 0 or completed_count == total_chunks:
                    pct = part_progress_base + 2 + int((completed_count / total_chunks) * 20)
                    notify(
                        "chunk_transcribe",
                        pct,
                        f"Parallel transcription: {completed_count}/{total_chunks} speech chunks processed",
                        {"completed_chunks": completed_count, "total_chunks": total_chunks}
                    )

        # Stage 3b: Ayah Identification & Constraint Propagation
        ayah_tasks_for_part = []
        chunk_idx = 0
        while chunk_idx < len(chunks_sec) and current_ayah_idx < total_ayahs:
            canonical_ayah = canonical_ayahs[current_ayah_idx]
            ayah_num = canonical_ayah["number_in_surah"]
            canonical_text = canonical_ayah["text_uthmani"]
            canonical_norm = canonical_ayah["normalized_text"]
            expected_words = canonical_ayah["words"]

            # Handle user-specified recitation start offset for Part 1
            if recitation_start_sec is not None and part_num == 1:
                ch_cur = chunks_sec[chunk_idx]
                if ch_cur["end_sec"] <= recitation_start_sec:
                    chunk_idx += 1
                    continue
                elif ch_cur["start_sec"] < recitation_start_sec < ch_cur["end_sec"]:
                    ch_cur["start_sec"] = recitation_start_sec

            accumulated_chunks = []
            accumulated_transcription = ""

            # Mid-Ayah Waqf handling: accumulate chunks until canonical Ayah match is found
            while chunk_idx < len(chunks_sec):
                ch = chunks_sec[chunk_idx]
                chunk_dur = ch["end_sec"] - ch["start_sec"]
                if chunk_dur < 0.2:
                    chunk_idx += 1
                    continue

                if chunk_idx in chunk_cache:
                    chunk_text, words = chunk_cache[chunk_idx]
                else:
                    chunk_audio = audio_np[int(ch["start_sec"] * 16000) : int(ch["end_sec"] * 16000)]
                    try:
                        res = whisper_model.transcribe(chunk_audio, language="ar", vad=False)
                        chunk_text = res.text.strip()
                        words = list(res.all_words()) if hasattr(res, "all_words") else []
                    except Exception as e:
                        logger.warning(f"Whisper transcribe error on chunk {chunk_idx}: {e}")
                        chunk_text = ""
                        words = []

                # Preamble detection (Isti'adha / Basmala)
                # Evaluated primarily at the start of recitation (current_ayah_idx == 0)
                if current_ayah_idx == 0:
                    p_type, split_time, end_idx = detect_preambles_and_split(words)
                    if not p_type:
                        if is_standalone_istiadha(chunk_text):
                            p_type = "istiadha"
                            split_time = ch["end_sec"] - ch["start_sec"]
                            end_idx = len(words) - 1 if words else 0
                        elif is_standalone_basmala(chunk_text):
                            p_type = "basmala"
                            split_time = ch["end_sec"] - ch["start_sec"]
                            end_idx = len(words) - 1 if words else 0

                    if p_type == "istiadha" and expect_istiadha:
                        is_standalone = (end_idx is None or end_idx >= len(words) - 1)
                        ist_start = int(round((part_offset_sec + ch["start_sec"]) * 1000))
                        if is_standalone:
                            ist_end = int(round((part_offset_sec + ch["end_sec"]) * 1000))
                            preamble_meta["has_istiadha"] = True
                            preamble_meta["istiadha"] = {
                                "text": "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَانِ ٱلرَّجِيمِ",
                                "start_ms": ist_start,
                                "end_ms": ist_end,
                                "duration_ms": max(100, ist_end - ist_start)
                            }
                            logger.info(f"Detected standalone Isti'adha: [{ist_start}ms - {ist_end}ms]")
                            chunk_idx += 1
                            continue
                        else:
                            ist_end = int(round((part_offset_sec + ch["start_sec"] + split_time) * 1000))
                            preamble_meta["has_istiadha"] = True
                            preamble_meta["istiadha"] = {
                                "text": "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَانِ ٱلرَّجِيمِ",
                                "start_ms": ist_start,
                                "end_ms": ist_end,
                                "duration_ms": max(100, ist_end - ist_start)
                            }
                            logger.info(f"Detected subchunk Isti'adha: [{ist_start}ms - {ist_end}ms]; slicing remainder at +{split_time:.2f}s")
                            ch["start_sec"] += split_time
                            if chunk_idx in chunk_cache:
                                del chunk_cache[chunk_idx]
                            continue

                    # Basmala is treated as an unnumbered preamble if:
                    # 1. expect_basmala is True
                    # 2. AND (surah_number > 1 or start_a > 1) - because in Surah 1 Ayah 1, Basmala IS Ayah 1!
                    is_basmala_preamble_context = (surah_number > 1 or start_a > 1)
                    if p_type == "basmala" and is_basmala_preamble_context and expect_basmala:
                        is_standalone = (end_idx is None or end_idx >= len(words) - 1)
                        bas_start = int(round((part_offset_sec + ch["start_sec"]) * 1000))
                        if is_standalone:
                            bas_end = int(round((part_offset_sec + ch["end_sec"]) * 1000))
                            preamble_meta["has_basmala"] = True
                            preamble_meta["basmala"] = {
                                "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
                                "start_ms": bas_start,
                                "end_ms": bas_end,
                                "duration_ms": max(100, bas_end - bas_start)
                            }
                            logger.info(f"Detected standalone Basmala preamble: [{bas_start}ms - {bas_end}ms]")
                            chunk_idx += 1
                            continue
                        else:
                            bas_end = int(round((part_offset_sec + ch["start_sec"] + split_time) * 1000))
                            preamble_meta["has_basmala"] = True
                            preamble_meta["basmala"] = {
                                "text": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
                                "start_ms": bas_start,
                                "end_ms": bas_end,
                                "duration_ms": max(100, bas_end - bas_start)
                            }
                            logger.info(f"Detected subchunk Basmala preamble; slicing remainder at +{split_time:.2f}s")
                            ch["start_sec"] += split_time
                            if chunk_idx in chunk_cache:
                                del chunk_cache[chunk_idx]
                            continue

                # Check if current chunk contains current Ayah and extends into next Ayah
                if not accumulated_chunks:
                    ayah_split_sec = find_subchunk_ayah_split(words, canonical_norm, expected_words)
                    if ayah_split_sec:
                        logger.info(f"Ayah {ayah_num} completed inside chunk at +{ayah_split_sec:.2f}s; slicing remainder for next Ayah")
                        accumulated_chunks.append({
                            "start_sec": ch["start_sec"],
                            "end_sec": ch["start_sec"] + ayah_split_sec
                        })
                        accumulated_transcription = " ".join([w.word for w in words if w.end <= ayah_split_sec])
                        ch["start_sec"] += ayah_split_sec
                        if chunk_idx in chunk_cache:
                            del chunk_cache[chunk_idx]
                        # Leave chunk_idx at current index so the remainder is processed next
                        break

                # Lookahead guard: if this chunk matches the NEXT Ayah better, stop accumulating for the current Ayah
                if accumulated_chunks and (current_ayah_idx + 1) < total_ayahs:
                    next_canon_norm = canonical_ayahs[current_ayah_idx + 1]["normalized_text"]
                    chunk_norm = normalize_arabic(chunk_text)
                    next_sim = max(fuzz.ratio(next_canon_norm, chunk_norm), fuzz.partial_ratio(next_canon_norm, chunk_norm))
                    curr_sim = max(fuzz.ratio(canonical_norm, chunk_norm), fuzz.partial_ratio(canonical_norm, chunk_norm))
                    if next_sim >= 60 and next_sim > curr_sim:
                        logger.info(f"Chunk {chunk_idx} matches next Ayah {ayah_num + 1} ({next_sim}% > {curr_sim}%); ending accumulation for Ayah {ayah_num}")
                        break

                accumulated_chunks.append(ch)
                accumulated_transcription += " " + chunk_text
                accum_norm = normalize_arabic(accumulated_transcription)

                # Similarity comparison
                sim = fuzz.ratio(canonical_norm, accum_norm)
                partial_sim = fuzz.partial_ratio(canonical_norm, accum_norm)
                length_ratio = len(accum_norm) / max(1, len(canonical_norm))

                # Length guard: if accumulated text is already significantly longer than expected Ayah, stop accumulating
                if len(accumulated_chunks) >= 1 and length_ratio >= 1.6:
                    logger.info(f"Ayah {ayah_num} reached text length limit (ratio {length_ratio:.2f}); ending accumulation")
                    chunk_idx += 1
                    break

                # Check if we covered the ayah:
                # 1. High full similarity >= 65%
                # 2. Length ratio close (>= 0.85) with decent partial similarity
                # 3. Or last word of canonical matches end of accumulated transcription
                last_expected_norm = normalize_arabic(expected_words[-1]) if expected_words else ""
                end_match = last_expected_norm in accum_norm.split()[-2:] if last_expected_norm else False

                is_complete = (
                    sim >= 65 or
                    (length_ratio >= 0.85 and partial_sim >= 70) or
                    (length_ratio >= 0.70 and end_match)
                )

                chunk_idx += 1

                # If complete or if this is the last chunk in the part, stop accumulating
                if is_complete or chunk_idx >= len(chunks_sec):
                    break

            if not accumulated_chunks:
                break

            first_c = accumulated_chunks[0]
            last_c = accumulated_chunks[-1]

            ayah_local_start_sec = first_c["start_sec"]
            ayah_local_end_sec = last_c["end_sec"]

            # Compute global boundaries
            ayah_start_ms = int(round((part_offset_sec + ayah_local_start_sec) * 1000))
            ayah_end_ms = int(round((part_offset_sec + ayah_local_end_sec) * 1000))

            ayah_tasks_for_part.append({
                "ayah_number": ayah_num,
                "canonical_text": canonical_text,
                "expected_words": expected_words,
                "local_start_sec": ayah_local_start_sec,
                "local_end_sec": ayah_local_end_sec,
                "ayah_start_ms": ayah_start_ms,
                "ayah_end_ms": ayah_end_ms,
                "audio_slice": audio_np[int(ayah_local_start_sec * 16000) : int(ayah_local_end_sec * 16000)]
            })

            current_ayah_idx += 1

        # Stage 4: Parallel Word-by-Word Forced Alignment & Reconciliation
        total_ayahs_in_part = len(ayah_tasks_for_part)
        notify(
            "alignment_start",
            part_progress_base + 25,
            f"Running parallel word forced alignment for {total_ayahs_in_part} Ayahs across {NUM_WORKERS} workers...",
            {"ayah_count": total_ayahs_in_part}
        )

        def align_single_ayah(task):
            a_num = task["ayah_number"]
            a_audio = task["audio_slice"]
            a_start_ms = task["ayah_start_ms"]
            a_end_ms = task["ayah_end_ms"]
            local_dur = task["local_end_sec"] - task["local_start_sec"]

            # Reverb / Room decay end-trim using RMS energy threshold
            trimmed_dur_sec = trim_trailing_silence_rms(a_audio, sr=16000, threshold_db=-38.0)
            if trimmed_dur_sec < local_dur and trimmed_dur_sec >= 0.5:
                a_end_ms = a_start_ms + int(round(trimmed_dur_sec * 1000))
                a_audio = a_audio[: int(trimmed_dur_sec * 16000)]

            a_dur_ms = max(100, a_end_ms - a_start_ms)

            detected_word_segments = []
            try:
                aligned_res = whisper_model.align(a_audio, task["canonical_text"], language="ar")
                if hasattr(aligned_res, "all_words"):
                    for w in aligned_res.all_words():
                        detected_word_segments.append({
                            "text": w.word,
                            "start_ms": a_start_ms + int(round(w.start * 1000)),
                            "end_ms": a_start_ms + int(round(w.end * 1000))
                        })
            except Exception as e:
                logger.warning(f"Stable-ts align failed on Ayah {a_num}: {e}")

            # Reconcile word segments: 100% guarantee canonical Uthmani word count match
            reconciled_words = reconcile_word_segments(
                detected_segments=detected_word_segments,
                expected_words=task["expected_words"],
                ayah_start_ms=a_start_ms,
                ayah_end_ms=a_end_ms
            )

            return {
                "ayah_number": a_num,
                "text_uthmani": task["canonical_text"],
                "start_ms": a_start_ms,
                "end_ms": a_end_ms,
                "duration_ms": a_dur_ms,
                "word_count": len(reconciled_words),
                "words": reconciled_words
            }

        part_aligned_ayahs = []
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
            align_futures = {executor.submit(align_single_ayah, task): task["ayah_number"] for task in ayah_tasks_for_part}
            aligned_count = 0
            for fut in as_completed(align_futures):
                res = fut.result()
                part_aligned_ayahs.append(res)
                aligned_count += 1
                pct = part_progress_base + 25 + int((aligned_count / max(1, total_ayahs_in_part)) * 43)
                notify(
                    "ayah_aligned",
                    min(95, pct),
                    f"Aligned Ayah {res['ayah_number']}/{total_ayahs} ({res['word_count']} words)",
                    {"current_ayah": res["ayah_number"], "total_ayahs": total_ayahs}
                )

        # Sort by ayah_number to preserve exact Quranic order
        part_aligned_ayahs.sort(key=lambda x: x["ayah_number"])
        aligned_ayahs_output.extend(part_aligned_ayahs)

    # Final wrap-up
    notify("complete", 100, "Alignment complete! Ready for karaoke preview and export.")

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
