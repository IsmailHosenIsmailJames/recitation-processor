import os
import shutil
import subprocess
import json
import logging
import re
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".3gp", ".flv", ".ts", ".mts", ".wmv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}

def check_ffmpeg_installed() -> bool:
    """Verifies ffmpeg is installed and callable on PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

def is_video_file(file_path: str) -> bool:
    """Checks if a file extension corresponds to a video format."""
    ext = os.path.splitext(file_path)[1].lower()
    return ext in VIDEO_EXTENSIONS

def has_audio_stream(file_path: str) -> bool:
    """Checks whether the media file contains at least one audio stream."""
    if not os.path.exists(file_path):
        return False
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        file_path
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return "audio" in res.stdout.lower()
    except Exception as e:
        logger.warning(f"ffprobe audio stream check failed for {file_path}: {e}")
        return True  # Fallback to let ffmpeg attempt conversion

def get_audio_duration_sec(audio_path: str) -> float:
    """Gets audio duration in seconds using ffprobe."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    duration_str = result.stdout.strip()
    return float(duration_str)

def format_duration(seconds: float) -> str:
    """Formats seconds into HH:MM:SS.ms string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

def normalize_to_16k_wav(input_path: str, output_path: str) -> str:
    """
    Converts any input audio or video file (.mp3, .wav, .m4a, .mp4, .mkv, .webm, .mov, etc.)
    to standard 16 kHz, 16-bit Mono PCM WAV:
    ffmpeg -y -i input.ext -vn -ac 1 -ar 16000 -acodec pcm_s16le normalized_16k.wav
    Discards video frames (-vn) and extracts pristine audio track.
    Eliminates MP3 codec delay and variable-bitrate seeking drift.
    """
    if not check_ffmpeg_installed():
        raise RuntimeError("ffmpeg is required but not found in PATH.")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Check that media has an audio stream
    if not has_audio_stream(input_path):
        raise ValueError("The selected file does not contain any audio stream. Please select an audio or video file with recitation sound.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-acodec", "pcm_s16le",
        output_path
    ]
    logger.info(f"Running audio normalization/extraction: {' '.join(cmd)}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        logger.error(f"FFmpeg error: {result.stderr}")
        raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr}")

    return output_path

def _compute_rms_db_frames(
    wav_path: str,
    frame_ms: int = 50,
    block_sec: int = 60,
) -> Tuple[Any, float, int]:
    """
    Streams a WAV file in bounded-memory chunks and computes a frame-level
    RMS dB envelope at `frame_ms` resolution.

    Returns:
        (rms_db_array, duration_sec, sr)
    """
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(wav_path) as f:
        sr = int(f.samplerate)
        total_frames = len(f)
        duration = total_frames / float(sr) if sr > 0 else 0.0
        frame_len = max(1, int(sr * (frame_ms / 1000.0)))
        frames_per_block = max(frame_len, (int(sr * block_sec) // frame_len) * frame_len)

        db_chunks = []
        while True:
            block = f.read(frames_per_block, dtype="float32", always_2d=False)
            if block is None or len(block) == 0:
                break
            if block.ndim > 1:
                block = block.mean(axis=1)
            usable = (len(block) // frame_len) * frame_len
            if usable == 0:
                continue
            reshaped = block[:usable].reshape(-1, frame_len)
            rms = np.sqrt(np.mean(reshaped * reshaped, axis=1) + 1e-12)
            db_chunks.append(20.0 * np.log10(rms + 1e-9))

        rms_db = np.concatenate(db_chunks) if db_chunks else np.array([], dtype=np.float32)
        return rms_db, duration, sr


def _detect_adaptive_rms_pauses(
    rms_db: Any,
    frame_sec: float,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    min_pause_sec: float = 0.35,
) -> List[Tuple[float, float, float]]:
    """
    Finds pause intervals (start_sec, end_sec, depth_db) using an adaptive local
    dB threshold that works on both studio and reverberant recordings.
    """
    import numpy as np

    if len(rms_db) == 0:
        return []

    i_s = max(0, int(start_sec / frame_sec))
    i_e = len(rms_db) if end_sec is None else min(len(rms_db), int(end_sec / frame_sec))
    if i_e - i_s < 10:
        return []

    win = rms_db[i_s:i_e]
    # Smooth isolated single-frame clicks while preserving brief pauses
    if len(win) >= 3:
        smoothed = np.convolve(win, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    else:
        smoothed = win

    p18 = float(np.percentile(win, 18))
    p50 = float(np.percentile(win, 50))
    p75 = float(np.percentile(win, 75))
    thresh = max(-52.0, min(p18, p50 - 3.5))
    # Ensure threshold sits strictly below normal speech level
    if thresh > p75 - 2.5:
        thresh = p75 - 2.5

    below = smoothed <= thresh
    min_frames = max(2, int(round(min_pause_sec / frame_sec)))

    pauses: List[Tuple[float, float, float]] = []
    run_start: Optional[int] = None
    for idx, is_low in enumerate(below):
        if is_low and run_start is None:
            run_start = idx
        elif not is_low and run_start is not None:
            if idx - run_start >= min_frames:
                ps = (i_s + run_start) * frame_sec
                pe = (i_s + idx) * frame_sec
                depth = max(0.0, p75 - float(np.min(win[run_start:idx])))
                pauses.append((ps, pe, depth))
            run_start = None
    if run_start is not None and (len(below) - run_start) >= min_frames:
        ps = (i_s + run_start) * frame_sec
        pe = (i_s + len(below)) * frame_sec
        depth = max(0.0, p75 - float(np.min(win[run_start:])))
        pauses.append((ps, pe, depth))

    return pauses


def _collect_vad_pauses_in_window(
    wav_path: str,
    win_start: float,
    win_end: float,
    sr: int,
    rms_db: Any,
    frame_sec: float,
    min_pause_sec: float = 0.30,
) -> List[Tuple[float, float, float]]:
    """
    Runs Silero VAD on a short [win_start, win_end] audio slice to identify
    inter-speech pauses (end-of-Ayah stops) and enriches each with RMS drop depth.
    """
    try:
        import numpy as np
        import soundfile as sf
        import torch

        try:
            from backend.pipeline import get_vad_model
        except ImportError:
            from pipeline import get_vad_model

        vad_model, vad_utils = get_vad_model()
        get_speech_timestamps = vad_utils["get_speech_timestamps"]

        start_sample = max(0, int(win_start * sr))
        end_sample = max(start_sample, int(win_end * sr))
        with sf.SoundFile(wav_path) as f:
            f.seek(start_sample)
            audio = f.read(end_sample - start_sample, dtype="float32", always_2d=False)
        if audio is None or len(audio) < sr:
            return []
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sr != 16000:
            # Resample lazily only if non-16kHz wav was passed directly
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            vad_sr = 16000
        else:
            vad_sr = sr

        audio_tensor = torch.from_numpy(audio)
        speech_segs = get_speech_timestamps(
            audio_tensor,
            vad_model,
            sampling_rate=vad_sr,
            threshold=0.5,
            min_silence_duration_ms=250,
            min_speech_duration_ms=250,
            speech_pad_ms=60,
        )
        if len(speech_segs) < 2:
            return []

        i_s = max(0, int(win_start / frame_sec))
        i_e = min(len(rms_db), int(win_end / frame_sec))
        win_rms = rms_db[i_s:i_e] if i_e > i_s else None
        local_p50 = float(np.percentile(win_rms, 50)) if win_rms is not None and len(win_rms) else -18.0
        local_p75 = float(np.percentile(win_rms, 75)) if win_rms is not None and len(win_rms) else -15.0

        gaps: List[Tuple[float, float, float]] = []
        for idx in range(len(speech_segs) - 1):
            g_s = win_start + (speech_segs[idx]["end"] / float(vad_sr))
            g_e = win_start + (speech_segs[idx + 1]["start"] / float(vad_sr))
            if g_e - g_s < min_pause_sec:
                continue
            fi_s = max(0, int(g_s / frame_sec))
            fi_e = min(len(rms_db), max(fi_s + 1, int(g_e / frame_sec)))
            gap_slice = rms_db[fi_s:fi_e] if fi_e > fi_s else None
            if gap_slice is not None and len(gap_slice) > 0:
                gap_mean_db = float(np.mean(gap_slice))
                gap_min_db = float(np.min(gap_slice))
                # Guard against Silero VAD mistaking sustained melodious Madd vowels for pauses
                if gap_mean_db > local_p50 - 2.5:
                    continue
            else:
                gap_min_db = local_p75 - 6.0
            depth = max(0.0, local_p75 - gap_min_db)
            gaps.append((g_s, g_e, depth))
        return gaps
    except Exception as e:
        logger.debug(f"VAD pause window fallback to RMS ({win_start:.1f}s-{win_end:.1f}s): {e}")
        return []


def suggest_split_points_with_silences(
    wav_path: str,
    target_part_duration_min: Optional[float] = None,
    num_parts: Optional[int] = None
) -> Tuple[List[float], int]:
    """
    Analyzes audio using an adaptive local RMS envelope and Silero VAD window
    validation to propose split points cleanly inside genuine end-of-Ayah pauses.

    Returns:
        (suggested_split_points_sec, total_silences_found)
    """
    frame_ms = 50
    frame_sec = frame_ms / 1000.0
    try:
        rms_db, duration, sr = _compute_rms_db_frames(wav_path, frame_ms=frame_ms)
    except Exception as e:
        logger.warning(f"RMS frame scan failed ({e}), falling back to duration-only check.")
        rms_db, duration, sr = None, get_audio_duration_sec(wav_path), 16000

    if duration <= 120.0:  # Audio <= 2 mins, no splitting needed
        return [], 0

    # Determine target interval in seconds
    if num_parts is not None and num_parts > 1:
        interval_sec = duration / float(num_parts)
    elif target_part_duration_min is not None and target_part_duration_min > 0:
        interval_sec = float(target_part_duration_min) * 60.0
    else:
        # Default smart intervals based on duration
        if duration > 3600:       # > 1 hour: target ~10 min parts
            interval_sec = 10.0 * 60.0
        elif duration > 1200:     # > 20 mins: target ~8 min parts
            interval_sec = 8.0 * 60.0
        elif duration > 300:      # > 5 mins: target ~4 min parts
            interval_sec = 4.0 * 60.0
        else:
            interval_sec = duration / 2.0

    # Count adaptive global silences across the full file in local chunks
    global_pauses: List[Tuple[float, float, float]] = []
    if rms_db is not None and len(rms_db) > 0:
        chunk_sec = 120.0
        cur = 0.0
        while cur < duration:
            nxt = min(duration, cur + chunk_sec)
            global_pauses.extend(
                _detect_adaptive_rms_pauses(
                    rms_db, frame_sec, start_sec=cur, end_sec=nxt, min_pause_sec=0.40
                )
            )
            cur = nxt

    def pick_best_pause_in_window(win_s: float, win_e: float, target: float) -> Optional[float]:
        candidates: List[Tuple[float, float, float]] = []
        if rms_db is not None and len(rms_db) > 0:
            vad_pauses = _collect_vad_pauses_in_window(
                wav_path, win_s, win_e, sr, rms_db, frame_sec, min_pause_sec=0.30
            )
            rms_pauses = _detect_adaptive_rms_pauses(
                rms_db, frame_sec, start_sec=win_s, end_sec=win_e, min_pause_sec=0.40
            )
            candidates = list(vad_pauses)
            # Keep RMS pauses that do not already overlap a VAD pause
            for rs, re_, rdepth in rms_pauses:
                overlaps = any(not (re_ < vs or rs > ve) for vs, ve, _ in vad_pauses)
                if not overlaps:
                    candidates.append((rs, re_, rdepth))
        if not candidates:
            return None

        best_split = None
        best_score = -1e9
        for ps, pe, depth in candidates:
            dur_p = pe - ps
            if dur_p < 0.30:
                continue
            split_t = ps + min(0.35, dur_p * 0.5)
            waqf_bonus = 15.0 if dur_p >= 0.75 else 0.0
            score = (
                min(dur_p, 2.5) * 25.0
                + waqf_bonus
                + min(depth, 20.0) * 1.2
                - abs(split_t - target) * 0.25
            )
            if score > best_score:
                best_score = score
                best_split = split_t
        return best_split

    splits: List[float] = []
    target_time = interval_sec
    min_tail_sec = max(60.0, min(90.0, interval_sec * 0.25))

    while target_time < (duration - min_tail_sec):
        search_r = min(90.0, interval_sec * 0.45) if interval_sec < 240.0 else 90.0
        win_s = max(5.0, target_time - search_r)
        win_e = min(duration - 5.0, target_time + search_r)
        best = pick_best_pause_in_window(win_s, win_e, target_time)

        if best is None:
            wider_r = min(135.0, interval_sec * 0.65)
            w_s = max(5.0, target_time - wider_r)
            w_e = min(duration - 5.0, target_time + wider_r)
            best = pick_best_pause_in_window(w_s, w_e, target_time)

        if best is not None:
            splits.append(round(best, 2))
            target_time = best + interval_sec
        else:
            splits.append(round(target_time, 2))
            target_time += interval_sec

    # Deduplicate and ensure boundaries are well-spaced
    final_splits: List[float] = []
    for s in sorted(set(splits)):
        if 30.0 < s < (duration - 60.0):
            if not final_splits or (s - final_splits[-1] >= 60.0):
                final_splits.append(s)

    return final_splits, len(global_pauses)


def suggest_split_points(
    wav_path: str,
    target_part_duration_min: Optional[float] = None,
    num_parts: Optional[int] = None
) -> List[float]:
    """
    Analyzes audio for silence regions and suggests split points at natural pauses.
    Supports either target_part_duration_min (e.g. 5.0, 10.0, 15.0) or num_parts (e.g. 4, 8, 12).
    """
    splits, _ = suggest_split_points_with_silences(
        wav_path,
        target_part_duration_min=target_part_duration_min,
        num_parts=num_parts,
    )
    return splits

def slice_audio_into_parts(
    normalized_wav_path: str,
    split_points_sec: List[float],
    output_dir: str
) -> List[Dict[str, Any]]:
    """
    Given a list of split points [t1, t2, ...] in seconds, slices normalized_wav_path
    into parts:
      Part 1: 0 -> t1
      Part 2: t1 -> t2
      ...
      Part N: t_{n-1} -> total_duration
    Returns list of part metadata:
      [{
         "part_index": 1,
         "part_file": path,
         "start_sec": float,
         "end_sec": float,
         "duration_sec": float,
         "part_global_offset_ms": int
      }]
    """
    total_duration = get_audio_duration_sec(normalized_wav_path)
    os.makedirs(output_dir, exist_ok=True)

    # Filter and sort split points
    valid_splits = sorted([s for s in split_points_sec if 0.0 < s < total_duration])
    boundary_points = [0.0] + valid_splits + [total_duration]

    parts = []
    for idx in range(len(boundary_points) - 1):
        p_start = boundary_points[idx]
        p_end = boundary_points[idx + 1]
        p_dur = p_end - p_start
        p_num = idx + 1
        part_wav = os.path.join(output_dir, f"part_{p_num:03d}.wav")

        # Slice with ffmpeg copy or pcm_s16le
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", str(p_start),
            "-t", str(p_dur),
            "-i", normalized_wav_path,
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            part_wav
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed slicing part {p_num}: {res.stderr}")

        parts.append({
            "part_index": p_num,
            "part_file": part_wav,
            "start_sec": p_start,
            "end_sec": p_end,
            "duration_sec": p_dur,
            "part_global_offset_ms": int(round(p_start * 1000))
        })

    return parts

def create_preview_slice(wav_path: str, start_sec: float, duration_sec: float, out_path: str) -> str:
    """Creates a short preview slice of audio."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(max(0.0, start_sec)),
        "-t", str(duration_sec),
        "-i", wav_path,
        "-acodec", "pcm_s16le",
        out_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_path
