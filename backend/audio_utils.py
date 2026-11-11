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

def suggest_split_points(
    wav_path: str,
    target_part_duration_min: Optional[float] = None,
    num_parts: Optional[int] = None
) -> List[float]:
    """
    Analyzes audio for silence regions and suggests split points at natural pauses.
    Supports either target_part_duration_min (e.g. 5.0, 10.0, 15.0) or num_parts (e.g. 4, 8, 12).
    Uses ffmpeg silencedetect filter.
    """
    duration = get_audio_duration_sec(wav_path)
    if duration <= 120.0:  # Audio <= 2 mins, no splitting needed
        return []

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

    # Run ffmpeg silencedetect to find all pauses > 0.5s
    cmd = [
        "ffmpeg",
        "-i", wav_path,
        "-af", "silencedetect=noise=-28dB:d=0.5",
        "-f", "null",
        "-"
    ]
    res = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    stderr_output = res.stderr

    # Parse silence_start: X.X, silence_end: Y.Y
    silence_starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", stderr_output)]
    silence_ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", stderr_output)]

    # Pair them into silence midpoint intervals
    silence_points = []
    for s, e in zip(silence_starts, silence_ends):
        if e > s:
            silence_points.append((s + e) / 2.0)
        else:
            silence_points.append(s)

    # For each interval multiple, find the closest silence point
    splits = []
    target_time = interval_sec
    min_tail_sec = max(90.0, interval_sec * 0.4)

    while target_time < (duration - min_tail_sec):
        # Search candidate silences within [target_time - 90s, target_time + 90s]
        candidates = [p for p in silence_points if abs(p - target_time) <= 90.0]
        if candidates:
            best = min(candidates, key=lambda x: abs(x - target_time))
            splits.append(round(best, 2))
            target_time = best + interval_sec
        else:
            wider = [p for p in silence_points if abs(p - target_time) <= 180.0]
            if wider:
                best = min(wider, key=lambda x: abs(x - target_time))
                splits.append(round(best, 2))
                target_time = best + interval_sec
            else:
                splits.append(round(target_time, 2))
                target_time += interval_sec

    # Deduplicate and ensure boundaries are well-spaced
    final_splits = []
    for s in sorted(list(set(splits))):
        if s > 30.0 and s < (duration - 60.0):
            if not final_splits or (s - final_splits[-1] >= 60.0):
                final_splits.append(s)

    return final_splits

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
