#!/usr/bin/env python3
"""
Auto-detect Surah(s), Ayah range(s), and Jumu'ah/Salat cut segments from any audio/video
file, then run forced alignment to produce exact Ayah & word-level timestamps JSON.

Usage:
    python scripts/auto_align.py "/path/to/recitation.webm"
    python scripts/auto_align.py "/path/to/jumuah.mp4" --detect-only
    python scripts/auto_align.py "/path/to/audio.mp3" --output outputs/custom.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.audio_utils import normalize_to_16k_wav, slice_audio_into_parts, suggest_split_points
from backend.auto_detect import detect_recitation_segments
from backend.device import get_default_model_choice
from backend.pipeline import run_alignment_pipeline, run_multi_segment_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("auto_align")


def _slugify_stem(path_str: str) -> str:
    stem = Path(path_str).stem
    cleaned = re.sub(r"[^\w\-]+", "_", stem).strip("_")
    return cleaned[:48] or "recitation"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-detect Quran Surah/Ayah ranges (single or Jumu'ah multi-segment) and generate exact timestamps."
    )
    parser.add_argument("input_media", help="Path to input audio or video file")
    parser.add_argument(
        "--model",
        default=get_default_model_choice(),
        choices=["tarteel-base", "tarteel-large-v3"],
        help="Whisper alignment model (default: hardware recommendation)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output JSON path (defaults to outputs/auto_<surah_or_slug>_timestamps.json)",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Only detect Surah(s) & Ayah range(s) without running final forced alignment",
    )
    args = parser.parse_args()

    input_path = Path(args.input_media).expanduser().resolve()
    if not input_path.is_file():
        logger.error(f"Input file not found: {input_path}")
        return 1

    outputs_dir = REPO_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="auto_align_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        wav_path = str(tmp_path / "normalized_16k.wav")

        logger.info(f"Normalizing media to 16kHz mono WAV: {input_path.name}")
        normalize_to_16k_wav(str(input_path), wav_path)

        logger.info("Running automatic Quran Surah & Ayah range detection...")
        detect_res = detect_recitation_segments(wav_path, model_choice=args.model)

        print("\n" + "=" * 72)
        print("AUTO-DETECTION RESULT")
        print("=" * 72)
        print(f"Summary         : {detect_res['summary']}")
        print(f"Recommended Mode: {detect_res['recommended_mode']}")
        print(f"Audio Duration  : {detect_res['duration_sec']:.2f}s")
        print("-" * 72)
        for seg in detect_res["segments"]:
            print(
                f"  [{seg['segment_id']}] {seg['label']} | "
                f"Time: {seg['start_sec']:.2f}s - {seg['end_sec']:.2f}s | "
                f"Isti'adha={seg['has_istiadha']} Basmala={seg['has_basmala']} | "
                f"Conf={seg['confidence']:.2f} ({seg['matched_words']} words)"
            )
        print("=" * 72 + "\n")

        if args.detect_only:
            if args.output:
                out_p = Path(args.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(detect_res, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.info(f"Wrote detection report to {out_p}")
            return 0

        segments = detect_res.get("segments") or []
        if not segments:
            logger.error("No Quranic recitation segments detected; aborting alignment.")
            return 2

        if len(segments) == 1:
            s0 = segments[0]
            parts_dir = str(tmp_path / "parts")
            split_points = []
            if detect_res["duration_sec"] > 600:
                split_points = suggest_split_points(wav_path, target_part_duration_min=10.0)
            parts_meta = slice_audio_into_parts(wav_path, split_points, parts_dir)

            result = run_alignment_pipeline(
                normalized_wav_path=wav_path,
                surah_number=int(s0["surah_number"]),
                parts_meta=parts_meta,
                recitation_start_sec=s0["start_sec"] if s0["start_sec"] > 1.0 else None,
                start_ayah=int(s0["start_ayah"]),
                end_ayah=int(s0["end_ayah"]),
                expect_istiadha=bool(s0["has_istiadha"]),
                expect_basmala=bool(s0["has_basmala"]),
                model_choice=args.model,
            )
            default_name = f"surah_{s0['surah_number']}_ayahs_{s0['start_ayah']}_to_{s0['end_ayah']}_timestamps.json"
        else:
            seg_work_dir = str(tmp_path / "segments")
            result = run_multi_segment_pipeline(
                normalized_wav_path=wav_path,
                segments=segments,
                work_dir=seg_work_dir,
                model_choice=args.model,
            )
            default_name = f"salat_auto_{_slugify_stem(str(input_path))}_timestamps.json"

        result["filename"] = input_path.name
        result["auto_detected"] = True
        result["auto_detect_summary"] = detect_res["summary"]

        out_path = Path(args.output) if args.output else (outputs_dir / default_name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved exact timestamps JSON -> {out_path}")
        print(f"Output saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
