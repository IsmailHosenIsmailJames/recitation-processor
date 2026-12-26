#!/usr/bin/env python3
"""Batch-extract Ayah & Word-by-Word timestamps for al_quran_v3 across reciters."""

from __future__ import annotations

import argparse
import base64
import bz2
import json
import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.audio_utils import (
    normalize_to_16k_wav,
    slice_audio_into_parts,
    suggest_split_points,
)
from backend.device import CPU_CONFIG
from backend.pipeline import invalidate_model_cache, run_alignment_pipeline
from backend.quran_data import get_surah_data

DEFAULT_AUDIO_DIR = REPO_ROOT / "recitation" / "audio_compressed" / "aac_48k"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "recitation" / "timestamps"
DEFAULT_WORD_COUNTS = REPO_ROOT / "data" / "al_quran_v3_word_counts.json"
TOTAL_SURAHS = 114

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("extract_timestamps")


def make_slug(name: str, style: str | None) -> str:
    """Build a filesystem-safe snake_case folder slug matching download/compress scripts."""
    raw = f"{name}_{style or 'Murattal'}".lower()
    raw = raw.replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_")


def parse_int_spec(spec: str, max_val: int, label: str) -> list[int]:
    """Parse a comma-separated range/number spec like '1-15' or '1,114' into sorted ints."""
    values: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if start < 1 or end > max_val or start > end:
                raise ValueError(f"Invalid {label} range: {part}")
            values.update(range(start, end + 1))
        else:
            val = int(part)
            if val < 1 or val > max_val:
                raise ValueError(f"Invalid {label} number: {val}")
            values.add(val)
    if not values:
        raise ValueError(f"No valid {label} values specified.")
    return sorted(values)


def filter_reciters(
    reciters: list[dict[str, Any]], filter_str: str | None
) -> list[tuple[int, dict[str, Any], str]]:
    """Filter reciters by 1-based index/range (e.g. '1-15') or name/slug substring."""
    indexed = [
        (idx, rec, make_slug(rec["name"], rec.get("style")))
        for idx, rec in enumerate(reciters, start=1)
    ]
    if not filter_str:
        return indexed

    selected: list[tuple[int, dict[str, Any], str]] = []
    seen_idx: set[int] = set()
    tokens = [t.strip() for t in filter_str.split(",") if t.strip()]

    for tok in tokens:
        if re.fullmatch(r"\d+(-\d+)?", tok):
            for idx in parse_int_spec(tok, len(reciters), "reciter"):
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    selected.append(indexed[idx - 1])
        else:
            tok_l = tok.lower()
            for idx, rec, slug in indexed:
                if idx in seen_idx:
                    continue
                if tok_l in slug or tok_l in rec["name"].lower():
                    seen_idx.add(idx)
                    selected.append((idx, rec, slug))
    return selected


def atomic_write_json(path: Path, data: Any, indent: int | None = 2) -> None:
    """Atomically write JSON to disk using a temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        if indent is None:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.write("\n")
    os.replace(tmp_path, path)


def atomic_write_bzip2_base64(path: Path, json_str: str) -> int:
    """Encode JSON string in al_quran_v3's bzip2 + base64 .json.txt format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    compressed = bz2.compress(json_str.encode("utf-8"), compresslevel=9)
    encoded = base64.b64encode(compressed).decode("ascii")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(encoded, encoding="ascii")
    os.replace(tmp_path, path)
    return path.stat().st_size


def find_surah_audio(reciter_dir: Path, surah_num: int) -> Path | None:
    """Locate .m4a (preferred) or .mp3 audio file for a surah."""
    for ext in (".m4a", ".mp3", ".wav"):
        candidate = reciter_dir / f"{surah_num:03d}{ext}"
        if candidate.is_file():
            return candidate
    return None


def reconcile_word_segments_to_count(
    words: list[dict[str, Any]],
    target_count: int,
    ayah_start_ms: int,
    ayah_end_ms: int,
) -> list[list[int]]:
    """
    Reconcile raw pipeline word timestamps to exactly `target_count` 1-based segments
    matching al_quran_v3's QPC word count: [[word_num, start_ms, end_ms], ...].
    """
    start_bound = max(0, int(ayah_start_ms))
    end_bound = max(start_bound, int(ayah_end_ms))

    if target_count <= 0:
        return []

    spans: list[list[int]] = []
    for w in sorted(words, key=lambda x: int(x.get("word_index", 0))):
        ws = max(start_bound, min(end_bound, int(w.get("start_ms", start_bound))))
        we = max(ws, min(end_bound, int(w.get("end_ms", ws))))
        spans.append([ws, we])

    if not spans:
        # Fallback: distribute evenly across the Ayah duration
        total = max(target_count, end_bound - start_bound)
        for i in range(target_count):
            ws = start_bound + (total * i) // target_count
            we = start_bound + (total * (i + 1)) // target_count
            spans.append([min(end_bound, ws), min(end_bound, max(ws, we))])
        return [[idx + 1, s, e] for idx, (s, e) in enumerate(spans)]

    # Ensure monotonic non-decreasing spans
    prev_end = start_bound
    for sp in spans:
        if sp[0] < prev_end:
            sp[0] = prev_end
        if sp[1] < sp[0]:
            sp[1] = sp[0]
        prev_end = sp[1]

    while len(spans) > target_count:
        best_idx = 0
        best_cost = (10**12, 10**12)
        for i in range(len(spans) - 1):
            merged_dur = spans[i + 1][1] - spans[i][0]
            gap = max(0, spans[i + 1][0] - spans[i][1])
            cost = (merged_dur, gap)
            if cost < best_cost:
                best_cost = cost
                best_idx = i
        spans[best_idx][1] = max(spans[best_idx][1], spans[best_idx + 1][1])
        del spans[best_idx + 1]

    while len(spans) < target_count:
        best_idx = 0
        best_dur = -1
        for i, (ws, we) in enumerate(spans):
            dur = we - ws
            if dur > best_dur:
                best_dur = dur
                best_idx = i
        ws, we = spans[best_idx]
        mid = ws + (we - ws) // 2
        spans[best_idx] = [ws, mid]
        spans.insert(best_idx + 1, [mid, we])

    return [[idx + 1, s, e] for idx, (s, e) in enumerate(spans)]


def export_reciter_bundles(
    reciter_out_dir: Path,
    audio_dir: Path,
    slug: str,
    word_counts: dict[str, int],
) -> dict[str, Any]:
    """Generate surah_segments, ayah_segments (.json & .json.txt), and surahs_meta.json."""
    surahs_dir = reciter_out_dir / "surahs"
    surah_segments_map: dict[str, dict[str, Any]] = {}
    ayah_segments_map: dict[str, dict[str, Any]] = {}
    surahs_meta: list[dict[str, Any]] = []

    for surah_num in range(1, TOTAL_SURAHS + 1):
        surah_file = surahs_dir / f"surah_{surah_num:03d}.json"
        if not surah_file.is_file():
            continue
        with surah_file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        audio_path = find_surah_audio(audio_dir / slug, surah_num)
        ayahs = data.get("ayahs", [])
        surahs_meta.append(
            {
                "surah_number": surah_num,
                "total_duration_ms": data.get("total_duration_ms", 0),
                "ayah_count": len(ayahs),
                "preamble": data.get("preamble"),
                "audio_file": audio_path.name if audio_path else f"{surah_num:03d}.m4a",
                "model_choice": data.get("model_choice"),
            }
        )

        for ayah in ayahs:
            ayah_num = int(ayah["ayah_number"])
            ayah_key = f"{surah_num}:{ayah_num}"
            ayah_start = int(ayah.get("start_ms", 0))
            ayah_end = max(ayah_start, int(ayah.get("end_ms", ayah_start)))
            duration = ayah_end - ayah_start

            raw_words = ayah.get("words", [])
            target_count = word_counts.get(ayah_key, len(raw_words))
            abs_segments = reconcile_word_segments_to_count(
                raw_words, target_count, ayah_start, ayah_end
            )
            rel_segments = [
                [wnum, max(0, ws - ayah_start), max(0, we - ayah_start)]
                for wnum, ws, we in abs_segments
            ]

            surah_segments_map[ayah_key] = {
                "surah_number": surah_num,
                "ayah_number": ayah_num,
                "start_ms": ayah_start,
                "end_ms": ayah_end,
                "duration": duration,
                "segments": abs_segments,
            }
            ayah_segments_map[ayah_key] = {
                "surah_number": surah_num,
                "ayah_number": ayah_num,
                "start_ms": ayah_start,
                "end_ms": ayah_end,
                "duration": duration,
                "segments": rel_segments,
            }

    surah_json_str = json.dumps(
        surah_segments_map, ensure_ascii=False, separators=(",", ":")
    )
    ayah_json_str = json.dumps(
        ayah_segments_map, ensure_ascii=False, separators=(",", ":")
    )

    atomic_write_json(reciter_out_dir / "surah_segments.json", surah_segments_map, indent=None)
    surah_bz2_bytes = atomic_write_bzip2_base64(
        reciter_out_dir / "surah_segments.json.txt", surah_json_str
    )

    atomic_write_json(reciter_out_dir / "ayah_segments.json", ayah_segments_map, indent=None)
    ayah_bz2_bytes = atomic_write_bzip2_base64(
        reciter_out_dir / "ayah_segments.json.txt", ayah_json_str
    )

    atomic_write_json(reciter_out_dir / "surahs_meta.json", surahs_meta, indent=2)

    return {
        "ayahs_exported": len(surah_segments_map),
        "surahs_exported": len(surahs_meta),
        "surah_segments_txt_bytes": surah_bz2_bytes,
        "ayah_segments_txt_bytes": ayah_bz2_bytes,
    }


def is_valid_surah_output(path: Path) -> bool:
    """Return True if an existing surah JSON parses cleanly and contains ayahs."""
    if not path.is_file() or path.stat().st_size < 100:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data.get("ayahs"))
    except Exception:
        return False


def align_one_surah(
    audio_path: Path,
    surah_num: int,
    out_path: Path,
    model_choice: str,
    keep_temp: bool,
) -> dict[str, Any]:
    """Normalize audio, slice at natural pauses, run alignment pipeline, and save JSON."""
    tmp_ctx = (
        None
        if keep_temp
        else tempfile.TemporaryDirectory(prefix=f"align_s{surah_num:03d}_")
    )
    work_dir = (
        out_path.parent / f"_tmp_s{surah_num:03d}"
        if keep_temp
        else Path(tmp_ctx.name)
    )
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        wav_path = str(work_dir / "normalized_16k.wav")
        parts_dir = str(work_dir / "parts")

        normalize_to_16k_wav(str(audio_path), wav_path)
        split_points = suggest_split_points(wav_path)
        parts_meta = slice_audio_into_parts(wav_path, split_points, parts_dir)

        result = run_alignment_pipeline(
            normalized_wav_path=wav_path,
            surah_number=surah_num,
            parts_meta=parts_meta,
            progress_callback=None,
            start_ayah=1,
            end_ayah=None,
            expect_istiadha=True,
            expect_basmala=(surah_num not in (1, 9)),
            model_choice=model_choice,
        )
        result["source_audio"] = audio_path.name
        atomic_write_json(out_path, result, indent=2)
        return result
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def prefetch_all_surahs() -> None:
    """Ensure all 114 surahs are cached locally in data/quran_uthmani_cache.json."""
    logger.info("Pre-fetching canonical Uthmani Quran text for all 114 Surahs...")
    for s_num in range(1, TOTAL_SURAHS + 1):
        get_surah_data(s_num)
    logger.info("All 114 Surahs cached successfully.")


def main() -> int:
    default_threads = min(10, os.cpu_count() or 4)
    parser = argparse.ArgumentParser(
        description="Extract word-by-word timestamps for all reciters and export al_quran_v3 bundles."
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=DEFAULT_AUDIO_DIR,
        help="Input recitations directory (default: recitation/audio_compressed/aac_48k)",
    )
    parser.add_argument(
        "--reciters-json",
        type=Path,
        default=None,
        help="Reciter list JSON (default: <audio-dir>/reciter.json, fallback recitation/reciter.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output timestamps directory (default: recitation/timestamps)",
    )
    parser.add_argument(
        "--word-counts-json",
        type=Path,
        default=DEFAULT_WORD_COUNTS,
        help="Canonical al_quran_v3 word counts JSON (default: data/al_quran_v3_word_counts.json)",
    )
    parser.add_argument(
        "--reciter",
        type=str,
        default=None,
        help="Comma-separated 1-based indices/ranges ('1-15') or name/slug substrings",
    )
    parser.add_argument(
        "--surahs",
        type=str,
        default="1-114",
        help="Surah range/list to process, e.g. '1,114' or '1-114' (default: 1-114)",
    )
    parser.add_argument(
        "--model",
        choices=("cohere-2b", "cohere-nano", "tarteel-base", "tarteel-large-v3"),
        default="tarteel-base",
        help="Alignment model (default: tarteel-base; cohere-2b/cohere-nano require CrispASR + GGUF)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help=f"CPU threads for alignment workers (default: {default_threads})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run alignment even if surah_NNN.json already exists",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip alignment and only regenerate al_quran_v3 exports from existing surah JSONs",
    )
    parser.add_argument(
        "--prefetch-quran",
        action="store_true",
        help="Pre-fetch and cache all 114 surahs into data/quran_uthmani_cache.json first",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary 16 kHz WAV and sliced part files",
    )
    args = parser.parse_args()

    reciters_json = args.reciters_json
    if reciters_json is None:
        candidate = args.audio_dir / "reciter.json"
        reciters_json = (
            candidate if candidate.is_file() else REPO_ROOT / "recitation" / "reciter.json"
        )

    if not reciters_json.is_file():
        print(f"Reciters JSON not found: {reciters_json}", file=sys.stderr, flush=True)
        return 1

    with reciters_json.open("r", encoding="utf-8") as f:
        reciters = json.load(f)

    selected = filter_reciters(reciters, args.reciter)
    if not selected:
        print("No matching reciters found.", file=sys.stderr, flush=True)
        return 1

    surahs = parse_int_spec(args.surahs, TOTAL_SURAHS, "surah")
    word_counts: dict[str, int] = {}
    if args.word_counts_json.is_file():
        word_counts = json.loads(args.word_counts_json.read_text(encoding="utf-8"))
        logger.info("Loaded %d QPC word counts from %s", len(word_counts), args.word_counts_json)
    else:
        logger.warning("Word counts JSON not found at %s; using pipeline word counts.", args.word_counts_json)

    CPU_CONFIG.set_threads(args.threads)
    invalidate_model_cache()
    logger.info("CPU configuration: %s", CPU_CONFIG.get_info())

    if args.prefetch_quran:
        prefetch_all_surahs()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "status.json"
    status_report: dict[str, Any] = {}
    if status_path.is_file():
        try:
            status_report = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            status_report = {}

    total_reciters = len(selected)
    total_processed = 0
    total_skipped = 0
    total_failed = 0

    for pos, (orig_idx, reciter, slug) in enumerate(selected, start=1):
        rec_audio_dir = args.audio_dir / slug
        rec_out_dir = args.output_dir / slug
        surahs_out_dir = rec_out_dir / "surahs"
        surahs_out_dir.mkdir(parents=True, exist_ok=True)

        rec_processed = 0
        rec_skipped = 0
        rec_failed: list[dict[str, Any]] = []
        rec_missing: list[int] = []
        t_rec_start = time.time()

        print(
            f"\n[{pos}/{total_reciters}] #{orig_idx} {reciter['name']} ({reciter.get('style', 'Murattal')}) -> {slug}",
            flush=True,
        )

        if not args.export_only:
            for s_num in surahs:
                out_file = surahs_out_dir / f"surah_{s_num:03d}.json"
                if not args.overwrite and is_valid_surah_output(out_file):
                    rec_skipped += 1
                    continue

                audio_file = find_surah_audio(rec_audio_dir, s_num)
                if audio_file is None:
                    rec_missing.append(s_num)
                    print(f"  [surah {s_num:03d}] MISSING audio in {rec_audio_dir}", file=sys.stderr, flush=True)
                    continue

                t0 = time.time()
                try:
                    res = align_one_surah(
                        audio_path=audio_file,
                        surah_num=s_num,
                        out_path=out_file,
                        model_choice=args.model,
                        keep_temp=args.keep_temp,
                    )
                    rec_processed += 1
                    dt = time.time() - t0
                    ayah_cnt = len(res.get("ayahs", []))
                    dur_s = (res.get("total_duration_ms", 0) or 0) / 1000.0
                    rtf = dur_s / dt if dt > 0 else 0.0
                    print(
                        f"  [surah {s_num:03d}] OK ({ayah_cnt} ayahs, {dur_s:.1f}s audio in {dt:.1f}s, {rtf:.1f}x RT)",
                        flush=True,
                    )
                except Exception as exc:
                    rec_failed.append({"surah": s_num, "error": str(exc)})
                    print(f"  [surah {s_num:03d}] FAILED: {exc}", file=sys.stderr, flush=True)

        export_stats = export_reciter_bundles(
            reciter_out_dir=rec_out_dir,
            audio_dir=args.audio_dir,
            slug=slug,
            word_counts=word_counts,
        )

        total_processed += rec_processed
        total_skipped += rec_skipped
        total_failed += len(rec_failed)

        status_report[slug] = {
            "index": orig_idx,
            "name": reciter["name"],
            "style": reciter.get("style", "Murattal"),
            "processed": rec_processed,
            "skipped": rec_skipped,
            "missing_audio": rec_missing,
            "failed": rec_failed,
            "elapsed_sec": round(time.time() - t_rec_start, 1),
            **export_stats,
        }
        atomic_write_json(status_path, status_report, indent=2)

        print(
            f"[{pos}/{total_reciters}] {slug} summary: processed={rec_processed}, "
            f"skipped={rec_skipped}, failed={len(rec_failed)}, "
            f"exported={export_stats['surahs_exported']} surahs / {export_stats['ayahs_exported']} ayahs "
            f"(surah_segments.json.txt={export_stats['surah_segments_txt_bytes']/1024:.1f} KB, "
            f"ayah_segments.json.txt={export_stats['ayah_segments_txt_bytes']/1024:.1f} KB)",
            flush=True,
        )

    print(
        f"\nAll done: processed={total_processed}, skipped={total_skipped}, failed={total_failed}",
        flush=True,
    )
    return 1 if total_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
