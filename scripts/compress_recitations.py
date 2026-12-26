#!/usr/bin/env python3
"""Batch-compress downloaded Quran recitations for Flutter just_audio & Cloudflare R2."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = REPO_ROOT / "recitation" / "audio"
DEFAULT_RECITERS_JSON = REPO_ROOT / "recitation" / "reciter.json"
MIN_VALID_OUTPUT_BYTES = 5_000
MIN_AAC_SAMPLE_RATE_HZ = 22_050
CLOUDFLARE_R2_FREE_BYTES = 10_000_000_000
TOTAL_SURAHS = 114


def make_slug(name: str, style: str | None) -> str:
    """Build a filesystem-safe snake_case folder slug matching download_recitations.py."""
    raw = f"{name}_{style or 'Murattal'}".lower()
    raw = raw.replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_")


def parse_surah_spec(spec: str) -> list[int]:
    """Parse a surah range/list string like '1-114' or '1,112-114' into sorted surah numbers."""
    surahs: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s.strip()), int(end_s.strip())
            if start < 1 or end > TOTAL_SURAHS or start > end:
                raise ValueError(f"Invalid surah range: {part}")
            surahs.update(range(start, end + 1))
        else:
            num = int(part)
            if num < 1 or num > TOTAL_SURAHS:
                raise ValueError(f"Invalid surah number: {num}")
            surahs.add(num)
    if not surahs:
        raise ValueError("No valid surah numbers specified.")
    return sorted(surahs)


def probe_source_audio_info(src_path: Path) -> tuple[int | None, int | None]:
    """Return (bit_rate_kbps, sample_rate_hz) via ffprobe, with None for missing fields."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=bit_rate,sample_rate:format=bit_rate",
        "-of",
        "json",
        str(src_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None, None
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None, None

    streams = info.get("streams") or []
    stream0 = streams[0] if streams else {}
    raw_br = stream0.get("bit_rate") or info.get("format", {}).get("bit_rate")
    raw_sr = stream0.get("sample_rate")

    kbps: int | None = None
    if raw_br:
        try:
            kbps = max(1, round(int(raw_br) / 1000))
        except (TypeError, ValueError):
            kbps = None

    sr_hz: int | None = None
    if raw_sr:
        try:
            sr_hz = int(raw_sr)
        except (TypeError, ValueError):
            sr_hz = None

    return kbps, sr_hz


def compress_one_file(
    src_path: Path,
    dst_path: Path,
    fmt: str,
    target_kbps: int,
    channels: int,
    overwrite: bool,
) -> tuple[str, int, int, str | None]:
    """Compress or remux one surah file. Returns (status, src_bytes, dst_bytes, error)."""
    src_bytes = src_path.stat().st_size
    if (
        not overwrite
        and dst_path.exists()
        and dst_path.stat().st_size > MIN_VALID_OUTPUT_BYTES
    ):
        return "skipped", src_bytes, dst_path.stat().st_size, None

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst_path.with_name(dst_path.name + ".part")
    if part_path.exists():
        part_path.unlink()

    source_kbps, source_sr = probe_source_audio_info(src_path)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-map",
        "0:a:0",
        "-map_metadata",
        "-1",
    ]

    if fmt == "mp3":
        if source_kbps is not None and source_kbps <= target_kbps:
            # Avoid upscaling low-bitrate sources like 32 kbps Abdul Basit Murattal.
            cmd.extend(["-c:a", "copy", "-f", "mp3", str(part_path)])
        else:
            cmd.extend(
                [
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    f"{target_kbps}k",
                    "-ac",
                    str(channels),
                    "-write_xing",
                    "1",
                    "-f",
                    "mp3",
                    str(part_path),
                ]
            )
    else:
        eff_kbps = (
            min(target_kbps, max(32, source_kbps))
            if source_kbps is not None
            else target_kbps
        )
        cmd.extend(
            [
                "-c:a",
                "aac",
                "-profile:a",
                "aac_low",
                "-b:a",
                f"{eff_kbps}k",
                "-ac",
                str(channels),
            ]
        )
        if source_sr is not None and source_sr < MIN_AAC_SAMPLE_RATE_HZ:
            # Ensure hardware AAC decoders (ExoPlayer/AVPlayer) accept low-rate sources.
            cmd.extend(["-ar", str(MIN_AAC_SAMPLE_RATE_HZ)])
        cmd.extend(
            [
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(part_path),
            ]
        )

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.strip() or f"ffmpeg exited with code {proc.returncode}"
            if part_path.exists():
                part_path.unlink()
            return "failed", src_bytes, 0, err

        if not part_path.exists() or part_path.stat().st_size <= MIN_VALID_OUTPUT_BYTES:
            size = part_path.stat().st_size if part_path.exists() else 0
            if part_path.exists():
                part_path.unlink()
            return "failed", src_bytes, 0, f"Output file too small ({size} bytes)"

        os.replace(part_path, dst_path)
        return "processed", src_bytes, dst_path.stat().st_size, None
    except Exception as exc:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        return "failed", src_bytes, 0, str(exc)


def select_reciters(
    input_dir: Path,
    reciters_json: Path | None,
    limit: int | None,
    reciter_filter: str | None,
) -> tuple[list[tuple[Path, dict[str, Any] | None, str]], list[dict[str, Any]]]:
    """Resolve ordered (src_dir, reciter_dict, slug) tuples and excluded reciters."""
    tokens = (
        [t.strip().lower() for t in reciter_filter.split(",") if t.strip()]
        if reciter_filter
        else []
    )
    included: list[tuple[Path, dict[str, Any] | None, str]] = []
    excluded: list[dict[str, Any]] = []

    if reciters_json and reciters_json.exists():
        with reciters_json.open("r", encoding="utf-8") as f:
            records: list[dict[str, Any]] = json.load(f)

        limited_records = records[:limit] if limit is not None else records
        excluded_records = records[limit:] if limit is not None else []
        for rec in excluded_records:
            excluded.append(
                {
                    "name": rec["name"],
                    "style": rec.get("style") or "Murattal",
                    "slug": make_slug(rec["name"], rec.get("style")),
                }
            )

        for rec in limited_records:
            slug = make_slug(rec["name"], rec.get("style"))
            if tokens and not any(
                tok in slug or tok in rec["name"].lower() for tok in tokens
            ):
                continue
            src_dir = input_dir / slug
            if src_dir.is_dir():
                included.append((src_dir, rec, slug))
        return included, excluded

    dirs = [d for d in sorted(input_dir.iterdir()) if d.is_dir()]
    limited_dirs = dirs[:limit] if limit is not None else dirs
    for d in dirs[limit:] if limit is not None else []:
        excluded.append({"name": d.name, "style": "Murattal", "slug": d.name})

    for d in limited_dirs:
        if tokens and not any(tok in d.name.lower() for tok in tokens):
            continue
        included.append((d, None, d.name))
    return included, excluded


def write_reciter_metadata(
    src_dir: Path,
    dst_dir: Path,
    fmt: str,
    ext: str,
    bitrate_kbps: int,
    channels: int,
) -> None:
    """Copy reciter metadata.json (if present) and attach compression details."""
    src_meta = src_dir / "metadata.json"
    if not src_meta.exists():
        return
    with src_meta.open("r", encoding="utf-8") as f:
        meta: dict[str, Any] = json.load(f)
    meta["compression"] = {
        "format": fmt,
        "extension": ext,
        "bitrate_kbps": bitrate_kbps,
        "channels": channels,
    }
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_meta = dst_dir / "metadata.json"
    with dst_meta.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def write_output_manifests(
    output_dir: Path,
    included_records: list[dict[str, Any]],
    reciter_stats: list[dict[str, Any]],
    excluded_reciters: list[dict[str, Any]],
    fmt: str,
    ext: str,
    bitrate_kbps: int,
    channels: int,
    total_files: int,
    total_bytes: int,
) -> None:
    """Write filtered reciter.json and Cloudflare R2 summary manifest.json in output_dir."""
    if included_records:
        filtered_reciters = [
            {
                **rec,
                "slug": make_slug(rec["name"], rec.get("style")),
                "audio_format": ext,
                "bitrate_kbps": bitrate_kbps,
                "channels": channels,
            }
            for rec in included_records
        ]
        with (output_dir / "reciter.json").open("w", encoding="utf-8") as f:
            json.dump(filtered_reciters, f, indent=2, ensure_ascii=False)
            f.write("\n")

    manifest = {
        "format": fmt,
        "extension": ext,
        "bitrate_kbps": bitrate_kbps,
        "channels": channels,
        "total_reciters": len(reciter_stats),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_gb_decimal": round(total_bytes / 1e9, 4),
        "total_gib": round(total_bytes / (1024**3), 4),
        "fits_cloudflare_10gb_free_tier": total_bytes < CLOUDFLARE_R2_FREE_BYTES,
        "excluded_reciters": excluded_reciters,
        "reciters": reciter_stats,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main() -> int:
    default_workers = max(1, (os.cpu_count() or 4) // 2)
    parser = argparse.ArgumentParser(
        description="Batch-compress downloaded Quran MP3s for Flutter just_audio and Cloudflare R2."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Input directory containing per-reciter MP3 folders (default: recitation/audio)",
    )
    parser.add_argument(
        "--reciters-json",
        type=Path,
        default=DEFAULT_RECITERS_JSON,
        help="Ordered reciter.json to preserve popularity order (default: recitation/reciter.json)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Include only the first N reciters in reciter.json order (e.g., 15)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: recitation/audio_compressed/{format}_{bitrate}k)",
    )
    parser.add_argument(
        "--format",
        choices=("mp3", "aac"),
        default="mp3",
        help="Target audio format: mp3 (drop-in) or aac (.m4a with faststart) (default: mp3)",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=64,
        help="Target bitrate in kbps (default: 64; recommended: 48 or 64)",
    )
    parser.add_argument(
        "--channels",
        type=int,
        choices=(1, 2),
        default=1,
        help="Audio channels: 1 for mono (default) or 2 for stereo",
    )
    parser.add_argument(
        "--reciter",
        type=str,
        default=None,
        help="Comma-separated folder slug substrings to filter reciters",
    )
    parser.add_argument(
        "--surahs",
        type=str,
        default="1-114",
        help="Surah range/list to process, e.g. '1' or '1,112-114' (default: 1-114)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel ffmpeg worker processes (default: {default_workers})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-encode even if target file already exists",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"Input directory not found: {args.input_dir}", file=sys.stderr, flush=True)
        return 1

    ext = "mp3" if args.format == "mp3" else "m4a"
    output_dir = args.output_dir or (
        REPO_ROOT / "recitation" / "audio_compressed" / f"{args.format}_{args.bitrate}k"
    )
    surahs = parse_surah_spec(args.surahs)
    selected, excluded_reciters = select_reciters(
        args.input_dir, args.reciters_json, args.limit, args.reciter
    )
    if not selected:
        print("No matching reciter directories found.", file=sys.stderr, flush=True)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    total_reciters = len(selected)
    grand_processed = 0
    grand_skipped = 0
    grand_failed = 0
    grand_src_bytes = 0
    grand_dst_bytes = 0
    grand_files = 0
    failed_items: list[str] = []
    included_records: list[dict[str, Any]] = []
    reciter_stats: list[dict[str, Any]] = []

    for pos, (src_dir, rec_dict, slug) in enumerate(selected, start=1):
        dst_dir = output_dir / src_dir.name
        write_reciter_metadata(
            src_dir, dst_dir, args.format, ext, args.bitrate, args.channels
        )

        jobs: list[tuple[int, Path, Path]] = []
        for s_num in surahs:
            src_file = src_dir / f"{s_num:03d}.mp3"
            if src_file.exists():
                jobs.append((s_num, src_file, dst_dir / f"{s_num:03d}.{ext}"))

        if not jobs:
            print(
                f"[{pos}/{total_reciters}] {src_dir.name}: no matching source files",
                flush=True,
            )
            continue

        rec_processed = 0
        rec_skipped = 0
        rec_failed = 0
        rec_src_bytes = 0
        rec_dst_bytes = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_map = {
                pool.submit(
                    compress_one_file,
                    src_file,
                    dst_file,
                    args.format,
                    args.bitrate,
                    args.channels,
                    args.overwrite,
                ): (s_num, dst_file)
                for s_num, src_file, dst_file in jobs
            }
            for fut in concurrent.futures.as_completed(future_map):
                s_num, dst_file = future_map[fut]
                status, s_bytes, d_bytes, err = fut.result()
                rec_src_bytes += s_bytes
                rec_dst_bytes += d_bytes
                if status == "processed":
                    rec_processed += 1
                elif status == "skipped":
                    rec_skipped += 1
                else:
                    rec_failed += 1
                    msg = f"{src_dir.name}/{dst_file.name}: {err}"
                    failed_items.append(msg)
                    print(f"  ERROR {msg}", file=sys.stderr, flush=True)

        rec_files = rec_processed + rec_skipped
        grand_processed += rec_processed
        grand_skipped += rec_skipped
        grand_failed += rec_failed
        grand_src_bytes += rec_src_bytes
        grand_dst_bytes += rec_dst_bytes
        grand_files += rec_files

        if rec_dict is not None:
            included_records.append(rec_dict)
        reciter_stats.append(
            {
                "name": rec_dict["name"] if rec_dict else src_dir.name,
                "style": (rec_dict.get("style") or "Murattal") if rec_dict else "Murattal",
                "slug": slug,
                "files": rec_files,
                "original_bytes": rec_src_bytes,
                "compressed_bytes": rec_dst_bytes,
                "compressed_mb_decimal": round(rec_dst_bytes / 1e6, 2),
            }
        )

        saved_pct = (
            (1.0 - (rec_dst_bytes / rec_src_bytes)) * 100.0 if rec_src_bytes else 0.0
        )
        print(
            f"[{pos}/{total_reciters}] {src_dir.name}: "
            f"processed={rec_processed}, skipped={rec_skipped}, failed={rec_failed} | "
            f"{rec_src_bytes / 1e6:.2f} MB -> {rec_dst_bytes / 1e6:.2f} MB "
            f"(saved {saved_pct:.1f}%)",
            flush=True,
        )

    write_output_manifests(
        output_dir=output_dir,
        included_records=included_records,
        reciter_stats=reciter_stats,
        excluded_reciters=excluded_reciters,
        fmt=args.format,
        ext=ext,
        bitrate_kbps=args.bitrate,
        channels=args.channels,
        total_files=grand_files,
        total_bytes=grand_dst_bytes,
    )

    total_saved_pct = (
        (1.0 - (grand_dst_bytes / grand_src_bytes)) * 100.0 if grand_src_bytes else 0.0
    )
    print(
        f"\nSummary ({args.format} {args.bitrate}k ch={args.channels}): "
        f"reciters={len(reciter_stats)}, processed={grand_processed}, "
        f"skipped={grand_skipped}, failed={grand_failed} | "
        f"{grand_src_bytes / 1e9:.3f} GB -> {grand_dst_bytes / 1e9:.3f} GB decimal "
        f"({grand_dst_bytes / (1024**3):.3f} GiB) | saved {total_saved_pct:.1f}%",
        flush=True,
    )
    if failed_items:
        print(f"Failed items ({len(failed_items)}):", file=sys.stderr, flush=True)
        for item in failed_items[:20]:
            print(f"  - {item}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
