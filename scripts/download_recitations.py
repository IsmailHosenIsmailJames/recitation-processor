#!/usr/bin/env python3
"""Download full-surah MP3 recitations for all reciters in recitation/reciter.json."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECITERS_JSON = REPO_ROOT / "recitation" / "reciter.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "recitation" / "audio"
MIN_VALID_MP3_BYTES = 10_000
CHUNK_SIZE = 256 * 1024
TOTAL_SURAHS = 114


def make_slug(name: str, style: str | None) -> str:
    """Build a filesystem-safe snake_case folder slug from reciter name and style."""
    raw = f"{name}_{style or 'Murattal'}".lower()
    raw = raw.replace("'", "").replace("’", "")
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug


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


def filter_reciters(
    reciters: list[dict[str, Any]], filter_str: str | None
) -> list[tuple[int, dict[str, Any]]]:
    """Return 1-based indexed reciters matching comma-separated indices or substrings."""
    indexed = list(enumerate(reciters, start=1))
    if not filter_str:
        return indexed

    tokens = [t.strip() for t in filter_str.split(",") if t.strip()]
    selected: list[tuple[int, dict[str, Any]]] = []
    seen_indices: set[int] = set()

    for idx, reciter in indexed:
        slug = make_slug(reciter["name"], reciter.get("style"))
        name_l = reciter["name"].lower()
        style_l = (reciter.get("style") or "").lower()
        matched = False
        for tok in tokens:
            if tok.isdigit() and int(tok) == idx:
                matched = True
                break
            tok_l = tok.lower()
            if tok_l in name_l or tok_l in slug or tok_l == style_l:
                matched = True
                break
        if matched and idx not in seen_indices:
            seen_indices.add(idx)
            selected.append((idx, reciter))
    return selected


def build_session(pool_size: int) -> requests.Session:
    """Create a requests.Session with connection pooling and polite headers."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_surah_page_url(surahquran_url: str, surah_num: int) -> str:
    """Construct the surahquran.com HTML page URL for a given surah number."""
    m = re.search(r"sheikh-qari-english-(\d+)\.html", surahquran_url)
    if m:
        sid = m.group(1)
        return f"https://surahquran.com/sheikh-{sid}-sora-{surah_num}-mp3-en.html"
    return f"{surahquran_url.rstrip('/')}/{surah_num}.html"


def fetch_html_with_retries(
    session: requests.Session, url: str, attempts: int = 5, timeout: int = 25
) -> str:
    """Fetch HTML text from surahquran.com with exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(attempts):
        if attempt > 0:
            time.sleep(2**attempt)
        else:
            time.sleep(0.5)
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = requests.HTTPError(
                    f"HTTP {resp.status_code} for {url}", response=resp
                )
                continue
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            last_err = exc
    raise RuntimeError(f"Failed to fetch HTML {url} after {attempts} attempts: {last_err}")


def resolve_mp3_base_url(session: requests.Session, surahquran_url: str) -> str:
    """Fetch Surah 1's page and extract the direct mp3 base URL ending with '/'."""
    page_url = get_surah_page_url(surahquran_url, 1)
    html = fetch_html_with_retries(session, page_url)
    m = re.search(r'(https?://[^\s"\'<>]+/001\.mp3)', html)
    if not m:
        raise RuntimeError(f"Could not find 001.mp3 link on {page_url}")
    return m.group(1)[: -len("001.mp3")]


def scrape_surah_mp3_url(
    session: requests.Session, surahquran_url: str, surah_num: int
) -> str:
    """Fallback: scrape the specific surah page on surahquran.com for its direct .mp3 URL."""
    page_url = get_surah_page_url(surahquran_url, surah_num)
    html = fetch_html_with_retries(session, page_url)
    matches = re.findall(r'https?://[^\s"\'<>]+\.mp3', html)
    if not matches:
        raise RuntimeError(f"No .mp3 URL found on fallback page {page_url}")
    expected_suffix = f"{surah_num:03d}.mp3"
    for candidate in matches:
        if candidate.endswith(expected_suffix):
            return candidate
    return matches[0]


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load cached download manifest if present."""
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Atomically write download_manifest.json."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, manifest_path)


def head_content_length(session: requests.Session, url: str) -> int | None:
    """Fetch Content-Length via HEAD request, returning None if unavailable."""
    try:
        resp = session.head(url, allow_redirects=True, timeout=15)
        if resp.status_code == 200 and "Content-Length" in resp.headers:
            return int(resp.headers["Content-Length"])
    except (requests.RequestException, ValueError):
        pass
    return None


def is_html_payload(first_bytes: bytes) -> bool:
    """Return True if leading bytes look like HTML/XML instead of MP3 audio."""
    head = first_bytes[:64].lstrip().lower()
    return head.startswith((b"<html", b"<!doctype", b"<?xml"))


def download_single_surah(
    session: requests.Session,
    reciter: dict[str, Any],
    base_url: str,
    reciter_dir: Path,
    surah_num: int,
    verify_remote: bool,
    html_lock: threading.Lock,
) -> tuple[str, int, str | None]:
    """Download one surah MP3. Returns (status: downloaded|skipped|failed, bytes, error)."""
    target_path = reciter_dir / f"{surah_num:03d}.mp3"
    part_path = reciter_dir / f"{surah_num:03d}.mp3.part"
    mp3_url = f"{base_url}{surah_num:03d}.mp3"

    if target_path.exists() and target_path.stat().st_size > MIN_VALID_MP3_BYTES:
        existing_size = target_path.stat().st_size
        if not verify_remote:
            return "skipped", existing_size, None
        remote_len = head_content_length(session, mp3_url)
        if remote_len is None or remote_len == existing_size:
            return "skipped", existing_size, None

    tried_fallback = False
    last_err: str | None = None

    for attempt in range(5):
        if attempt > 0:
            time.sleep(2**attempt)
        try:
            with session.get(mp3_url, stream=True, timeout=(15, 60)) as resp:
                if resp.status_code == 404 and not tried_fallback:
                    tried_fallback = True
                    with html_lock:
                        mp3_url = scrape_surah_mp3_url(
                            session, reciter["surahquran_url"], surah_num
                        )
                    continue
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code} for {mp3_url}"
                    continue
                resp.raise_for_status()

                expected_len_hdr = resp.headers.get("Content-Length")
                expected_len = int(expected_len_hdr) if expected_len_hdr else None

                downloaded = 0
                first_chunk = b""
                with part_path.open("wb") as out:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        if not first_chunk:
                            first_chunk = chunk
                            if is_html_payload(first_chunk):
                                raise ValueError(f"Received HTML/XML instead of MP3 from {mp3_url}")
                        out.write(chunk)
                        downloaded += len(chunk)

                if expected_len is not None and downloaded != expected_len:
                    raise ValueError(
                        f"Incomplete download ({downloaded} != {expected_len} bytes)"
                    )
                if downloaded <= MIN_VALID_MP3_BYTES:
                    raise ValueError(f"File too small ({downloaded} bytes)")

                os.replace(part_path, target_path)
                return "downloaded", downloaded, None
        except (requests.RequestException, OSError, ValueError) as exc:
            last_err = str(exc)
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass

    return "failed", 0, last_err or "Unknown download error"


def run_dry_run(
    session: requests.Session,
    selected: list[tuple[int, dict[str, Any]]],
    surahs: list[int],
    manifest: dict[str, Any],
    manifest_path: Path,
    workers: int,
) -> int:
    """Resolve all base URLs and report total remote Content-Length sizes."""
    grand_total_bytes = 0
    errors = 0
    total_reciters = len(selected)

    for pos, (orig_idx, reciter) in enumerate(selected, start=1):
        slug = make_slug(reciter["name"], reciter.get("style"))
        entry = manifest.get(slug)
        if not entry or not entry.get("mp3_base_url"):
            try:
                base_url = resolve_mp3_base_url(session, reciter["surahquran_url"])
                manifest[slug] = {
                    "name": reciter["name"],
                    "style": reciter.get("style"),
                    "surahquran_url": reciter["surahquran_url"],
                    "mp3_base_url": base_url,
                }
                save_manifest(manifest_path, manifest)
            except Exception as exc:
                print(
                    f"[{pos}/{total_reciters}] #{orig_idx} {reciter['name']} ({reciter.get('style')}): "
                    f"ERROR resolving base URL: {exc}",
                    flush=True,
                )
                errors += 1
                continue
        else:
            base_url = entry["mp3_base_url"]

        def _head_one(s: int) -> tuple[int, int | None]:
            return s, head_content_length(session, f"{base_url}{s:03d}.mp3")

        reciter_bytes = 0
        known_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _, sz in pool.map(_head_one, surahs):
                if sz is not None:
                    reciter_bytes += sz
                    known_count += 1

        grand_total_bytes += reciter_bytes
        print(
            f"[{pos}/{total_reciters}] #{orig_idx} {reciter['name']} ({reciter.get('style')}): "
            f"base={base_url} | {known_count}/{len(surahs)} sized = {reciter_bytes / (1024**2):.1f} MB",
            flush=True,
        )

    print(
        f"\nDry-run complete: {total_reciters - errors}/{total_reciters} reciters resolved, "
        f"total size = {grand_total_bytes / (1024**3):.2f} GB",
        flush=True,
    )
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download full-surah Quran MP3 recitations from reciter.json."
    )
    parser.add_argument(
        "--reciters-json",
        type=Path,
        default=DEFAULT_RECITERS_JSON,
        help="Path to reciter.json (default: recitation/reciter.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for audio subfolders (default: recitation/audio)",
    )
    parser.add_argument(
        "--reciter",
        type=str,
        default=None,
        help="Comma-separated 1-based indices or name/slug substrings to filter reciters",
    )
    parser.add_argument(
        "--surahs",
        type=str,
        default="1-114",
        help="Surah range/list to download, e.g. '1-114' or '1,112-114'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Concurrent MP3 download workers per reciter (default: 6)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve base URLs and check total remote size without downloading MP3s",
    )
    parser.add_argument(
        "--verify-remote",
        action="store_true",
        help="Verify existing .mp3 files against remote Content-Length via HEAD",
    )
    args = parser.parse_args()

    with args.reciters_json.open("r", encoding="utf-8") as f:
        reciters = json.load(f)

    selected = filter_reciters(reciters, args.reciter)
    if not selected:
        print("No matching reciters found.", file=sys.stderr, flush=True)
        return 1

    surahs = parse_surah_spec(args.surahs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "download_manifest.json"
    manifest = load_manifest(manifest_path)

    pool_size = max(16, args.workers * 2)
    session = build_session(pool_size)

    if args.dry_run:
        return run_dry_run(session, selected, surahs, manifest, manifest_path, args.workers)

    html_lock = threading.Lock()
    total_reciters = len(selected)
    total_downloaded = 0
    total_skipped = 0
    total_failed = 0
    total_bytes = 0
    failed_items: list[str] = []

    for pos, (orig_idx, reciter) in enumerate(selected, start=1):
        style = reciter.get("style") or "Murattal"
        slug = make_slug(reciter["name"], style)
        reciter_dir = args.output_dir / slug
        reciter_dir.mkdir(parents=True, exist_ok=True)

        entry = manifest.get(slug)
        if not entry or not entry.get("mp3_base_url"):
            try:
                base_url = resolve_mp3_base_url(session, reciter["surahquran_url"])
                manifest[slug] = {
                    "name": reciter["name"],
                    "style": style,
                    "surahquran_url": reciter["surahquran_url"],
                    "mp3_base_url": base_url,
                }
                save_manifest(manifest_path, manifest)
            except Exception as exc:
                msg = f"[{pos}/{total_reciters}] #{orig_idx} {reciter['name']} ({style}): base URL error: {exc}"
                print(msg, file=sys.stderr, flush=True)
                total_failed += len(surahs)
                failed_items.append(msg)
                continue
        else:
            base_url = entry["mp3_base_url"]

        metadata = {
            **reciter,
            "slug": slug,
            "mp3_base_url": base_url,
            "surah_count": TOTAL_SURAHS,
        }
        metadata_path = reciter_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
            f.write("\n")

        print(
            f"[{pos}/{total_reciters}] Starting {reciter['name']} ({style}) -> {reciter_dir.name} "
            f"[{len(surahs)} surahs from {base_url}]",
            flush=True,
        )

        rec_downloaded = 0
        rec_skipped = 0
        rec_failed = 0
        rec_bytes = 0
        completed = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_map = {
                pool.submit(
                    download_single_surah,
                    session,
                    reciter,
                    base_url,
                    reciter_dir,
                    s_num,
                    args.verify_remote,
                    html_lock,
                ): s_num
                for s_num in surahs
            }
            for fut in concurrent.futures.as_completed(future_map):
                s_num = future_map[fut]
                status, nbytes, err = fut.result()
                completed += 1
                if status == "downloaded":
                    rec_downloaded += 1
                    rec_bytes += nbytes
                elif status == "skipped":
                    rec_skipped += 1
                    rec_bytes += nbytes
                else:
                    rec_failed += 1
                    err_msg = f"{slug}/{s_num:03d}.mp3: {err}"
                    failed_items.append(err_msg)
                    print(f"  ERROR {err_msg}", file=sys.stderr, flush=True)

                if completed % 15 == 0 and completed < len(surahs):
                    print(
                        f"  [{pos}/{total_reciters}] {reciter['name']} ({style}): "
                        f"{completed}/{len(surahs)} ({rec_bytes / (1024**2):.1f} MB)",
                        flush=True,
                    )

        total_downloaded += rec_downloaded
        total_skipped += rec_skipped
        total_failed += rec_failed
        total_bytes += rec_bytes

        print(
            f"[{pos}/{total_reciters}] {reciter['name']} ({style}): "
            f"done {rec_downloaded + rec_skipped}/{len(surahs)} "
            f"(downloaded={rec_downloaded}, skipped={rec_skipped}, failed={rec_failed}, "
            f"{rec_bytes / (1024**2):.1f} MB)",
            flush=True,
        )

    print(
        f"\nSummary: downloaded={total_downloaded}, skipped={total_skipped}, "
        f"failed={total_failed}, total_size={total_bytes / (1024**3):.2f} GB",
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
