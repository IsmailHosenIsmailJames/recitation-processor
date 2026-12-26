import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from rapidfuzz import fuzz

from backend.audio_utils import get_audio_duration_sec
from backend.device import COMPUTE_TYPE, DEVICE, get_num_workers
from backend.pipeline import (
    AVAILABLE_MODELS,
    backtrack_alignment,
    get_alignment_model,
    get_vad_model,
    needleman_wunsch_dp,
    resolve_model_choice,
)
from backend.quran_data import get_all_surahs_data, normalize_arabic

logger = logging.getLogger(__name__)


# Phonetic spellings emitted by general Arabic ASR (e.g. Cohere Transcribe 2.0)
# mapped onto canonical Uthmani consonantal keys for matching only.
MUQATTAAT_KEY_ALIASES: Dict[str, str] = {
    "يسين": "يس",
    "طها": "طه",
    "حميم": "حم",
    "طسين": "طس",
    "طسينميم": "طسم",
}


def quran_search_key(word: str) -> str:
    """
    Produces a normalized consonantal search key bridging Uthmani orthography
    (dagger alifs, hamza seats) and standard Imla'i ASR output (Whisper / Cohere).
    """
    if not word:
        return ""
    w = word.replace("\u0648\u0670", "ا")
    w = normalize_arabic(w)
    w = w.replace("ء", "").replace("ؤ", "و").replace("ئ", "ي")
    w = re.sub(r"[^\u0621-\u064A]", "", w)
    if len(w) > 1:
        w = w[0] + w[1:].replace("ا", "")
    return MUQATTAAT_KEY_ALIASES.get(w, w)


ISTIADHA_KEYS = [quran_search_key(w) for w in ["أعوذ", "بالله", "من", "الشيطان", "الرجيم"]]
BASMALA_KEYS = [quran_search_key(w) for w in ["بسم", "الله", "الرحمن", "الرحيم"]]
SALAH_PHRASE_SETS = [
    [quran_search_key(w) for w in ["الله", "أكبر"]],
    [quran_search_key(w) for w in ["سمع", "الله", "لمن", "حمده"]],
    [quran_search_key(w) for w in ["ربنا", "ولك", "الحمد"]],
    [quran_search_key(w) for w in ["آمين"]],
]


class QuranSearchIndex:
    """In-memory inverted n-gram index across all 114 Surahs (6,236 Ayahs)."""

    def __init__(self, all_surahs: Dict[int, Dict[str, Any]]):
        self.all_surahs = all_surahs
        self.surah_words: Dict[int, List[Dict[str, Any]]] = {}
        self.ayah_word_ranges: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.trigram_index: Dict[Tuple[str, str, str], List[Tuple[int, int, int]]] = defaultdict(list)
        self.skipgram_index: Dict[Tuple[str, str], List[Tuple[int, int, int]]] = defaultdict(list)
        self.bigram_index: Dict[Tuple[str, str], List[Tuple[int, int, int]]] = defaultdict(list)
        self._build()

    def _build(self) -> None:
        for surah_num in sorted(self.all_surahs.keys()):
            surah_obj = self.all_surahs[surah_num]
            flat: List[Dict[str, Any]] = []
            for ayah in surah_obj.get("ayahs", []):
                ayah_num = int(ayah["number_in_surah"])
                start_idx = len(flat)
                for w_idx, raw_w in enumerate(ayah.get("words", []), start=1):
                    key = quran_search_key(raw_w)
                    if not key:
                        continue
                    flat.append({
                        "surah": surah_num,
                        "ayah": ayah_num,
                        "word_idx": w_idx,
                        "text_uthmani": raw_w,
                        "key": key,
                        "norm": normalize_arabic(raw_w),
                    })
                self.ayah_word_ranges[(surah_num, ayah_num)] = (start_idx, len(flat))

            self.surah_words[surah_num] = flat
            n = len(flat)
            for i in range(n):
                k0 = flat[i]["key"]
                ayah_num = flat[i]["ayah"]
                if i + 1 < n:
                    k1 = flat[i + 1]["key"]
                    self.bigram_index[(k0, k1)].append((surah_num, ayah_num, i))
                if i + 2 < n:
                    k1 = flat[i + 1]["key"]
                    k2 = flat[i + 2]["key"]
                    self.trigram_index[(k0, k1, k2)].append((surah_num, ayah_num, i))
                    self.skipgram_index[(k0, k2)].append((surah_num, ayah_num, i))

        logger.info(
            f"Built QuranSearchIndex: {len(self.surah_words)} Surahs, "
            f"{len(self.trigram_index)} trigrams, {len(self.bigram_index)} bigrams."
        )


_QURAN_INDEX_SINGLETON: Optional[QuranSearchIndex] = None


def get_quran_search_index() -> QuranSearchIndex:
    global _QURAN_INDEX_SINGLETON
    if _QURAN_INDEX_SINGLETON is None:
        all_surahs = get_all_surahs_data()
        _QURAN_INDEX_SINGLETON = QuranSearchIndex(all_surahs)
    return _QURAN_INDEX_SINGLETON


def _extract_vad_speech_chunks(
    audio_np: np.ndarray,
    sr: int,
    max_chunk_sec: float = 55.0,
    merge_gap_sec: float = 1.8,
    overlap_sec: float = 1.5,
) -> List[Tuple[float, float]]:
    """
    Uses Silero VAD to find active speech regions and groups close breaths into
    clean <=55s chunks while preserving long prayer/cut pauses (>=1.8s) as boundaries.
    """
    total_dur = len(audio_np) / float(sr)
    speech_spans: List[Tuple[float, float]] = []

    try:
        vad_model, vad_utils = get_vad_model()
        get_speech_ts = vad_utils["get_speech_timestamps"]
        vad_segs = get_speech_ts(
            torch.from_numpy(np.ascontiguousarray(audio_np)),
            vad_model,
            sampling_rate=sr,
            return_seconds=True,
        )
        for seg in vad_segs:
            s = max(0.0, float(seg["start"]) - 0.15)
            e = min(total_dur, float(seg["end"]) + 0.15)
            if e - s >= 0.25:
                speech_spans.append((s, e))
    except Exception as e:
        logger.warning(f"Silero VAD failed during auto-detect ({e}); falling back to rolling chunks.")

    if not speech_spans:
        chunks = []
        cur = 0.0
        while cur < total_dur:
            end = min(total_dur, cur + max_chunk_sec)
            chunks.append((cur, end))
            if end >= total_dur:
                break
            cur = end - overlap_sec
        return chunks

    # Merge nearby VAD spans into blocks up to max_chunk_sec
    merged: List[Tuple[float, float]] = []
    cur_s, cur_e = speech_spans[0]
    for s, e in speech_spans[1:]:
        if s - cur_e <= merge_gap_sec and (e - cur_s) <= max_chunk_sec:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    # Split any single continuous span longer than max_chunk_sec with overlap
    final_chunks: List[Tuple[float, float]] = []
    for s, e in merged:
        if e - s <= max_chunk_sec + 5.0:
            final_chunks.append((s, e))
        else:
            t = s
            while t < e:
                sub_e = min(e, t + max_chunk_sec)
                if e - t <= max_chunk_sec + 5.0:
                    sub_e = e
                final_chunks.append((t, sub_e))
                if sub_e >= e:
                    break
                t = sub_e - overlap_sec
    return final_chunks


def _transcribe_full_stream(
    audio_np: np.ndarray,
    sr: int,
    whisper_model: Any,
    notify: Optional[Callable[[str, int, str], None]] = None,
) -> List[Dict[str, Any]]:
    """Transcribes all speech chunks (serially on single-session GPU backends) and returns deduplicated timestamped words."""
    is_crispasr = getattr(whisper_model, "model_type", "") == "crispasr"
    chunks = _extract_vad_speech_chunks(
        audio_np,
        sr,
        max_chunk_sec=180.0 if is_crispasr else 55.0,
    )
    total_chunks = max(1, len(chunks))
    num_workers = 1 if is_crispasr else get_num_workers()

    if notify:
        notify("auto_detect_transcribe", 15, f"Transcribing {total_chunks} speech region(s) across {num_workers} worker(s)...")

    def transcribe_one(idx: int, c_start: float, c_end: float) -> Tuple[int, List[Dict[str, Any]]]:
        s_idx = int(round(c_start * sr))
        e_idx = int(round(c_end * sr))
        chunk_audio = audio_np[s_idx:e_idx]
        words_out: List[Dict[str, Any]] = []
        try:
            segs, _ = whisper_model.transcribe_original(
                chunk_audio,
                language="ar",
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            for seg in segs:
                for w in getattr(seg, "words", []) or []:
                    w_txt = str(getattr(w, "word", "")).strip()
                    if not w_txt:
                        continue
                    key = quran_search_key(w_txt)
                    if not key:
                        continue
                    words_out.append({
                        "word": w_txt,
                        "norm": normalize_arabic(w_txt),
                        "key": key,
                        "start": round(float(w.start) + c_start, 3),
                        "end": round(float(w.end) + c_start, 3),
                        "role": "quran",
                    })
        except Exception as e:
            logger.error(f"Auto-detect transcription error on chunk {idx}: {e}")
        return idx, words_out

    results: List[Tuple[int, List[Dict[str, Any]]]] = []
    done_count = 0
    with ThreadPoolExecutor(max_workers=min(num_workers, total_chunks)) as executor:
        futures = {
            executor.submit(transcribe_one, idx, cs, ce): idx
            for idx, (cs, ce) in enumerate(chunks)
        }
        for fut in as_completed(futures):
            results.append(fut.result())
            done_count += 1
            if notify:
                pct = 15 + int((done_count / total_chunks) * 45)
                notify("auto_detect_transcribe", min(60, pct), f"Transcribed speech region {done_count}/{total_chunks}...")

    results.sort(key=lambda x: x[0])
    all_words: List[Dict[str, Any]] = []
    for _, chunk_words in results:
        for w in chunk_words:
            if all_words:
                last_end = all_words[-1]["end"]
                if w["start"] < last_end:
                    overlap_win = [rw for rw in all_words[-10:] if rw["end"] >= w["start"] - 0.5]
                    if any(
                        abs(w["start"] - rw["start"]) < 1.3
                        and (w["key"] == rw["key"] or fuzz.ratio(w["key"], rw["key"]) >= 75)
                        for rw in overlap_win
                    ):
                        continue
                if w["start"] < all_words[-1]["start"] - 0.1:
                    continue
            all_words.append(w)

    return all_words


def _is_sequence_match(keys_slice: List[str], target_keys: List[str], min_ratio: float = 74.0) -> bool:
    if len(keys_slice) != len(target_keys):
        return False
    score = fuzz.ratio(" ".join(keys_slice), " ".join(target_keys))
    return score >= min_ratio


def _tag_preambles_and_salah_phrases(words: List[Dict[str, Any]], index: QuranSearchIndex) -> None:
    """
    Tags Isti'adha, Basmala (when not part of Surah Al-Fatihah 1:1), and Salah phrases
    (Takbir, Tasmee', Ameen) so they serve as segment boundaries rather than false Surah matches.
    """
    n = len(words)
    fatihah_2_keys = [
        e["key"]
        for e in index.surah_words[1][index.ayah_word_ranges[(1, 2)][0] : index.ayah_word_ranges[(1, 2)][1]]
    ]

    i = 0
    while i < n:
        # 1. Check Isti'adha (4-5 words)
        matched_ist = False
        for win_len in (5, 4):
            if i + win_len <= n:
                sl = [words[k]["key"] for k in range(i, i + win_len)]
                if (
                    fuzz.ratio(sl[0], ISTIADHA_KEYS[0]) >= 70
                    and fuzz.ratio(" ".join(sl), " ".join(ISTIADHA_KEYS)) >= 68
                ):
                    for k in range(i, i + win_len):
                        words[k]["role"] = "istiadha"
                    i += win_len
                    matched_ist = True
                    break
        if matched_ist:
            continue

        # 2. Check Basmala (4 words)
        if i + 4 <= n:
            sl = [words[k]["key"] for k in range(i, i + 4)]
            if (
                fuzz.ratio(sl[0], BASMALA_KEYS[0]) >= 75
                and fuzz.ratio(" ".join(sl), " ".join(BASMALA_KEYS)) >= 72
            ):
                # Check if immediately followed by Al-Fatihah Ayah 2 ("الحمد لله رب العالمين")
                is_fatihah_ayah_1 = False
                if i + 7 <= n:
                    next_sl = [words[k]["key"] for k in range(i + 4, min(n, i + 8))]
                    if fuzz.ratio(" ".join(next_sl), " ".join(fatihah_2_keys[: len(next_sl)])) >= 72:
                        is_fatihah_ayah_1 = True

                if not is_fatihah_ayah_1:
                    for k in range(i, i + 4):
                        words[k]["role"] = "basmala"
                    i += 4
                    continue

        # 3. Check isolated Salah phrases (Takbir / Ameen) surrounded by pauses (>1.0s) or boundaries
        prev_gap = (words[i]["start"] - words[i - 1]["end"]) if i > 0 else 99.0
        matched_salah = False
        for phrase in SALAH_PHRASE_SETS:
            plen = len(phrase)
            if i + plen <= n:
                next_gap = (words[i + plen]["start"] - words[i + plen - 1]["end"]) if (i + plen < n) else 99.0
                if prev_gap >= 0.9 or next_gap >= 0.9:
                    sl = [words[k]["key"] for k in range(i, i + plen)]
                    if _is_sequence_match(sl, phrase, min_ratio=82.0):
                        for k in range(i, i + plen):
                            words[k]["role"] = "salah_phrase"
                        i += plen
                        matched_salah = True
                        break
        if matched_salah:
            continue

        i += 1


def _score_window(
    q_words: List[Dict[str, Any]],
    w_start: int,
    w_end: int,
    index: QuranSearchIndex,
) -> Dict[int, Dict[str, Any]]:
    """
    Scores candidate Surahs and Ayahs for q_words[w_start:w_end] using trigram + skipgram + bigram votes.
    Returns: surah -> {"score": float, "ayahs": List[int]}
    """
    surah_scores: Dict[int, float] = defaultdict(float)
    surah_ayah_hits: Dict[int, List[int]] = defaultdict(list)

    for j in range(w_start, w_end):
        k0 = q_words[j]["key"]
        # Trigram
        if j + 2 < w_end:
            k1 = q_words[j + 1]["key"]
            k2 = q_words[j + 2]["key"]
            postings = index.trigram_index.get((k0, k1, k2))
            if postings:
                wt = 1.5 / (len(postings) ** 0.5)
                for s_num, a_num, _ in postings:
                    surah_scores[s_num] += wt
                    surah_ayah_hits[s_num].append(a_num)
                continue

            # 1-word skipgram fallback for single Whisper typos inside a trigram
            skip_postings = index.skipgram_index.get((k0, k2))
            if skip_postings and len(skip_postings) <= 35:
                wt = 0.55 / (len(skip_postings) ** 0.5)
                for s_num, a_num, _ in skip_postings:
                    surah_scores[s_num] += wt
                    surah_ayah_hits[s_num].append(a_num)
                continue

        # Bigram fallback
        if j + 1 < w_end:
            k1 = q_words[j + 1]["key"]
            bi_postings = index.bigram_index.get((k0, k1))
            if bi_postings and len(bi_postings) <= 25:
                wt = 0.45 / (len(bi_postings) ** 0.5)
                for s_num, a_num, _ in bi_postings:
                    surah_scores[s_num] += wt
                    surah_ayah_hits[s_num].append(a_num)

    out: Dict[int, Dict[str, Any]] = {}
    for s_num, sc in surah_scores.items():
        if sc >= 0.8:
            out[s_num] = {"score": sc, "ayahs": surah_ayah_hits[s_num]}
    return out


def _align_run_to_surah(
    run_words: List[Dict[str, Any]],
    surah_num: int,
    min_ayah_hint: int,
    max_ayah_hint: int,
    index: QuranSearchIndex,
    pad_ayahs: int = 3,
) -> Optional[Dict[str, Any]]:
    """
    Runs Needleman-Wunsch DP alignment on a candidate run against Surah[min-pad .. max+pad]
    to extract exact start_ayah, end_ayah, and matched confidence.
    """
    surah_obj = index.all_surahs[surah_num]
    total_ayahs = int(surah_obj["ayah_count"])
    c_start_ayah = max(1, min_ayah_hint - pad_ayahs)
    c_end_ayah = min(total_ayahs, max_ayah_hint + pad_ayahs)

    canon_entries: List[Dict[str, Any]] = []
    for a_num in range(c_start_ayah, c_end_ayah + 1):
        s_idx, e_idx = index.ayah_word_ranges[(surah_num, a_num)]
        canon_entries.extend(index.surah_words[surah_num][s_idx:e_idx])

    N = len(canon_entries)
    M = len(run_words)
    if N == 0 or M == 0:
        return None

    sim_matrix = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        ck = canon_entries[i]["key"]
        for j in range(M):
            tk = run_words[j]["key"]
            if ck == tk:
                sim_matrix[i, j] = 2.0
            elif abs(len(ck) - len(tk)) <= 3:
                r = fuzz.ratio(ck, tk)
                if r >= 75:
                    sim_matrix[i, j] = 1.0 + (r - 75) / 25.0
                elif r >= 55:
                    sim_matrix[i, j] = (r - 55) / 45.0
                else:
                    sim_matrix[i, j] = -1.0
            else:
                sim_matrix[i, j] = -1.0

    dp = needleman_wunsch_dp(sim_matrix, gap_penalty=-0.5)
    pairs = backtrack_alignment(dp, sim_matrix, gap_penalty=-0.5)
    if len(pairs) == 0:
        return None

    ayah_match_counts: Dict[int, int] = defaultdict(int)
    ayah_word_totals: Dict[int, int] = {}
    for a_num in range(c_start_ayah, c_end_ayah + 1):
        s_idx, e_idx = index.ayah_word_ranges[(surah_num, a_num)]
        ayah_word_totals[a_num] = max(1, e_idx - s_idx)

    matched_t_indices: List[int] = []
    for c_idx, t_idx in pairs:
        a_num = canon_entries[c_idx]["ayah"]
        ayah_match_counts[a_num] += 1
        matched_t_indices.append(int(t_idx))

    # Determine valid recited Ayahs (ignore stray edge hits; be stricter on padded edge Ayahs)
    raw_valid = []
    for a_num in range(c_start_ayah, c_end_ayah + 1):
        cnt = ayah_match_counts.get(a_num, 0)
        tot = ayah_word_totals[a_num]
        frac = cnt / float(tot)
        is_padded_edge = a_num < min_ayah_hint or a_num > max_ayah_hint
        if is_padded_edge:
            if (cnt >= 3 and frac >= 0.45) or (tot <= 4 and cnt >= 2 and frac >= 0.65):
                raw_valid.append(a_num)
        else:
            if cnt >= 3 or (cnt >= 2 and frac >= 0.30) or (tot <= 3 and cnt >= 1 and frac >= 0.50):
                raw_valid.append(a_num)

    if not raw_valid:
        return None

    # Keep the densest contiguous cluster (allow at most 1 skipped ayah inside a run)
    clusters: List[List[int]] = [[raw_valid[0]]]
    for a_num in raw_valid[1:]:
        if a_num - clusters[-1][-1] <= 2:
            clusters[-1].append(a_num)
        else:
            clusters.append([a_num])
    best_cluster = max(
        clusters,
        key=lambda cl: sum(ayah_match_counts[a] for a in cl),
    )

    true_start_ayah = min(best_cluster)
    true_end_ayah = max(best_cluster)
    matched_words_total = sum(
        ayah_match_counts[a] for a in range(true_start_ayah, true_end_ayah + 1)
    )
    confidence = min(1.0, matched_words_total / float(max(1, M)))

    if matched_words_total < 4:
        # Allow complete very short Surahs (e.g. Al-Asr, Al-Kawthar) if high match
        expected_total = sum(ayah_word_totals[a] for a in range(true_start_ayah, true_end_ayah + 1))
        if matched_words_total < 3 or (matched_words_total / float(max(1, expected_total))) < 0.7:
            return None

    first_t = min(matched_t_indices)
    last_t = max(matched_t_indices)

    return {
        "surah_number": surah_num,
        "surah_name_ar": surah_obj["surah_name_ar"],
        "surah_name_en": surah_obj["surah_name_en"],
        "start_ayah": true_start_ayah,
        "end_ayah": true_end_ayah,
        "matched_words": matched_words_total,
        "confidence": round(confidence, 3),
        "first_word_orig_idx": run_words[first_t]["orig_idx"],
        "last_word_orig_idx": run_words[last_t]["orig_idx"],
        "first_sec": run_words[first_t]["start"],
        "last_sec": run_words[last_t]["end"],
    }


def _detect_segments_from_words(
    spoken_words: List[Dict[str, Any]],
    total_duration_sec: float,
    index: QuranSearchIndex,
) -> List[Dict[str, Any]]:
    """
    Discovers single or multiple (jump-cut / Jumu'ah) Quranic recitation segments
    across the word stream.
    """
    if not spoken_words:
        return []

    _tag_preambles_and_salah_phrases(spoken_words, index)

    q_words: List[Dict[str, Any]] = []
    for orig_idx, w in enumerate(spoken_words):
        if w["role"] == "quran":
            entry = dict(w)
            entry["orig_idx"] = orig_idx
            q_words.append(entry)

    if len(q_words) < 3:
        return []

    # Step 1: Sliding window voting over q_words (breaking windows across hard pauses/separators)
    WIN = 9
    STRIDE = 2
    windows: List[Dict[str, Any]] = []

    i = 0
    while i < len(q_words):
        w_end = min(len(q_words), i + WIN)
        # Do not let a single voting window span a non-Quranic separator or >6s gap
        for k in range(i + 1, w_end):
            gap_t = q_words[k]["start"] - q_words[k - 1]["end"]
            has_sep = any(
                spoken_words[oi]["role"] in ("basmala", "istiadha", "salah_phrase")
                for oi in range(q_words[k - 1]["orig_idx"] + 1, q_words[k]["orig_idx"])
            )
            if gap_t >= 5.0 or has_sep:
                w_end = k
                break

        if w_end - i < 2 and i + 2 <= len(q_words):
            i += 1
            continue

        scores = _score_window(q_words, i, w_end, index)
        best_surah = None
        best_score = 0.0
        best_ayahs: List[int] = []
        if scores:
            best_surah = max(scores.keys(), key=lambda s: scores[s]["score"])
            best_score = scores[best_surah]["score"]
            best_ayahs = scores[best_surah]["ayahs"]

        windows.append({
            "q_start": i,
            "q_end": w_end,
            "surah": best_surah,
            "score": best_score,
            "scores": scores,
            "ayahs": best_ayahs,
            "start_sec": q_words[i]["start"],
            "end_sec": q_words[w_end - 1]["end"],
        })
        if w_end == len(q_words):
            break
        i += STRIDE

    if not windows:
        return []

    # Smooth isolated single-window blips between identical strong neighbors
    for idx in range(1, len(windows) - 1):
        prev_s = windows[idx - 1]["surah"]
        next_s = windows[idx + 1]["surah"]
        cur_s = windows[idx]["surah"]
        if prev_s is not None and prev_s == next_s and cur_s != prev_s:
            # Keep current window only if it has very high independent evidence
            if windows[idx]["score"] < 4.5 or prev_s in windows[idx]["scores"]:
                windows[idx]["surah"] = prev_s
                if prev_s in windows[idx]["scores"]:
                    windows[idx]["ayahs"] = windows[idx]["scores"][prev_s]["ayahs"]

    # Step 2: Merge compatible windows into contiguous Surah/Ayah runs
    def _pick_cluster_ayah(ayah_list: List[int], prefer_near: Optional[int] = None) -> int:
        if not ayah_list:
            return prefer_near or 1
        counts: Dict[int, int] = defaultdict(int)
        for a in ayah_list:
            counts[a] += 1
        if prefer_near is not None:
            near = [a for a in ayah_list if (prefer_near - 3) <= a <= (prefer_near + 8)]
            if near:
                return max(set(near), key=lambda a: (counts[a], -abs(a - prefer_near)))
        # Mode of ayah_list (with neighbor support)
        return max(set(ayah_list), key=lambda a: counts[a] + 0.5 * counts.get(a - 1, 0) + 0.5 * counts.get(a + 1, 0))

    runs: List[Dict[str, Any]] = []
    cur_run: Optional[Dict[str, Any]] = None

    for w in windows:
        scores = w["scores"]
        if not scores:
            continue

        s_num = w["surah"]
        # Continuity preference: if current run's Surah has solid support in this window
        # at a compatible Ayah (prevents shared Quranic phrases from splitting a Surah),
        # prefer continuing cur_run["surah"].
        if cur_run is not None and cur_run["surah"] in scores:
            cur_s = cur_run["surah"]
            cur_sc = scores[cur_s]["score"]
            cand_ayah = _pick_cluster_ayah(scores[cur_s]["ayahs"], prefer_near=cur_run["last_med_ayah"])
            if cur_sc >= max(1.2, w["score"] * 0.55) and (cur_run["min_ayah"] - 3) <= cand_ayah <= (cur_run["max_ayah"] + 8):
                s_num = cur_s

        if s_num is None:
            continue

        s_ayahs = scores[s_num]["ayahs"] if s_num in scores else w["ayahs"]
        prefer = cur_run["last_med_ayah"] if (cur_run is not None and cur_run["surah"] == s_num) else None
        med_ayah = _pick_cluster_ayah(s_ayahs, prefer_near=prefer)

        if cur_run is None:
            cur_run = {
                "surah": s_num,
                "q_start": w["q_start"],
                "q_end": w["q_end"],
                "min_ayah": med_ayah,
                "max_ayah": med_ayah,
                "last_med_ayah": med_ayah,
                "end_sec": w["end_sec"],
            }
            continue

        # Check if there is a Basmala / Isti'adha / Takbir or large gap between cur_run and w
        prev_last_orig = q_words[max(0, cur_run["q_end"] - 1)]["orig_idx"]
        next_first_orig = q_words[w["q_start"]]["orig_idx"]
        has_preamble_sep = any(
            spoken_words[oi]["role"] in ("basmala", "istiadha", "salah_phrase")
            for oi in range(prev_last_orig + 1, next_first_orig)
        )
        time_gap = w["start_sec"] - cur_run["end_sec"]

        ayah_jump_ok = (cur_run["min_ayah"] - 3) <= med_ayah <= (cur_run["max_ayah"] + 8)
        if (
            s_num == cur_run["surah"]
            and not has_preamble_sep
            and time_gap < 14.0
            and ayah_jump_ok
        ):
            cur_run["q_end"] = max(cur_run["q_end"], w["q_end"])
            cur_run["min_ayah"] = min(cur_run["min_ayah"], med_ayah)
            cur_run["max_ayah"] = max(cur_run["max_ayah"], med_ayah)
            cur_run["last_med_ayah"] = med_ayah
            cur_run["end_sec"] = max(cur_run["end_sec"], w["end_sec"])
        else:
            runs.append(cur_run)
            cur_run = {
                "surah": s_num,
                "q_start": w["q_start"],
                "q_end": w["q_end"],
                "min_ayah": med_ayah,
                "max_ayah": med_ayah,
                "last_med_ayah": med_ayah,
                "end_sec": w["end_sec"],
            }

    if cur_run is not None:
        runs.append(cur_run)

    # Expand run boundaries slightly without crossing any separator or >=4s gap;
    # Step 3 also enforces non-overlap via verified[-1]["last_word_orig_idx"].
    for r in runs:
        for _ in range(4):
            if r["q_start"] <= 0:
                break
            prev_q = r["q_start"] - 1
            if (q_words[r["q_start"]]["start"] - q_words[prev_q]["end"]) >= 4.0:
                break
            if any(
                spoken_words[oi]["role"] in ("basmala", "istiadha", "salah_phrase")
                for oi in range(q_words[prev_q]["orig_idx"] + 1, q_words[r["q_start"]]["orig_idx"])
            ):
                break
            r["q_start"] = prev_q

        for _ in range(3):
            if r["q_end"] >= len(q_words):
                break
            last_q = r["q_end"] - 1
            next_q = r["q_end"]
            if (q_words[next_q]["start"] - q_words[last_q]["end"]) >= 4.0:
                break
            if any(
                spoken_words[oi]["role"] in ("basmala", "istiadha", "salah_phrase")
                for oi in range(q_words[last_q]["orig_idx"] + 1, q_words[next_q]["orig_idx"])
            ):
                break
            r["q_end"] += 1

    # Step 3: Verify & refine exact Ayah ranges via DP alignment
    verified: List[Dict[str, Any]] = []
    for r in runs:
        min_q_allowed = 0
        if verified:
            prev_last_orig = verified[-1]["last_word_orig_idx"]
            while min_q_allowed < len(q_words) and q_words[min_q_allowed]["orig_idx"] <= prev_last_orig:
                min_q_allowed += 1
        q_s = max(min_q_allowed, r["q_start"])
        if q_s >= r["q_end"]:
            continue
        slice_q = q_words[q_s : r["q_end"]]
        aligned = _align_run_to_surah(
            run_words=slice_q,
            surah_num=r["surah"],
            min_ayah_hint=r["min_ayah"],
            max_ayah_hint=r["max_ayah"],
            index=index,
            pad_ayahs=3,
        )
        if not aligned:
            continue

        # Merge consecutive verified segments if they ended up being adjacent Ayahs of the same Surah with no preamble sep
        if verified:
            prev = verified[-1]
            has_sep_between = any(
                spoken_words[oi]["role"] in ("basmala", "istiadha", "salah_phrase")
                for oi in range(prev["last_word_orig_idx"] + 1, aligned["first_word_orig_idx"])
            )
            if (
                prev["surah_number"] == aligned["surah_number"]
                and not has_sep_between
                and (aligned["first_sec"] - prev["last_sec"]) < 12.0
                and prev["end_ayah"] - 2 <= aligned["start_ayah"] <= prev["end_ayah"] + 2
            ):
                prev["end_ayah"] = max(prev["end_ayah"], aligned["end_ayah"])
                prev["last_word_orig_idx"] = aligned["last_word_orig_idx"]
                prev["last_sec"] = aligned["last_sec"]
                prev["matched_words"] += aligned["matched_words"]
                prev["confidence"] = round((prev["confidence"] + aligned["confidence"]) / 2.0, 3)
                continue

        verified.append(aligned)

    # Step 3.5: Collapse short false-split "sandwich" segments caused by verbatim verses shared across Surahs
    # e.g. Surah 10:10-16 -> brief 6-word match in Surah 6:21 -> Surah 10:17-20
    changed = True
    while changed and len(verified) >= 3:
        changed = False
        for k in range(1, len(verified) - 1):
            left = verified[k - 1]
            mid = verified[k]
            right = verified[k + 1]
            if (
                left["surah_number"] == right["surah_number"]
                and mid["surah_number"] != left["surah_number"]
                and mid["matched_words"] <= 18
                and left["end_ayah"] - 1 <= right["start_ayah"] <= left["end_ayah"] + 4
            ):
                has_sep = any(
                    spoken_words[oi]["role"] in ("basmala", "istiadha", "salah_phrase")
                    for oi in range(left["last_word_orig_idx"] + 1, right["first_word_orig_idx"])
                )
                if not has_sep and (right["first_sec"] - left["last_sec"]) < 25.0:
                    # Re-align the combined span against left["surah_number"]
                    span_q = [
                        qw for qw in q_words
                        if left["first_word_orig_idx"] <= qw["orig_idx"] <= right["last_word_orig_idx"]
                    ]
                    realigned = _align_run_to_surah(
                        run_words=span_q,
                        surah_num=left["surah_number"],
                        min_ayah_hint=left["start_ayah"],
                        max_ayah_hint=right["end_ayah"],
                        index=index,
                        pad_ayahs=1,
                    )
                    if realigned and realigned["confidence"] >= 0.75:
                        verified[k - 1 : k + 2] = [realigned]
                        changed = True
                        break

    # Step 4: Attach Isti'adha / Basmala preambles and build final time bounds
    final_segments: List[Dict[str, Any]] = []
    for idx, seg in enumerate(verified):
        prev_orig_limit = verified[idx - 1]["last_word_orig_idx"] + 1 if idx > 0 else 0
        prev_sec_limit = verified[idx - 1]["last_sec"] + 0.15 if idx > 0 else 0.0
        next_sec_limit = verified[idx + 1]["first_sec"] - 0.15 if idx + 1 < len(verified) else total_duration_sec

        has_istiadha = False
        has_basmala = False
        seg_start_sec = seg["first_sec"]

        # Look immediately before first_word_orig_idx (within 15s) for preambles
        for oi in range(seg["first_word_orig_idx"] - 1, prev_orig_limit - 1, -1):
            w = spoken_words[oi]
            if seg["first_sec"] - w["start"] > 15.0:
                break
            if w["role"] == "salah_phrase":
                break
            if w["role"] == "basmala":
                if seg["surah_number"] > 1 or seg["start_ayah"] > 1:
                    has_basmala = True
                    seg_start_sec = min(seg_start_sec, w["start"])
            elif w["role"] == "istiadha":
                has_istiadha = True
                seg_start_sec = min(seg_start_sec, w["start"])

        # Gentle padding without overlapping neighbor segments
        if idx == 0 and seg_start_sec <= 1.2:
            padded_start = 0.0
        else:
            padded_start = max(prev_sec_limit, round(seg_start_sec - 0.35, 2))

        # Allow generous trailing buffer for final madd decay without crossing into next segment
        if idx == len(verified) - 1 and (total_duration_sec - seg["last_sec"]) <= 8.0:
            padded_end = total_duration_sec
        else:
            padded_end = min(total_duration_sec, next_sec_limit, round(seg["last_sec"] + 1.5, 2))
        if padded_end <= padded_start:
            padded_end = min(total_duration_sec, round(seg["last_sec"] + 0.5, 2))

        surah_num = seg["surah_number"]
        s_ayah = seg["start_ayah"]
        e_ayah = seg["end_ayah"]
        label = (
            f"Segment {idx + 1}: Surah {seg['surah_name_en']} ({surah_num}:{s_ayah}–{e_ayah})"
            if len(verified) > 1
            else f"Surah {seg['surah_name_en']} ({surah_num}:{s_ayah}–{e_ayah})"
        )

        final_segments.append({
            "segment_id": idx + 1,
            "label": label,
            "surah_number": surah_num,
            "surah_name_ar": seg["surah_name_ar"],
            "surah_name_en": seg["surah_name_en"],
            "start_ayah": s_ayah,
            "end_ayah": e_ayah,
            "start_sec": round(padded_start, 2),
            "end_sec": round(padded_end, 2),
            "has_istiadha": has_istiadha,
            "has_basmala": has_basmala,
            "confidence": seg["confidence"],
            "matched_words": seg["matched_words"],
        })

    return final_segments


def detect_recitation_segments(
    normalized_wav_path: str,
    model_choice: str = "cohere-2b",
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Automatically identifies Surah(s), Ayah ranges, preambles, and cut timestamps
    in any continuous or jump-cut / Jumu'ah Salah recording across all 114 Surahs.
    """
    def notify(stage: str, percent: int, msg: str):
        if progress_callback:
            progress_callback({"stage": stage, "percent": percent, "message": msg})
        logger.info(f"[{percent}%] ({stage}): {msg}")

    notify("auto_detect_init", 5, "Loading full 114-Surah Quran index...")
    index = get_quran_search_index()

    req_model = resolve_model_choice(model_choice)
    model_info = AVAILABLE_MODELS.get(req_model, AVAILABLE_MODELS["tarteel-base"])
    notify("auto_detect_model", 10, f"Loading {model_info['name']} on {DEVICE.upper()} ({COMPUTE_TYPE})...")
    whisper_model = get_alignment_model(req_model)
    actual_model = getattr(whisper_model, "model_name", req_model)

    audio_np, sr = sf.read(normalized_wav_path, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    total_dur = len(audio_np) / float(sr)

    spoken_words = _transcribe_full_stream(audio_np, sr, whisper_model, notify=notify)
    notify("auto_detect_match", 70, f"Matching {len(spoken_words)} transcribed words across 6,236 Quran Ayahs...")

    segments = _detect_segments_from_words(spoken_words, total_dur, index)
    recommended_mode = "salat_jammat" if len(segments) > 1 else "single"

    if segments:
        desc_parts = [
            f"Surah {s['surah_name_en']} ({s['surah_number']}:{s['start_ayah']}–{s['end_ayah']})"
            for s in segments
        ]
        summary = f"Detected {len(segments)} recitation segment(s): " + " → ".join(desc_parts)
    else:
        summary = "No confident Quran recitation segments detected. Please select Surah manually."

    notify("auto_detect_done", 100, summary)

    return {
        "recommended_mode": recommended_mode,
        "segments_count": len(segments),
        "segments": segments,
        "duration_sec": round(total_dur, 3),
        "transcribed_words_count": len(spoken_words),
        "summary": summary,
        "model_choice": actual_model,
    }
