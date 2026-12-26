# Mac Mini M4 Timestamp Extraction Guide

This guide covers moving the compressed 48 kbps mono AAC-LC recitations to your **Mac Mini M4**, running word-by-word forced alignment with [extract_recitation_timestamps.py](../scripts/extract_recitation_timestamps.py), and exporting bundles ready for **Al Quran v3**.

---

## 1. Clone the Repo & Transfer Compressed Audio

`*.m4a` and `models/` are ignored in `.gitignore`, so after cloning the repository on your Mac Mini M4, transfer `recitation/audio_compressed/aac_48k/` (`~12.37 GB` decimal across all 20 reciters) over SSH/LAN or an external drive:

```bash
# On Mac Mini M4:
git clone <your-repo-url> recitation_proccessor
cd recitation_proccessor

# Copy compressed audio from your Linux laptop (replace <laptop-ip> and <user>):
mkdir -p recitation/audio_compressed
rsync -avh --progress <user>@<laptop-ip>:/home/ismail/dev/recitation_proccessor/recitation/audio_compressed/aac_48k/ \
  recitation/audio_compressed/aac_48k/
```

Verify all 20 reciter folders (`2,280` `.m4a` files) arrived cleanly:

```bash
find recitation/audio_compressed/aac_48k -name "*.m4a" | wc -l   # Expected: 2280
```

---

## 2. One-Time Mac Mini M4 Setup

Install `ffmpeg`, run `./setup.sh`, ensure `numba` and `psutil` are installed in `.venv`, and pre-cache all 114 surahs so the batch run works offline without hitting external APIs:

```bash
brew install ffmpeg
./setup.sh
.venv/bin/pip install numba psutil
.venv/bin/python -u scripts/extract_recitation_timestamps.py --prefetch-quran --reciter alafasy --surahs 1 --threads 10
```

> **Note:** On first run, `tarteel-base` (`tarteel-ai/whisper-base-ar-quran`, 74M params) is converted to CTranslate2 INT8 under `models/tarteel_base_ct2_int8/`. On Apple M4 (10-core CPU), `--threads 10` runs **5 parallel CTranslate2 workers × 2 threads**.

---

## 3. Running Timestamp Extraction

Wrap long runs with `caffeinate -i` so macOS does not sleep mid-batch.

```bash
# 1. Quick test on Surah 1 & 114 for Alafasy:
.venv/bin/python -u scripts/extract_recitation_timestamps.py --reciter alafasy --surahs 1,114 --threads 10

# 2. Top 15 reciters (fits Cloudflare R2 10 GB free tier at 9.270 GB decimal):
caffeinate -i .venv/bin/python -u scripts/extract_recitation_timestamps.py --reciter 1-15 --threads 10

# 3. All 20 reciters:
caffeinate -i .venv/bin/python -u scripts/extract_recitation_timestamps.py --threads 10

# 4. Resume after Ctrl+C / reboot (automatically skips valid completed surah JSONs):
caffeinate -i .venv/bin/python -u scripts/extract_recitation_timestamps.py --threads 10

# 5. Re-export Al Quran v3 .json / .json.txt bundles only (no re-alignment):
.venv/bin/python -u scripts/extract_recitation_timestamps.py --export-only
```

---

## 4. Output Structure & Al Quran v3 Compatibility

Each reciter outputs to `recitation/timestamps/<slug>/`:

```text
recitation/timestamps/<slug>/
├── surahs/
│   ├── surah_001.json          # Full raw alignment (ayahs + words + preamble)
│   └── ...
├── surah_segments.json         # Keyed "surah:ayah", surah-absolute [wordNum, startMs, endMs]
├── surah_segments.json.txt     # BZip2 + Base64 compressed (decodeBZip2String)
├── ayah_segments.json          # Keyed "surah:ayah", ayah-relative [wordNum, startMs, endMs]
├── ayah_segments.json.txt      # BZip2 + Base64 compressed (decodeBZip2String)
└── surahs_meta.json            # Per-surah duration, ayah count, preamble & audio filename
```

### Key Integration Notes for `al_quran_v3`
1. **Exact Word Indexing**: Word counts are reconciled against [data/al_quran_v3_word_counts.json](../data/al_quran_v3_word_counts.json) (extracted from `QPC_Hafs_Tajweed_Compress.json`), guaranteeing 1-based word indices `1..N` match `al_quran_v3`'s `"$ayahKey:${index + 1}"` highlighting key.
2. **BZip2 + Base64 Format**: Both `.json.txt` files match `decodeBZip2String` in `lib/src/core/utils/encode_decode.dart` and can be downloaded directly via `SegmentedResourcesManager`.
3. **Full-Surah vs. Ayah-by-Ayah Playback**:
   - `ayah_segments.json.txt` provides ayah-relative `[wordNum, startMs, endMs]` offsets (drop-in for `ClippingAudioSource` or per-ayah audio).
   - `surah_segments.json.txt` provides surah-absolute `[wordNum, startMs, endMs]` offsets plus `start_ms` / `end_ms` / `duration` per ayah if you play a single full-surah `.m4a` file directly.
4. **App Updates Needed Later**: Support `.m4a` URLs/cache extensions alongside `.mp3` in `audio_player_manager.dart` and `audio_functions.dart`, and clamp the playback speed floor to `0.75x` in `audio_settings.dart`.
