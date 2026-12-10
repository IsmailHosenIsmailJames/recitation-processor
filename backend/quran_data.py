import os
import re
import json
import logging
import requests
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLED_CACHE_FILE = os.path.join(BASE_DIR, "data", "quran_uthmani_cache.json")
DATA_ROOT = os.environ.get("RECITATION_DATA_DIR") or BASE_DIR
CACHE_DIR = os.path.join(DATA_ROOT, "data")
CACHE_FILE = os.path.join(CACHE_DIR, "quran_uthmani_cache.json")

# Metadata for all 114 Surahs
SURAH_METADATA = [
    {"number": 1, "name_ar": "الفاتحة", "name_en": "Al-Fatihah", "ayah_count": 7},
    {"number": 2, "name_ar": "البقرة", "name_en": "Al-Baqarah", "ayah_count": 286},
    {"number": 3, "name_ar": "آل عمران", "name_en": "Ali 'Imran", "ayah_count": 200},
    {"number": 4, "name_ar": "النساء", "name_en": "An-Nisa", "ayah_count": 176},
    {"number": 5, "name_ar": "المائدة", "name_en": "Al-Ma'idah", "ayah_count": 120},
    {"number": 6, "name_ar": "الأنعام", "name_en": "Al-An'am", "ayah_count": 165},
    {"number": 7, "name_ar": "الأعراف", "name_en": "Al-A'raf", "ayah_count": 206},
    {"number": 8, "name_ar": "الأنفال", "name_en": "Al-Anfal", "ayah_count": 75},
    {"number": 9, "name_ar": "التوبة", "name_en": "At-Tawbah", "ayah_count": 129},
    {"number": 10, "name_ar": "يونس", "name_en": "Yunus", "ayah_count": 109},
    {"number": 11, "name_ar": "هود", "name_en": "Hud", "ayah_count": 123},
    {"number": 12, "name_ar": "يوسف", "name_en": "Yusuf", "ayah_count": 111},
    {"number": 13, "name_ar": "الرعد", "name_en": "Ar-Ra'd", "ayah_count": 43},
    {"number": 14, "name_ar": "إبراهيم", "name_en": "Ibrahim", "ayah_count": 52},
    {"number": 15, "name_ar": "الحجر", "name_en": "Al-Hijr", "ayah_count": 99},
    {"number": 16, "name_ar": "النحل", "name_en": "An-Nahl", "ayah_count": 128},
    {"number": 17, "name_ar": "الإسراء", "name_en": "Al-Isra", "ayah_count": 111},
    {"number": 18, "name_ar": "الكهف", "name_en": "Al-Kahf", "ayah_count": 110},
    {"number": 19, "name_ar": "مريم", "name_en": "Maryam", "ayah_count": 98},
    {"number": 20, "name_ar": "طه", "name_en": "Ta-Ha", "ayah_count": 135},
    {"number": 21, "name_ar": "الأنبياء", "name_en": "Al-Anbiya", "ayah_count": 112},
    {"number": 22, "name_ar": "الحج", "name_en": "Al-Hajj", "ayah_count": 78},
    {"number": 23, "name_ar": "المؤمنون", "name_en": "Al-Mu'minun", "ayah_count": 118},
    {"number": 24, "name_ar": "النور", "name_en": "An-Nur", "ayah_count": 64},
    {"number": 25, "name_ar": "الفرقان", "name_en": "Al-Furqan", "ayah_count": 77},
    {"number": 26, "name_ar": "الشعراء", "name_en": "Ash-Shu'ara", "ayah_count": 227},
    {"number": 27, "name_ar": "النمل", "name_en": "An-Naml", "ayah_count": 93},
    {"number": 28, "name_ar": "القصص", "name_en": "Al-Qasas", "ayah_count": 88},
    {"number": 29, "name_ar": "العنكبوت", "name_en": "Al-'Ankabut", "ayah_count": 69},
    {"number": 30, "name_ar": "الروم", "name_en": "Ar-Rum", "ayah_count": 60},
    {"number": 31, "name_ar": "لقمان", "name_en": "Luqman", "ayah_count": 34},
    {"number": 32, "name_ar": "السجدة", "name_en": "As-Sajdah", "ayah_count": 30},
    {"number": 33, "name_ar": "الأحزاب", "name_en": "Al-Ahzab", "ayah_count": 73},
    {"number": 34, "name_ar": "سبأ", "name_en": "Saba", "ayah_count": 54},
    {"number": 35, "name_ar": "فاطر", "name_en": "Fatir", "ayah_count": 45},
    {"number": 36, "name_ar": "يس", "name_en": "Ya-Sin", "ayah_count": 83},
    {"number": 37, "name_ar": "الصافات", "name_en": "As-Saffat", "ayah_count": 182},
    {"number": 38, "name_ar": "ص", "name_en": "Sad", "ayah_count": 88},
    {"number": 39, "name_ar": "الزمر", "name_en": "Az-Zumar", "ayah_count": 75},
    {"number": 40, "name_ar": "غافر", "name_en": "Ghafir", "ayah_count": 85},
    {"number": 41, "name_ar": "فصلت", "name_en": "Fussilat", "ayah_count": 54},
    {"number": 42, "name_ar": "الشورى", "name_en": "Ash-Shura", "ayah_count": 53},
    {"number": 43, "name_ar": "الزخرف", "name_en": "Az-Zukhruf", "ayah_count": 89},
    {"number": 44, "name_ar": "الدخان", "name_en": "Ad-Dukhan", "ayah_count": 59},
    {"number": 45, "name_ar": "الجاثية", "name_en": "Al-Jathiyah", "ayah_count": 37},
    {"number": 46, "name_ar": "الأحقاف", "name_en": "Al-Ahqaf", "ayah_count": 35},
    {"number": 47, "name_ar": "محمد", "name_en": "Muhammad", "ayah_count": 38},
    {"number": 48, "name_ar": "الفتح", "name_en": "Al-Fath", "ayah_count": 29},
    {"number": 49, "name_ar": "الحجرات", "name_en": "Al-Hujurat", "ayah_count": 18},
    {"number": 50, "name_ar": "ق", "name_en": "Qaf", "ayah_count": 45},
    {"number": 51, "name_ar": "الذاريات", "name_en": "Adh-Dhariyat", "ayah_count": 60},
    {"number": 52, "name_ar": "الطور", "name_en": "At-Tur", "ayah_count": 49},
    {"number": 53, "name_ar": "النجم", "name_en": "An-Najm", "ayah_count": 62},
    {"number": 54, "name_ar": "القمر", "name_en": "Al-Qamar", "ayah_count": 55},
    {"number": 55, "name_ar": "الرحمن", "name_en": "Ar-Rahman", "ayah_count": 78},
    {"number": 56, "name_ar": "الواقعة", "name_en": "Al-Waqi'ah", "ayah_count": 96},
    {"number": 57, "name_ar": "الحديد", "name_en": "Al-Hadid", "ayah_count": 29},
    {"number": 58, "name_ar": "المجادلة", "name_en": "Al-Mujadila", "ayah_count": 22},
    {"number": 59, "name_ar": "الحشر", "name_en": "Al-Hashr", "ayah_count": 24},
    {"number": 60, "name_ar": "الممتحنة", "name_en": "Al-Mumtahanah", "ayah_count": 13},
    {"number": 61, "name_ar": "الصف", "name_en": "As-Saff", "ayah_count": 14},
    {"number": 62, "name_ar": "الجمعة", "name_en": "Al-Jumu'ah", "ayah_count": 11},
    {"number": 63, "name_ar": "المنافقون", "name_en": "Al-Munafiqun", "ayah_count": 11},
    {"number": 64, "name_ar": "التغابن", "name_en": "At-Taghabun", "ayah_count": 18},
    {"number": 65, "name_ar": "الطلاق", "name_en": "At-Talaq", "ayah_count": 12},
    {"number": 66, "name_ar": "التحريم", "name_en": "At-Tahrim", "ayah_count": 12},
    {"number": 67, "name_ar": "الملك", "name_en": "Al-Mulk", "ayah_count": 30},
    {"number": 68, "name_ar": "القلم", "name_en": "Al-Qalam", "ayah_count": 52},
    {"number": 69, "name_ar": "الحاقة", "name_en": "Al-Haqqah", "ayah_count": 52},
    {"number": 70, "name_ar": "المعارج", "name_en": "Al-Ma'arij", "ayah_count": 44},
    {"number": 71, "name_ar": "نوح", "name_en": "Nuh", "ayah_count": 28},
    {"number": 72, "name_ar": "الجن", "name_en": "Al-Jinn", "ayah_count": 28},
    {"number": 73, "name_ar": "المزمل", "name_en": "Al-Muzzammil", "ayah_count": 20},
    {"number": 74, "name_ar": "المدثر", "name_en": "Al-Muddaththir", "ayah_count": 56},
    {"number": 75, "name_ar": "القيامة", "name_en": "Al-Qiyamah", "ayah_count": 40},
    {"number": 76, "name_ar": "الإنسان", "name_en": "Al-Insan", "ayah_count": 31},
    {"number": 77, "name_ar": "المرسلات", "name_en": "Al-Mursalat", "ayah_count": 50},
    {"number": 78, "name_ar": "النبأ", "name_en": "An-Naba", "ayah_count": 40},
    {"number": 79, "name_ar": "النازعات", "name_en": "An-Nazi'at", "ayah_count": 46},
    {"number": 80, "name_ar": "عبس", "name_en": "'Abasa", "ayah_count": 42},
    {"number": 81, "name_ar": "التكوير", "name_en": "At-Takwir", "ayah_count": 29},
    {"number": 82, "name_ar": "الانفطار", "name_en": "Al-Infitar", "ayah_count": 19},
    {"number": 83, "name_ar": "المطففين", "name_en": "Al-Mutaffifin", "ayah_count": 36},
    {"number": 84, "name_ar": "الانشقاق", "name_en": "Al-Inshiqaq", "ayah_count": 25},
    {"number": 85, "name_ar": "البروج", "name_en": "Al-Buruj", "ayah_count": 22},
    {"number": 86, "name_ar": "الطارق", "name_en": "At-Tariq", "ayah_count": 17},
    {"number": 87, "name_ar": "الأعلى", "name_en": "Al-A'la", "ayah_count": 19},
    {"number": 88, "name_ar": "الغاشية", "name_en": "Al-Ghashiyah", "ayah_count": 26},
    {"number": 89, "name_ar": "الفجر", "name_en": "Al-Fajr", "ayah_count": 30},
    {"number": 90, "name_ar": "البلد", "name_en": "Al-Balad", "ayah_count": 20},
    {"number": 91, "name_ar": "الشمس", "name_en": "Ash-Shams", "ayah_count": 15},
    {"number": 92, "name_ar": "الليل", "name_en": "Al-Layl", "ayah_count": 21},
    {"number": 93, "name_ar": "الضحى", "name_en": "Ad-Duhaa", "ayah_count": 11},
    {"number": 94, "name_ar": "الشرح", "name_en": "Ash-Sharh", "ayah_count": 8},
    {"number": 95, "name_ar": "التين", "name_en": "At-Tin", "ayah_count": 8},
    {"number": 96, "name_ar": "العلق", "name_en": "Al-'Alaq", "ayah_count": 19},
    {"number": 97, "name_ar": "القدر", "name_en": "Al-Qadr", "ayah_count": 5},
    {"number": 98, "name_ar": "البينة", "name_en": "Al-Bayyinah", "ayah_count": 8},
    {"number": 99, "name_ar": "الزلزلة", "name_en": "Az-Zalzalah", "ayah_count": 8},
    {"number": 100, "name_ar": "العاديات", "name_en": "Al-'Adiyat", "ayah_count": 11},
    {"number": 101, "name_ar": "القارعة", "name_en": "Al-Qari'ah", "ayah_count": 11},
    {"number": 102, "name_ar": "التكاثر", "name_en": "At-Takathur", "ayah_count": 8},
    {"number": 103, "name_ar": "العصر", "name_en": "Al-'Asr", "ayah_count": 3},
    {"number": 104, "name_ar": "الهمزة", "name_en": "Al-Humazah", "ayah_count": 9},
    {"number": 105, "name_ar": "الفيل", "name_en": "Al-Fil", "ayah_count": 5},
    {"number": 106, "name_ar": "قريش", "name_en": "Quraysh", "ayah_count": 4},
    {"number": 107, "name_ar": "الماعون", "name_en": "Al-Ma'un", "ayah_count": 7},
    {"number": 108, "name_ar": "الكوثر", "name_en": "Al-Kawthar", "ayah_count": 3},
    {"number": 109, "name_ar": "الكافرون", "name_en": "Al-Kafirun", "ayah_count": 6},
    {"number": 110, "name_ar": "النصر", "name_en": "An-Nasr", "ayah_count": 3},
    {"number": 111, "name_ar": "المسد", "name_en": "Al-Masad", "ayah_count": 5},
    {"number": 112, "name_ar": "الإخلاص", "name_en": "Al-Ikhlas", "ayah_count": 4},
    {"number": 113, "name_ar": "الفلق", "name_en": "Al-Falaq", "ayah_count": 5},
    {"number": 114, "name_ar": "الناس", "name_en": "An-Nas", "ayah_count": 6}
]

# Arabic diacritics and Quranic annotations pattern for normalization
ARABIC_DIACRITICS = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)

# Quranic stop marks, section marks, and annotations that should not form standalone words
WAQF_AND_ANNOTATION_CHARS = set("ۖۗۘۙۚۛۜ۞\u06D6\u06D7\u06D8\u06D9\u06DA\u06DB\u06DC\u06DD\u06DE")

def tokenize_uthmani_words(raw_text: str) -> List[str]:
    """
    Tokenizes canonical Uthmani text into individual spoken words.
    Attaches floating Waqf marks (ۚ, ۖ, ۗ, etc.) to the preceding word,
    and attaches prefix marks (like ۞) to the following word.
    Ensures that non-spoken symbols never become independent word tokens.
    """
    raw_tokens = raw_text.split()
    merged: List[str] = []
    
    for token in raw_tokens:
        is_annotation = all(ch in WAQF_AND_ANNOTATION_CHARS for ch in token)
        if is_annotation:
            if token == "۞" or not merged:
                merged.append(token)
            else:
                merged[-1] = f"{merged[-1]} {token}"
        else:
            if merged and all(ch in WAQF_AND_ANNOTATION_CHARS for ch in merged[-1]):
                prefix = merged.pop()
                merged.append(f"{prefix} {token}")
            else:
                merged.append(token)
                
    return merged

def normalize_arabic(text: str) -> str:
    """
    Strips Tashkeel/diacritics, Maddah, Waslah, and normalizes Alef/Yaa variants
    specifically for fuzzy phonetic/Levenshtein matching.
    Leaves original characters elsewhere untouched.
    """
    if not text:
        return ""
    # Remove BOM if present
    text = text.replace("\ufeff", "")
    # Remove diacritics
    text = ARABIC_DIACRITICS.sub("", text)
    # Remove tatweel (kashida)
    text = text.replace("\u0640", "")
    # Normalize Alef variants
    text = re.sub(r"[إأآٱ]", "ا", text)
    # Normalize Alif Maqsura to Yaa
    text = text.replace("ى", "ي")
    # Normalize Ta Marbuta to Haa
    text = text.replace("ة", "ه")
    # Collapse whitespace
    text = " ".join(text.split())
    return text.strip()

def get_surah_list() -> List[Dict[str, Any]]:
    """Returns metadata list of all 114 Surahs."""
    return SURAH_METADATA

def _load_cache() -> Dict[str, Any]:
    for path in (CACHE_FILE, BUNDLED_CACHE_FILE):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Error reading cache file {path}: {e}")
    return {}

_ALL_SURAHS_MEM_CACHE: Optional[Dict[int, Dict[str, Any]]] = None

def _save_cache(cache_data: Dict[str, Any]):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, ensure_ascii=False, indent=2)

def _build_surah_obj(surah_number: int, data: Dict[str, Any]) -> Dict[str, Any]:
    ayahs = []
    basmala_prefix = "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ"
    for ayah in data.get("ayahs", []):
        num = ayah.get("numberInSurah")
        raw_text = ayah.get("text", "").strip().replace("\ufeff", "")
        # For Surahs other than Al-Faatiha (1), the API prepends Basmala to Ayah 1.
        # Strip it so Ayah 1 contains the true canonical Ayah text (e.g. "الٓمٓ" for Surah 2).
        if surah_number > 1 and num == 1 and raw_text.startswith(basmala_prefix):
            raw_text = raw_text[len(basmala_prefix):].strip()

        ayahs.append({
            "number_in_surah": num,
            "text_uthmani": raw_text,
            "normalized_text": normalize_arabic(raw_text),
            "words": tokenize_uthmani_words(raw_text)
        })

    return {
        "surah_number": data.get("number", surah_number),
        "surah_name_ar": data.get("name", ""),
        "surah_name_en": data.get("englishName", ""),
        "ayah_count": len(ayahs),
        "ayahs": ayahs
    }

def fetch_surah_from_api(surah_number: int) -> Dict[str, Any]:
    """
    Fetches the canonical Uthmani text of a Surah from the Al-Quran Cloud API:
    https://api.alquran.cloud/v1/surah/{surah_number}/quran-uthmani
    """
    url = f"https://api.alquran.cloud/v1/surah/{surah_number}/quran-uthmani"
    logger.info(f"Fetching Surah {surah_number} from {url}...")
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 200 or "data" not in payload:
        raise ValueError(f"Invalid API response for Surah {surah_number}: {payload}")

    return _build_surah_obj(surah_number, payload["data"])

def get_surah_data(surah_number: int) -> Dict[str, Any]:
    """
    Returns canonical Surah data from local cache if present, otherwise fetches from API and caches it.
    """
    if not (1 <= surah_number <= 114):
        raise ValueError(f"Surah number must be between 1 and 114, got {surah_number}")

    if _ALL_SURAHS_MEM_CACHE and surah_number in _ALL_SURAHS_MEM_CACHE:
        return _ALL_SURAHS_MEM_CACHE[surah_number]

    cache = _load_cache()
    key = str(surah_number)
    if key in cache:
        surah_obj = cache[key]
        for a in surah_obj.get("ayahs", []):
            if "text_uthmani" in a:
                a["words"] = tokenize_uthmani_words(a["text_uthmani"])
        return surah_obj

    # Fetch from API
    surah_obj = fetch_surah_from_api(surah_number)
    cache[key] = surah_obj
    _save_cache(cache)
    return surah_obj

def ensure_full_quran_cache() -> Dict[int, Dict[str, Any]]:
    """
    Ensures all 114 Surahs are cached locally in quran_uthmani_cache.json
    and returns a dict mapping surah_number (1..114) -> surah_obj.
    """
    global _ALL_SURAHS_MEM_CACHE
    if _ALL_SURAHS_MEM_CACHE is not None and len(_ALL_SURAHS_MEM_CACHE) == 114:
        return _ALL_SURAHS_MEM_CACHE

    cache = _load_cache()
    missing = [s for s in range(1, 115) if str(s) not in cache]

    if missing:
        logger.info(f"Caching full Quran ({len(missing)} missing Surahs) from Al-Quran Cloud API...")
        fetched_bulk = False
        if len(missing) > 5:
            try:
                url = "https://api.alquran.cloud/v1/quran/quran-uthmani"
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                payload = resp.json()
                surahs_raw = payload.get("data", {}).get("surahs", [])
                if payload.get("code") == 200 and len(surahs_raw) == 114:
                    for s_raw in surahs_raw:
                        s_num = int(s_raw.get("number", 0))
                        if 1 <= s_num <= 114 and str(s_num) not in cache:
                            cache[str(s_num)] = _build_surah_obj(s_num, s_raw)
                    fetched_bulk = True
            except Exception as e:
                logger.warning(f"Bulk Quran fetch failed ({e}); falling back to per-Surah fetch.")

        if not fetched_bulk:
            for s_num in missing:
                if str(s_num) not in cache:
                    cache[str(s_num)] = fetch_surah_from_api(s_num)

        _save_cache(cache)
        logger.info("Full 114-Surah Uthmani cache saved locally.")

    result: Dict[int, Dict[str, Any]] = {}
    for s_num in range(1, 115):
        surah_obj = cache[str(s_num)]
        for a in surah_obj.get("ayahs", []):
            if "text_uthmani" in a:
                a["words"] = tokenize_uthmani_words(a["text_uthmani"])
        result[s_num] = surah_obj

    _ALL_SURAHS_MEM_CACHE = result
    return result

def get_all_surahs_data() -> Dict[int, Dict[str, Any]]:
    """Returns canonical data for all 114 Surahs."""
    return ensure_full_quran_cache()

def ensure_quran_cache():
    """Pre-caches common or all Surahs if possible."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    for s in [1, 112]:
        get_surah_data(s)
