/**
 * Sacred Quran & Timestamping Domain Types
 */

export interface WordTimestamp {
  word_index: number;
  text_uthmani: string;
  start_ms: number;
  end_ms: number;
}

export interface AyahTimestamp {
  ayah_number: number;
  text_uthmani: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  word_count: number;
  words: WordTimestamp[];
}

export interface PreambleSegment {
  text: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
}

export interface PreambleMeta {
  has_istiadha: boolean;
  istiadha: PreambleSegment | null;
  has_basmala: boolean;
  basmala: PreambleSegment | null;
}

export interface AlignmentResult {
  surah_number: number;
  surah_name_ar: string;
  surah_name_en: string;
  start_ayah?: number;
  end_ayah?: number;
  is_partial?: boolean;
  total_duration_ms: number;
  parts_processed: number;
  model_used: string;
  is_video?: boolean;
  video_url?: string | null;
  preamble: PreambleMeta;
  ayahs: AyahTimestamp[];
}

export interface SurahMeta {
  number: number;
  name_ar: string;
  name_en: string;
  ayah_count: number;
}
