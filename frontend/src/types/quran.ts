/**
 * Sacred Quran & Timestamping Domain Types
 */

export interface WordInterval {
  start_ms: number;
  end_ms: number;
  is_repeat: boolean;
}

export interface TimelineSegment {
  word_index: number;
  start_ms: number;
  end_ms: number;
  is_repeat: boolean;
}

export interface WordTimestamp {
  word_index: number;
  text_uthmani: string;
  start_ms: number;
  end_ms: number;
  matched?: boolean;
  intervals?: WordInterval[];
}

export interface AyahTimestamp {
  ayah_number: number;
  text_uthmani: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  word_count: number;
  words: WordTimestamp[];
  timeline_segments?: TimelineSegment[];
  segment_id?: number;
  segment_label?: string;
  surah_number?: number;
  surah_name_en?: string;
  surah_name_ar?: string;
}

export interface PreambleSegment {
  text: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  word_count?: number;
  words?: WordTimestamp[];
  timeline_segments?: TimelineSegment[];
}

export interface PreambleMeta {
  has_istiadha: boolean;
  istiadha: PreambleSegment | null;
  has_basmala: boolean;
  basmala: PreambleSegment | null;
}

export interface RecitationSegmentData {
  segment_id: number;
  label?: string;
  surah_number: number;
  surah_name_ar: string;
  surah_name_en: string;
  start_ayah: number;
  end_ayah: number;
  is_partial: boolean;
  start_sec: number;
  end_sec: number;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  preamble: PreambleMeta;
  ayahs: AyahTimestamp[];
}

export interface AlignmentResult {
  mode?: 'single' | 'salat_jammat';
  surah_number?: number;
  surah_name_ar?: string;
  surah_name_en?: string;
  start_ayah?: number;
  end_ayah?: number;
  is_partial?: boolean;
  total_duration_ms: number;
  parts_processed?: number;
  model_used: string;
  is_video?: boolean;
  video_url?: string | null;
  audio_url?: string | null;
  filename?: string;
  preamble?: PreambleMeta;
  ayahs?: AyahTimestamp[];
  segments_count?: number;
  segments?: RecitationSegmentData[];
  all_ayahs?: AyahTimestamp[];
}

export interface SurahMeta {
  number: number;
  name_ar: string;
  name_en: string;
  ayah_count: number;
}
