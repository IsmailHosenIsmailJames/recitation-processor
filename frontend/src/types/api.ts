import { AlignmentResult, SurahMeta } from './quran.ts';

export interface HealthResponse {
  status: string;
  ffmpeg_installed: boolean;
  device: string;
  compute_type: string;
  python_version: string;
}

export interface UploadResponse {
  job_id: string;
  surah_number: number;
  start_ayah: number;
  end_ayah?: number | null;
  has_istiadha: boolean;
  has_basmala: boolean;
  filename: string;
  duration_sec: number;
  duration_formatted: string;
  audio_url: string;
}

export interface SuggestSplitsResponse {
  job_id: string;
  suggested_splits: number[];
  count: number;
  silences_found: Array<{
    silence_start: number;
    silence_end: number;
    split_point: number;
  }>;
}

export interface AlignRequestPayload {
  job_id: string;
  surah_number: number;
  start_ayah?: number;
  end_ayah?: number | null;
  has_istiadha?: boolean;
  has_basmala?: boolean;
  split_points: number[];
  recitation_start_sec?: number | null;
}

export interface ProgressEventPayload {
  stage: string;
  percent: number;
  message: string;
  part_index?: number;
  total_parts?: number;
  current_ayah?: number;
  total_ayahs?: number;
}

export interface StudioState {
  jobId: string | null;
  surahNumber: number;
  startAyah: number;
  endAyah: number;
  isPartial: boolean;
  hasIstiadha: boolean;
  hasBasmala: boolean;
  audioDurationSec: number;
  audioDurationFormatted: string;
  audioUrl: string | null;
  splitPoints: number[];
  surahList: SurahMeta[];
  karaokeResult: AlignmentResult | null;
  recitationStartSec: number | null;
}
