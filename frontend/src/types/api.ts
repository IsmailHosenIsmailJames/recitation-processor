import { AlignmentResult, SurahMeta } from './quran.ts';

export interface HealthResponse {
  status: string;
  ffmpeg_installed: boolean;
  device: string;
  compute_type: string;
  cpu_count: number;
  physical_cores?: number;
  cpu_model?: string;
  active_threads?: number;
  parallel_workers?: number;
  threads_per_worker?: number;
  cpu_percent?: number;
  ram_total_gb?: number;
  ram_available_gb?: number;
  python_version: string;
}

export interface HardwareInfo {
  cpu_model: string;
  physical_cores: number;
  logical_threads: number;
  active_threads: number;
  num_workers: number;
  threads_per_worker: number;
  cpu_percent: number;
  ram_total_gb: number;
  ram_available_gb: number;
  device: string;
  compute_type: string;
}

export interface ModelInfo {
  id: string;
  name: string;
  hf_repo: string;
  gguf_repo?: string;
  gguf_file?: string;
  params: string;
  ram_estimate_gb: number;
  vram_gtt_gb?: number;
  badge: string;
  description: string;
  recommended: boolean;
  available?: boolean;
  speed_estimate: string;
}

export interface ModelsResponse {
  models: ModelInfo[];
  active_model: string;
  recommended_model: string;
  hardware_recommendation: string;
  device: string;
  compute_type: string;
  device_name: string;
  vulkan_available?: boolean;
  vulkan_device?: string | null;
  crispasr_installed?: boolean;
  fallback_active?: boolean;
}

export interface UploadResponse {
  job_id: string;
  surah_number: number;
  start_ayah: number;
  end_ayah?: number | null;
  has_istiadha: boolean;
  has_basmala: boolean;
  model_choice?: string;
  filename: string;
  is_video?: boolean;
  media_type?: string;
  video_url?: string | null;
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
  model_choice?: string;
}

export interface RecitationSegmentConfig {
  segment_id: number;
  label: string;
  surah_number: number;
  start_ayah: number;
  end_ayah: number;
  start_sec: number;
  end_sec: number;
  has_istiadha: boolean;
  has_basmala: boolean;
}

export interface AutoDetectedSegment extends RecitationSegmentConfig {
  surah_name_ar: string;
  surah_name_en: string;
  confidence: number;
  matched_words: number;
}

export interface AutoDetectResponse {
  recommended_mode: 'single' | 'salat_jammat';
  segments_count: number;
  segments: AutoDetectedSegment[];
  duration_sec: number;
  transcribed_words_count: number;
  summary: string;
  model_choice: string;
}

export interface MultiSegmentAlignRequestPayload {
  job_id: string;
  mode: 'salat_jammat';
  segments: RecitationSegmentConfig[];
  model_choice?: string;
}

export interface ProgressEventPayload {
  stage: string;
  percent: number;
  message: string;
  part_index?: number;
  total_parts?: number;
  current_ayah?: number;
  total_ayahs?: number;
  current_segment?: number;
  total_segments?: number;
  segment_label?: string;
}

export interface StudioState {
  jobId: string | null;
  filename?: string | null;
  mode: 'single' | 'salat_jammat';
  autoDetectMode?: boolean;
  autoDetectResult?: AutoDetectResponse | null;
  surahNumber: number;
  startAyah: number;
  endAyah: number;
  isPartial: boolean;
  hasIstiadha: boolean;
  hasBasmala: boolean;
  modelChoice: string;
  cpuThreads?: number;
  modelsCatalog: ModelInfo[];
  audioDurationSec: number;
  audioDurationFormatted: string;
  audioUrl: string | null;
  isVideo: boolean;
  videoUrl: string | null;
  splitPoints: number[];
  activeSplitPreset?: 5 | 10 | 15 | 20 | 'auto' | null;
  salatSegments: RecitationSegmentConfig[];
  surahList: SurahMeta[];
  karaokeResult: AlignmentResult | null;
  recitationStartSec: number | null;
  currentStep?: 'step1' | 'step3' | 'step4';
}

export interface SavedStudioSession {
  mode: 'single' | 'salat_jammat';
  surahNumber: number;
  startAyah: number;
  endAyah: number;
  isPartial: boolean;
  hasIstiadha: boolean;
  hasBasmala: boolean;
  modelChoice: string;
  cpuThreads?: number;
  jobId: string | null;
  filename?: string | null;
  isVideo: boolean;
  videoUrl: string | null;
  audioUrl: string | null;
  audioDurationSec: number;
  audioDurationFormatted: string;
  splitPoints: number[];
  activeSplitPreset?: 5 | 10 | 15 | 20 | 'auto' | null;
  recitationStartSec?: number | null;
  salatSegments: RecitationSegmentConfig[];
  currentStep: 'step1' | 'step3' | 'step4';
  karaokeResult: AlignmentResult | null;
  lastUpdated: number;
}
