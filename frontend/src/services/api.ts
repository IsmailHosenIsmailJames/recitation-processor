import {
  HealthResponse,
  HardwareInfo,
  ModelsResponse,
  UploadResponse,
  SuggestSplitsResponse,
  AlignRequestPayload,
  MultiSegmentAlignRequestPayload,
  ProgressEventPayload,
  AutoDetectResponse
} from '../types/api.ts';
import { SurahMeta, AlignmentResult } from '../types/quran.ts';

export const API_BASE = (
  typeof window !== 'undefined' &&
  (window.location.protocol === 'tauri:' ||
   window.location.hostname === 'tauri.localhost' ||
   (window as any).__TAURI_INTERNALS__ ||
   (window as any).__TAURI__)
) ? 'http://127.0.0.1:8000' : '';

export function apiUrl(path?: string | null): string {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://') || path.startsWith('blob:') || path.startsWith('data:')) {
    return path;
  }
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE}${cleanPath}`;
}

async function fetchWithTimeout(url: string, timeoutMs: number = 5000): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetchWithTimeout(apiUrl('/api/health'), 3000);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export async function fetchHardware(): Promise<HardwareInfo> {
  const res = await fetchWithTimeout(apiUrl('/api/hardware'), 5000);
  if (!res.ok) throw new Error('Hardware info failed');
  return res.json();
}

export async function fetchModels(): Promise<ModelsResponse> {
  const res = await fetchWithTimeout(apiUrl('/api/models'), 5000);
  if (!res.ok) throw new Error('Failed to fetch available models');
  return res.json();
}

export async function updateHardwareConfig(threads: number): Promise<HardwareInfo> {
  const res = await fetch(apiUrl('/api/hardware/config'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ threads })
  });
  if (!res.ok) throw new Error('Failed to update CPU config');
  return res.json();
}

export async function fetchSurahs(): Promise<SurahMeta[]> {
  const res = await fetchWithTimeout(apiUrl('/api/surahs'), 5000);
  if (!res.ok) throw new Error('Failed to load Surah catalog');
  const data = await res.json();
  return Array.isArray(data) ? data : (data.surahs || []);
}

export async function uploadAudioFile(
  file: File,
  surahNumber: number,
  startAyah: number = 1,
  endAyah?: number | null,
  hasIstiadha: boolean = true,
  hasBasmala: boolean = true,
  modelChoice?: string
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('surah_number', String(surahNumber));
  formData.append('start_ayah', String(startAyah));
  if (endAyah !== undefined && endAyah !== null) {
    formData.append('end_ayah', String(endAyah));
  }
  formData.append('has_istiadha', String(hasIstiadha));
  formData.append('has_basmala', String(hasBasmala));
  if (modelChoice) {
    formData.append('model_choice', modelChoice);
  }

  const res = await fetch(apiUrl('/api/upload'), {
    method: 'POST',
    body: formData
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Audio normalization & upload failed');
  }

  return res.json();
}

export async function fetchSuggestedSplits(
  jobId: string,
  targetPartDurationMin?: number,
  numParts?: number,
  surahNumber?: number,
  startAyah?: number,
  endAyah?: number | null
): Promise<number[]> {
  const res = await fetch(apiUrl('/api/suggest-splits'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      job_id: jobId,
      target_part_duration_min: targetPartDurationMin,
      num_parts: numParts,
      surah_number: surahNumber,
      start_ayah: startAyah,
      end_ayah: endAyah
    })
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to detect silent splits');
  }

  const data: SuggestSplitsResponse = await res.json();
  return data.suggested_splits || [];
}

export async function startAlignment(payload: AlignRequestPayload): Promise<void> {
  const res = await fetch(apiUrl('/api/align'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Alignment start failed');
  }
}

export async function fetchJobInfo(jobId: string): Promise<any> {
  const res = await fetch(apiUrl(`/api/job/${jobId}`));
  if (!res.ok) throw new Error('Job not found on server');
  return res.json();
}

export async function saveJobClientState(jobId: string, payload: any): Promise<void> {
  try {
    await fetch(apiUrl(`/api/job/${jobId}/save-state`), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
  } catch (err) {
    console.warn('Could not sync state with backend:', err);
  }
}

export async function startMultiAlignment(payload: MultiSegmentAlignRequestPayload): Promise<void> {
  const res = await fetch(apiUrl('/api/align-multi'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Salat multi-segment alignment start failed');
  }
}

export async function runAutoDetect(
  jobId: string,
  modelChoice?: string,
  onProgress?: (info: { progress: number; message: string }) => void
): Promise<AutoDetectResponse> {
  const startRes = await fetch(apiUrl('/api/auto-detect'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ job_id: jobId, model_choice: modelChoice })
  });

  if (!startRes.ok) {
    const err = await startRes.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start AI auto-detection');
  }

  for (let attempt = 0; attempt < 900; attempt++) {
    await new Promise(r => setTimeout(r, 800));
    const pollRes = await fetch(apiUrl(`/api/auto-detect/${jobId}`));
    if (!pollRes.ok && pollRes.status !== 202) {
      const err = await pollRes.json().catch(() => ({}));
      throw new Error(err.detail || 'AI auto-detection failed');
    }
    const data = await pollRes.json();
    if (pollRes.status === 202 || data.status === 'processing' || data.status === 'idle') {
      if (onProgress) {
        onProgress({
          progress: typeof data.progress === 'number' ? data.progress : 10,
          message: data.message || 'Scanning recitation...'
        });
      }
      continue;
    }
    if (data && Array.isArray(data.segments)) {
      return data as AutoDetectResponse;
    }
  }
  throw new Error('AI auto-detection timed out');
}

export async function fetchAlignmentResult(jobId: string, maxAttempts = 30): Promise<AlignmentResult> {
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const res = await fetch(apiUrl(`/api/result/${jobId}`));
    if (!res.ok) {
      if (res.status === 404) throw new Error('Job not found');
      if (res.status >= 500) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Alignment job failed on server');
      }
    }
    const data = await res.json();
    // If backend returns 202 Accepted or still reports processing/running, retry after 1s
    if (res.status === 202 || data.status === 'processing' || data.status === 'running') {
      await new Promise(r => setTimeout(r, 1000));
      continue;
    }
    // Validate we received an actual alignment result payload
    if (data && (data.ayahs || data.all_ayahs || data.segments)) {
      return data as AlignmentResult;
    }
    await new Promise(r => setTimeout(r, 1000));
  }
  throw new Error('Alignment processing timed out on server');
}

export function subscribeToProgress(
  jobId: string,
  onMessage: (event: ProgressEventPayload) => void,
  onError: (err: Event) => void
): EventSource {
  const eventSource = new EventSource(apiUrl(`/api/progress/${jobId}`));
  eventSource.onmessage = (e) => {
    try {
      const data: ProgressEventPayload = JSON.parse(e.data);
      onMessage(data);
    } catch (parseErr) {
      console.warn('Failed to parse SSE payload:', parseErr);
    }
  };
  eventSource.onerror = onError;
  return eventSource;
}
