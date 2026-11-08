import {
  HealthResponse,
  HardwareInfo,
  ModelsResponse,
  UploadResponse,
  SuggestSplitsResponse,
  AlignRequestPayload,
  MultiSegmentAlignRequestPayload,
  ProgressEventPayload
} from '../types/api.ts';
import { SurahMeta, AlignmentResult } from '../types/quran.ts';

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export async function fetchHardware(): Promise<HardwareInfo> {
  const res = await fetch('/api/hardware');
  if (!res.ok) throw new Error('Hardware info failed');
  return res.json();
}

export async function fetchModels(): Promise<ModelsResponse> {
  const res = await fetch('/api/models');
  if (!res.ok) throw new Error('Failed to fetch available models');
  return res.json();
}

export async function updateHardwareConfig(threads: number): Promise<HardwareInfo> {
  const res = await fetch('/api/hardware/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ threads })
  });
  if (!res.ok) throw new Error('Failed to update CPU config');
  return res.json();
}

export async function fetchSurahs(): Promise<SurahMeta[]> {
  const res = await fetch('/api/surahs');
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

  const res = await fetch('/api/upload', {
    method: 'POST',
    body: formData
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Audio normalization & upload failed');
  }

  return res.json();
}

export async function fetchSuggestedSplits(jobId: string): Promise<number[]> {
  const res = await fetch('/api/suggest-splits', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ job_id: jobId })
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to detect silent splits');
  }

  const data: SuggestSplitsResponse = await res.json();
  return data.suggested_splits || [];
}

export async function startAlignment(payload: AlignRequestPayload): Promise<void> {
  const res = await fetch('/api/align', {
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
  const res = await fetch(`/api/job/${jobId}`);
  if (!res.ok) throw new Error('Job not found on server');
  return res.json();
}

export async function saveJobClientState(jobId: string, payload: any): Promise<void> {
  try {
    await fetch(`/api/job/${jobId}/save-state`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
  } catch (err) {
    console.warn('Could not sync state with backend:', err);
  }
}

export async function startMultiAlignment(payload: MultiSegmentAlignRequestPayload): Promise<void> {
  const res = await fetch('/api/align-multi', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Salat multi-segment alignment start failed');
  }
}

export async function fetchAlignmentResult(jobId: string, maxAttempts = 30): Promise<AlignmentResult> {
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const res = await fetch(`/api/result/${jobId}`);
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
  const eventSource = new EventSource(`/api/progress/${jobId}`);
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
