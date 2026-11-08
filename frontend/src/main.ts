/**
 * Quran Audio Forced Aligner & Interactive Timestamp Studio
 * TypeScript Modern Modular Architecture
 */

import { SurahMeta, AlignmentResult } from './types/quran.ts';
import { StudioState } from './types/api.ts';
import {
  fetchHealth,
  fetchSurahs,
  uploadAudioFile,
  fetchSuggestedSplits,
  startAlignment,
  fetchAlignmentResult,
  subscribeToProgress
} from './services/api.ts';
import { WaveSurferStudioController } from './services/player.ts';
import { formatTime, renderKaraokeAyahs, setupKaraokeSync } from './components/karaoke.ts';

// Extend Window object for inline HTML event handlers
declare global {
  interface Window {
    seekToMs: (ms: number) => void;
    previewSlice: (startSec: number, endSec: number) => void;
    removeSplit: (index: number) => void;
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  // Application State
  const state: StudioState = {
    jobId: null,
    surahNumber: 1,
    audioDurationSec: 0,
    audioDurationFormatted: '00:00:00',
    audioUrl: null,
    splitPoints: [],
    surahList: [],
    karaokeResult: null,
    recitationStartSec: null
  };

  let studioPlayer: WaveSurferStudioController | null = null;
  let progressEventSource: EventSource | null = null;

  // DOM Elements
  const deviceBadge = document.getElementById('deviceBadge') as HTMLElement;
  const surahSelect = document.getElementById('surahSelect') as HTMLSelectElement;
  const surahAyahCount = document.getElementById('surahAyahCount') as HTMLElement;
  const uploadForm = document.getElementById('uploadForm') as HTMLFormElement;
  const audioFileInput = document.getElementById('audioFileInput') as HTMLInputElement;
  const dropZone = document.getElementById('dropZone') as HTMLElement;
  const fileNameDisplay = document.getElementById('fileNameDisplay') as HTMLElement;
  const filePromptText = document.getElementById('filePromptText') as HTMLElement;
  const uploadBtn = document.getElementById('uploadBtn') as HTMLButtonElement;
  const uploadBtnSpinner = document.getElementById('uploadBtnSpinner') as HTMLElement;
  const uploadBtnText = document.getElementById('uploadBtnText') as HTMLElement;

  // Step 2 Modal
  const splitPromptModal = document.getElementById('splitPromptModal') as HTMLElement;
  const modalDurationText = document.getElementById('modalDurationText') as HTMLElement;
  const modalOptionA = document.getElementById('modalOptionA') as HTMLButtonElement;
  const modalOptionB = document.getElementById('modalOptionB') as HTMLButtonElement;

  // Step 3 Splitter Elements
  const step3Section = document.getElementById('step3Section') as HTMLElement;
  const waveformContainer = document.getElementById('waveform') as HTMLElement;
  const waveTimelineContainer = document.getElementById('waveTimeline') as HTMLElement;
  const playPauseBtn = document.getElementById('playPauseBtn') as HTMLButtonElement;
  const playPauseIcon = document.getElementById('playPauseIcon') as HTMLElement;
  const skipBackBtn = document.getElementById('skipBackBtn') as HTMLButtonElement;
  const skipFwdBtn = document.getElementById('skipFwdBtn') as HTMLButtonElement;
  const currentTimeDisplay = document.getElementById('currentTimeDisplay') as HTMLElement;
  const totalTimeDisplay = document.getElementById('totalTimeDisplay') as HTMLElement;
  const playbackSpeed = document.getElementById('playbackSpeed') as HTMLSelectElement;
  const zoomSlider = document.getElementById('zoomSlider') as HTMLInputElement;
  const addSplitBtn = document.getElementById('addSplitBtn') as HTMLButtonElement;
  const setRecitationStartBtn = document.getElementById('setRecitationStartBtn') as HTMLButtonElement;
  const recitationStartBtnText = document.getElementById('recitationStartBtnText') as HTMLElement;
  const autoSuggestBtn = document.getElementById('autoSuggestBtn') as HTMLButtonElement;
  const resetSplitsBtn = document.getElementById('resetSplitsBtn') as HTMLButtonElement;
  const confirmAndAlignBtn = document.getElementById('confirmAndAlignBtn') as HTMLButtonElement;
  const partsTableBody = document.getElementById('partsTableBody') as HTMLElement;
  const partsCount = document.getElementById('partsCount') as HTMLElement;

  // Step 4 Progress Elements
  const step4ProgressSection = document.getElementById('step4ProgressSection') as HTMLElement;
  const progressBarFill = document.getElementById('progressBarFill') as HTMLElement;
  const progressPercentBadge = document.getElementById('progressPercentBadge') as HTMLElement;
  const liveStatusMessage = document.getElementById('liveStatusMessage') as HTMLElement;
  const currentAyahCounter = document.getElementById('currentAyahCounter') as HTMLElement;
  const stageCard1 = document.getElementById('stageCard1') as HTMLElement;
  const stageCard2 = document.getElementById('stageCard2') as HTMLElement;
  const stageCard3 = document.getElementById('stageCard3') as HTMLElement;
  const stageCard4 = document.getElementById('stageCard4') as HTMLElement;

  // Step 4 Verification Elements
  const step4VerifySection = document.getElementById('step4VerifySection') as HTMLElement;
  const karaokePlayBtn = document.getElementById('karaokePlayBtn') as HTMLButtonElement;
  const karaokeSurahTitle = document.getElementById('karaokeSurahTitle') as HTMLElement;
  const karaokeCurrentTime = document.getElementById('karaokeCurrentTime') as HTMLElement;
  const karaokeTotalTime = document.getElementById('karaokeTotalTime') as HTMLElement;
  const karaokeSeekSlider = document.getElementById('karaokeSeekSlider') as HTMLInputElement;
  const karaokeAudio = document.getElementById('karaokeAudio') as HTMLAudioElement;
  const karaokeAyahsContainer = document.getElementById('karaokeAyahsContainer') as HTMLElement;
  const downloadJsonBtn = document.getElementById('downloadJsonBtn') as HTMLAnchorElement;
  const toggleJsonBtn = document.getElementById('toggleJsonBtn') as HTMLButtonElement;
  const jsonDrawer = document.getElementById('jsonDrawer') as HTMLElement;
  const jsonPreviewText = document.getElementById('jsonPreviewText') as HTMLElement;
  const copyJsonBtn = document.getElementById('copyJsonBtn') as HTMLButtonElement;

  // Window global handlers for inline onclicks
  window.seekToMs = (ms: number) => {
    if (karaokeAudio) {
      karaokeAudio.currentTime = ms / 1000.0;
      karaokeAudio.play();
    }
  };

  window.previewSlice = (startSec: number, endSec: number) => {
    if (studioPlayer) {
      studioPlayer.previewSlice(startSec, endSec);
    }
  };

  window.removeSplit = (index: number) => {
    if (studioPlayer) {
      studioPlayer.removeSplitPoint(index);
    }
  };

  // 1. Initialize Hardware Detection & Surah Catalog
  try {
    const health = await fetchHealth();
    let badgeHtml = '';
    if (health.device === 'mps') {
      badgeHtml = `<span class="inline-block w-2 h-2 rounded-full bg-emerald-400"></span><span class="text-emerald-300 font-medium">⚡ Apple Silicon MPS (float32)</span>`;
    } else if (health.device === 'cuda') {
      badgeHtml = `<span class="inline-block w-2 h-2 rounded-full bg-emerald-400"></span><span class="text-emerald-300 font-medium">⚡ NVIDIA CUDA (float16)</span>`;
    } else {
      badgeHtml = `<span class="inline-block w-2 h-2 rounded-full bg-blue-400"></span><span class="text-blue-300 font-medium">💻 CPU Mode (float32)</span>`;
    }
    deviceBadge.innerHTML = badgeHtml;
  } catch {
    deviceBadge.innerHTML = `<span class="inline-block w-2 h-2 rounded-full bg-amber-400"></span><span>Connecting...</span>`;
  }

  // Load Surahs
  try {
    state.surahList = await fetchSurahs();
    let optionsHtml = '';
    state.surahList.forEach((s: SurahMeta) => {
      optionsHtml += `<option value="${s.number}">${s.number}. ${s.name_en} — ${s.name_ar} (${s.ayah_count} Ayahs)</option>`;
    });
    surahSelect.innerHTML = optionsHtml;
    updateSurahMetaPreview(1);
  } catch (err) {
    console.error('Failed to fetch surahs:', err);
    surahSelect.innerHTML = `<option value="1">1. Al-Faatiha — الفاتحة (7 Ayahs)</option>`;
  }

  function updateSurahMetaPreview(surahNum: number): void {
    const s = state.surahList.find((item) => item.number === surahNum);
    if (s) {
      surahAyahCount.textContent = `${s.ayah_count} Ayahs (${s.name_ar})`;
    }
  }

  surahSelect.addEventListener('change', (e) => {
    const val = parseInt((e.target as HTMLSelectElement).value, 10) || 1;
    state.surahNumber = val;
    updateSurahMetaPreview(val);
  });

  // Drag and drop audio file
  dropZone.addEventListener('click', () => audioFileInput.click());
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('border-emerald-500', 'bg-slate-900/60');
  });
  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('border-emerald-500', 'bg-slate-900/60');
  });
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('border-emerald-500', 'bg-slate-900/60');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      audioFileInput.files = e.dataTransfer.files;
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  audioFileInput.addEventListener('change', () => {
    if (audioFileInput.files && audioFileInput.files[0]) {
      handleFileSelected(audioFileInput.files[0]);
    }
  });

  function handleFileSelected(file: File): void {
    fileNameDisplay.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    filePromptText.innerHTML = `<span class="text-emerald-400 font-semibold">✓ Audio file selected</span>`;
  }

  // Submit audio upload
  uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const files = audioFileInput.files;
    if (!files || files.length === 0) {
      alert('Please select an audio file first.');
      return;
    }

    const file = files[0];
    state.surahNumber = parseInt(surahSelect.value, 10) || 1;

    uploadBtn.disabled = true;
    uploadBtnSpinner.classList.remove('hidden');
    uploadBtnText.textContent = 'Normalizing audio via FFmpeg...';

    try {
      const data = await uploadAudioFile(file, state.surahNumber);
      state.jobId = data.job_id;
      state.audioDurationSec = data.duration_sec;
      state.audioDurationFormatted = data.duration_formatted;
      state.audioUrl = data.audio_url;

      // Show Step 2 Modal
      modalDurationText.textContent = state.audioDurationFormatted;
      splitPromptModal.classList.remove('hidden');
    } catch (err: any) {
      console.error(err);
      alert('Upload error: ' + err.message);
    } finally {
      uploadBtn.disabled = false;
      uploadBtnSpinner.classList.add('hidden');
      uploadBtnText.textContent = 'Normalize Audio & Inspect Duration →';
    }
  });

  // Step 2 Modal Options
  modalOptionA.addEventListener('click', () => {
    splitPromptModal.classList.add('hidden');
    initWaveSurferStudio();
  });

  modalOptionB.addEventListener('click', () => {
    splitPromptModal.classList.add('hidden');
    state.splitPoints = [];
    startAlignmentPipeline();
  });

  // Step 3 WaveSurfer Timeline Initialization
  function initWaveSurferStudio(): void {
    step3Section.classList.remove('hidden');
    step3Section.scrollIntoView({ behavior: 'smooth' });

    if (studioPlayer) {
      studioPlayer.destroy();
    }

    studioPlayer = new WaveSurferStudioController({
      container: waveformContainer,
      timelineContainer: waveTimelineContainer,
      audioUrl: state.audioUrl!,
      onTimeUpdate: (cur, dur) => {
        currentTimeDisplay.textContent = formatTime(cur);
        totalTimeDisplay.textContent = formatTime(dur);
      },
      onReady: (dur) => {
        state.audioDurationSec = dur;
        totalTimeDisplay.textContent = formatTime(dur);
        updatePartsTable();
      },
      onSplitPointsChange: (splits) => {
        state.splitPoints = splits;
        updatePartsTable();
      }
    });

    window.addEventListener('keydown', handleTimelineKeys);
  }

  function handleTimelineKeys(e: KeyboardEvent): void {
    if (step3Section.classList.contains('hidden')) return;
    const targetTag = (e.target as HTMLElement).tagName;
    if (targetTag === 'INPUT' || targetTag === 'SELECT') return;

    if (e.key === 's' || e.key === 'S') {
      e.preventDefault();
      if (studioPlayer) {
        studioPlayer.addSplitPoint(studioPlayer.getCurrentTime());
      }
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      toggleRecitationStart();
    } else if (e.code === 'Space') {
      e.preventDefault();
      if (studioPlayer) studioPlayer.playPause();
    }
  }

  function toggleRecitationStart(): void {
    if (!studioPlayer) return;
    if (state.recitationStartSec !== null) {
      state.recitationStartSec = null;
      studioPlayer.setRecitationStart(null);
      recitationStartBtnText.textContent = "Recitation Start (Key: 'R')";
      setRecitationStartBtn.classList.remove('bg-amber-500/40', 'border-amber-400');
      setRecitationStartBtn.classList.add('bg-amber-500/10', 'border-amber-500/30');
    } else {
      const cur = Math.round(studioPlayer.getCurrentTime() * 100) / 100;
      state.recitationStartSec = cur;
      studioPlayer.setRecitationStart(cur);
      recitationStartBtnText.textContent = `Start: ${cur.toFixed(2)}s ✕`;
      setRecitationStartBtn.classList.remove('bg-amber-500/10', 'border-amber-500/30');
      setRecitationStartBtn.classList.add('bg-amber-500/40', 'border-amber-400');
    }
  }

  setRecitationStartBtn.addEventListener('click', toggleRecitationStart);

  playPauseBtn.addEventListener('click', () => {
    if (!studioPlayer) return;
    studioPlayer.playPause();
    playPauseIcon.textContent = studioPlayer.isPlaying() ? '❚❚' : '▶';
  });

  skipBackBtn.addEventListener('click', () => studioPlayer?.skip(-5));
  skipFwdBtn.addEventListener('click', () => studioPlayer?.skip(5));

  playbackSpeed.addEventListener('change', (e) => {
    const rate = parseFloat((e.target as HTMLSelectElement).value) || 1.0;
    studioPlayer?.setPlaybackRate(rate);
  });

  zoomSlider.addEventListener('input', (e) => {
    const z = parseInt((e.target as HTMLInputElement).value, 10) || 50;
    studioPlayer?.zoom(z);
  });

  addSplitBtn.addEventListener('click', () => {
    if (studioPlayer) {
      studioPlayer.addSplitPoint(studioPlayer.getCurrentTime());
    }
  });

  resetSplitsBtn.addEventListener('click', () => {
    studioPlayer?.resetSplits();
  });

  autoSuggestBtn.addEventListener('click', async () => {
    if (!state.jobId || !studioPlayer) return;
    autoSuggestBtn.disabled = true;
    autoSuggestBtn.innerHTML = `<span>⏳</span><span>Analyzing silences...</span>`;

    try {
      const suggestions = await fetchSuggestedSplits(state.jobId);
      if (suggestions.length === 0) {
        alert('No long silences (>= 1.5s) found. Try manually listening and pressing "S".');
      } else {
        studioPlayer.setSplitPoints(suggestions);
      }
    } catch (err: any) {
      console.error(err);
      alert('Auto-suggest error: ' + err.message);
    } finally {
      autoSuggestBtn.disabled = false;
      autoSuggestBtn.innerHTML = `<span>✨</span><span>Auto-Suggest at Long Silences</span>`;
    }
  });

  function updatePartsTable(): void {
    const totalDur = state.audioDurationSec || (studioPlayer ? studioPlayer.getDuration() : 0);
    const bounds = [0, ...state.splitPoints, totalDur];
    partsCount.textContent = `${bounds.length - 1} Part${bounds.length - 1 > 1 ? 's' : ''}`;

    let html = '';
    for (let i = 0; i < bounds.length - 1; i++) {
      const pStart = bounds[i];
      const pEnd = bounds[i + 1];
      const pDur = pEnd - pStart;
      const partNum = i + 1;

      html += `
        <tr class="hover:bg-slate-900/50 transition">
          <td class="px-4 py-3 font-semibold text-emerald-400">Part ${partNum}</td>
          <td class="px-4 py-3">${formatTime(pStart)}</td>
          <td class="px-4 py-3">${formatTime(pEnd)}</td>
          <td class="px-4 py-3 text-slate-400">${formatTime(pDur)}</td>
          <td class="px-4 py-3 space-x-2">
            <button class="preview-btn text-xs bg-slate-800 hover:bg-slate-700 px-2 py-1 rounded" onclick="window.previewSlice(${pStart}, ${Math.min(pStart + 3, pEnd)})">
              ▶ First 3s
            </button>
            <button class="preview-btn text-xs bg-slate-800 hover:bg-slate-700 px-2 py-1 rounded" onclick="window.previewSlice(${Math.max(pStart, pEnd - 3)}, ${pEnd})">
              ▶ Last 3s
            </button>
          </td>
          <td class="px-4 py-3 text-right">
            ${
              i < state.splitPoints.length
                ? `<button class="text-rose-400 hover:text-rose-300 text-xs px-2 py-1 rounded bg-rose-500/10 hover:bg-rose-500/20" onclick="window.removeSplit(${i})">Remove Split</button>`
                : `<span class="text-slate-500 text-xs">End of audio</span>`
            }
          </td>
        </tr>
      `;
    }

    partsTableBody.innerHTML = html;
  }

  // Step 4: Launch Alignment
  confirmAndAlignBtn.addEventListener('click', startAlignmentPipeline);

  async function startAlignmentPipeline(): Promise<void> {
    if (studioPlayer) {
      studioPlayer.destroy();
      studioPlayer = null;
    }
    window.removeEventListener('keydown', handleTimelineKeys);

    step3Section.classList.add('hidden');
    step4ProgressSection.classList.remove('hidden');
    step4ProgressSection.scrollIntoView({ behavior: 'smooth' });

    try {
      await startAlignment({
        job_id: state.jobId!,
        surah_number: state.surahNumber,
        split_points: state.splitPoints,
        recitation_start_sec: state.recitationStartSec
      });

      connectProgressSSE();
    } catch (err: any) {
      console.error(err);
      alert('Error starting alignment: ' + err.message);
    }
  }

  function connectProgressSSE(): void {
    if (!state.jobId) return;

    progressEventSource = subscribeToProgress(
      state.jobId,
      (data) => {
        const percent = Math.min(100, Math.max(0, data.percent || 0));
        progressBarFill.style.width = `${percent}%`;
        progressPercentBadge.textContent = `${percent}%`;
        liveStatusMessage.textContent = data.message || 'Processing...';

        if (data.current_ayah && data.total_ayahs) {
          currentAyahCounter.textContent = `Ayah ${data.current_ayah}/${data.total_ayahs}`;
        }

        updateStageCards(data.stage, percent);

        if (data.stage === 'complete' || percent >= 100) {
          if (progressEventSource) {
            progressEventSource.close();
            progressEventSource = null;
          }
          setTimeout(() => {
            loadFinalResultAndKaraoke();
          }, 800);
        }
      },
      (err) => {
        console.warn('SSE disconnected or complete:', err);
      }
    );
  }

  function updateStageCards(stage: string, percent: number): void {
    const stages = [stageCard1, stageCard2, stageCard3, stageCard4];
    stages.forEach((card) => {
      card.classList.remove('border-emerald-500', 'bg-emerald-500/10');
      card.classList.add('border-slate-800');
    });

    if (percent >= 10 && percent < 20) {
      highlightCard(stageCard1);
    } else if (percent >= 20 && percent < 30) {
      highlightCard(stageCard2);
    } else if (percent >= 30 && percent < 80) {
      highlightCard(stageCard3);
    } else if (percent >= 80) {
      highlightCard(stageCard4);
    }

    if (stage === 'complete') {
      stages.forEach((card) => highlightCard(card));
    }
  }

  function highlightCard(card: HTMLElement): void {
    card.classList.remove('border-slate-800');
    card.classList.add('border-emerald-500', 'bg-emerald-500/10');
  }

  // Load Final Result & Setup Karaoke Player
  async function loadFinalResultAndKaraoke(): Promise<void> {
    try {
      const result: AlignmentResult = await fetchAlignmentResult(state.jobId!);
      state.karaokeResult = result;

      step4ProgressSection.classList.add('hidden');
      step4VerifySection.classList.remove('hidden');
      step4VerifySection.scrollIntoView({ behavior: 'smooth' });

      downloadJsonBtn.href = `/api/export/${state.jobId}`;
      downloadJsonBtn.download = `surah_${result.surah_number}_timestamps.json`;
      jsonPreviewText.textContent = JSON.stringify(result, null, 2);

      karaokeSurahTitle.textContent = `${result.surah_number}. ${result.surah_name_en} (${result.surah_name_ar})`;
      karaokeAudio.src = state.audioUrl!;
      karaokeTotalTime.textContent = formatTime(result.total_duration_ms / 1000);

      renderKaraokeAyahs(karaokeAyahsContainer, result.ayahs, result.preamble);
      setupKaraokeSync(karaokeAudio, karaokePlayBtn, karaokeCurrentTime, karaokeSeekSlider, result.ayahs);
    } catch (err: any) {
      console.error(err);
      alert('Error loading alignment result: ' + err.message);
    }
  }

  // Raw JSON Drawer Toggle
  toggleJsonBtn.addEventListener('click', () => {
    jsonDrawer.classList.toggle('hidden');
  });

  copyJsonBtn.addEventListener('click', async () => {
    if (state.karaokeResult) {
      await navigator.clipboard.writeText(JSON.stringify(state.karaokeResult, null, 2));
      copyJsonBtn.textContent = '✓ Copied!';
      setTimeout(() => {
        copyJsonBtn.textContent = 'Copy JSON';
      }, 2000);
    }
  });
});
