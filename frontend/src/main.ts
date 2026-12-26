/**
 * Quran Audio Forced Aligner & Interactive Timestamp Studio
 * TypeScript Modern Modular Architecture
 */

import { SurahMeta, AlignmentResult } from './types/quran.ts';
import { SURAH_CATALOG } from './data/surahs.ts';
import { StudioState, HardwareInfo, ModelsResponse, SavedStudioSession, AutoDetectResponse } from './types/api.ts';
import {
  fetchHealth,
  fetchHardware,
  updateHardwareConfig,
  fetchModels,
  fetchSurahs,
  uploadAudioFile,
  fetchSuggestedSplits,
  startAlignment,
  startMultiAlignment,
  runAutoDetect,
  fetchAlignmentResult,
  subscribeToProgress,
  fetchJobInfo,
  saveJobClientState,
  apiUrl
} from './services/api.ts';
import { WaveSurferStudioController } from './services/player.ts';
import { formatTime, renderKaraokeAyahs, setupKaraokeSync } from './components/karaoke.ts';
import { initTheme } from './services/theme.ts';

// Extend Window object for inline HTML event handlers
declare global {
  interface Window {
    seekToMs: (ms: number) => void;
    seekWord: (el: HTMLElement, defaultMs: number) => void;
    previewSlice: (startSec: number, endSec: number) => void;
    removeSplit: (index: number) => void;
    nudgeSplit: (index: number, deltaSec: number) => void;
    previewSalatSegment: (startSec: number, endSec: number) => void;
    removeSalatSegment: (segId: number) => void;
    setSegmentTimeFromScrubber: (segId: number, field: 'start' | 'end') => void;
    updateSegmentLabel: (segId: number, val: string) => void;
    updateSegmentSurah: (segId: number, val: number) => void;
    updateSegmentStartAyah: (segId: number, val: number) => void;
    updateSegmentEndAyah: (segId: number, val: number) => void;
    updateSegmentStartTime: (segId: number, val: number) => void;
    updateSegmentEndTime: (segId: number, val: number) => void;
    updateSegmentPreambles: (segId: number, type: 'istiadha' | 'basmala', val: boolean) => void;
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  // Application State
  const state: StudioState = {
    jobId: null,
    filename: null,
    mode: 'single',
    autoDetectMode: false,
    autoDetectResult: null,
    surahNumber: 1,
    startAyah: 1,
    endAyah: 7,
    isPartial: false,
    hasIstiadha: true,
    hasBasmala: true,
    modelChoice: 'cohere-2b',
    cpuThreads: undefined,
    modelsCatalog: [],
    audioDurationSec: 0,
    audioDurationFormatted: '00:00:00',
    audioUrl: null,
    isVideo: false,
    videoUrl: null,
    splitPoints: [],
    activeSplitPreset: null,
    salatSegments: [],
    surahList: [],
    karaokeResult: null,
    recitationStartSec: null,
    currentStep: 'step1'
  };

  const STORAGE_KEY = 'recitation_processor_studio_state_v2';
  let saveDebounceTimer: any = null;

  function saveStudioSession(stepOverride?: 'step1' | 'step3' | 'step4'): void {
    if (stepOverride) {
      state.currentStep = stepOverride;
    }
    const session: SavedStudioSession = {
      mode: state.mode,
      surahNumber: state.surahNumber,
      startAyah: state.startAyah,
      endAyah: state.endAyah,
      isPartial: state.isPartial,
      hasIstiadha: state.hasIstiadha,
      hasBasmala: state.hasBasmala,
      modelChoice: state.modelChoice,
      cpuThreads: state.cpuThreads,
      jobId: state.jobId,
      filename: state.filename || null,
      isVideo: state.isVideo,
      videoUrl: state.videoUrl,
      audioUrl: state.audioUrl,
      audioDurationSec: state.audioDurationSec,
      audioDurationFormatted: state.audioDurationFormatted,
      splitPoints: state.splitPoints,
      activeSplitPreset: state.activeSplitPreset ?? null,
      recitationStartSec: state.recitationStartSec,
      salatSegments: state.salatSegments,
      currentStep: state.currentStep || 'step1',
      karaokeResult: state.karaokeResult,
      lastUpdated: Date.now()
    };

    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
    } catch (e) {
      console.warn('LocalStorage save failed:', e);
    }

    // Sync state with server if job exists
    if (state.jobId) {
      clearTimeout(saveDebounceTimer);
      saveDebounceTimer = setTimeout(() => {
        saveJobClientState(state.jobId!, {
          mode: state.mode,
          split_points: state.splitPoints,
          salat_segments: state.salatSegments,
          surah_number: state.surahNumber,
          start_ayah: state.startAyah,
          end_ayah: state.endAyah,
          has_istiadha: state.hasIstiadha,
          has_basmala: state.hasBasmala,
          model_choice: state.modelChoice
        });
      }, 400);
    }
  }

  function resetStudio(promptUser = true): void {
    if (promptUser) {
      const ok = confirm('Reset Studio? This will clear all uploaded media, timeline markers, and current session settings.');
      if (!ok) return;
    }
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch (_) {}
    window.location.reload();
  }

  let studioPlayer: WaveSurferStudioController | null = null;
  let progressEventSource: EventSource | null = null;

  // Theme Switcher Elements
  const themeLightBtn = document.getElementById('themeLightBtn') as HTMLButtonElement | null;
  const themeDarkBtn = document.getElementById('themeDarkBtn') as HTMLButtonElement | null;
  const themeSystemBtn = document.getElementById('themeSystemBtn') as HTMLButtonElement | null;

  // Initialize theme mode (default: system)
  initTheme({
    lightBtn: themeLightBtn,
    darkBtn: themeDarkBtn,
    systemBtn: themeSystemBtn
  });

  // DOM Elements - Hardware & Surah
  const deviceBadge = document.getElementById('deviceBadge') as HTMLElement;
  const deviceBadgeText = document.getElementById('deviceBadgeText') as HTMLElement;

  // Step 1 CPU Allocation Panel
  const cpuModelText = document.getElementById('cpuModelText') as HTMLElement;
  const cpuCoresText = document.getElementById('cpuCoresText') as HTMLElement;
  const activeThreadsBadge = document.getElementById('activeThreadsBadge') as HTMLElement;
  const cpuThreadSlider = document.getElementById('cpuThreadSlider') as HTMLInputElement;
  const cpuSliderValue = document.getElementById('cpuSliderValue') as HTMLElement;
  const cpuWorkerSummary = document.getElementById('cpuWorkerSummary') as HTMLElement;
  const cpuApplyStatus = document.getElementById('cpuApplyStatus') as HTMLElement;
  const cpuPresetBtns = document.querySelectorAll('.cpu-preset-btn') as NodeListOf<HTMLButtonElement>;

  // Hardware Modal
  const hardwareModal = document.getElementById('hardwareModal') as HTMLElement;
  const closeHardwareModalBtn = document.getElementById('closeHardwareModalBtn') as HTMLButtonElement;
  const modalPhysicalCores = document.getElementById('modalPhysicalCores') as HTMLElement;
  const modalLogicalThreads = document.getElementById('modalLogicalThreads') as HTMLElement;
  const modalRam = document.getElementById('modalRam') as HTMLElement;
  const modalCpuPercent = document.getElementById('modalCpuPercent') as HTMLElement;
  const modalCpuModel = document.getElementById('modalCpuModel') as HTMLElement;
  const modalActiveThreadsLabel = document.getElementById('modalActiveThreadsLabel') as HTMLElement;
  const modalThreadSlider = document.getElementById('modalThreadSlider') as HTMLInputElement;
  const modalWorkerDetail = document.getElementById('modalWorkerDetail') as HTMLElement;
  const modalPresetBtns = document.querySelectorAll('.modal-preset-btn') as NodeListOf<HTMLButtonElement>;
  const saveHardwareConfigBtn = document.getElementById('saveHardwareConfigBtn') as HTMLButtonElement;

  const surahSearchInput = document.getElementById('surahSearchInput') as HTMLInputElement;
  const surahDropdownToggleBtn = document.getElementById('surahDropdownToggleBtn') as HTMLButtonElement;
  const surahDropdownMenu = document.getElementById('surahDropdownMenu') as HTMLElement;
  const surahSelect = document.getElementById('surahSelect') as HTMLSelectElement;
  const selectedSurahNumberBadge = document.getElementById('selectedSurahNumberBadge') as HTMLElement;
  const selectedSurahNameEn = document.getElementById('selectedSurahNameEn') as HTMLElement;
  const selectedSurahNameAr = document.getElementById('selectedSurahNameAr') as HTMLElement;
  const surahAyahCount = document.getElementById('surahAyahCount') as HTMLElement;

  // DOM Elements - Recitation Scope (Ayah Range)
  const scopeFullBtn = document.getElementById('scopeFullBtn') as HTMLButtonElement;
  const scopePartialBtn = document.getElementById('scopePartialBtn') as HTMLButtonElement;
  const ayahRangeInputsContainer = document.getElementById('ayahRangeInputsContainer') as HTMLElement;
  const startAyahInput = document.getElementById('startAyahInput') as HTMLInputElement;
  const endAyahInput = document.getElementById('endAyahInput') as HTMLInputElement;
  const ayahRangeSummaryBadge = document.getElementById('ayahRangeSummaryBadge') as HTMLElement;

  // DOM Elements - Preambles
  const hasIstiadhaCheckbox = document.getElementById('hasIstiadhaCheckbox') as HTMLInputElement;
  const hasBasmalaCheckbox = document.getElementById('hasBasmalaCheckbox') as HTMLInputElement;
  const basmalaSubtitle = document.getElementById('basmalaSubtitle') as HTMLElement;

  // DOM Elements - Model Selection
  const modelRadioCohere2b = document.getElementById('modelRadioCohere2b') as HTMLInputElement | null;
  const modelRadioCohereNano = document.getElementById('modelRadioCohereNano') as HTMLInputElement | null;
  const modelRadioLarge = document.getElementById('modelRadioLarge') as HTMLInputElement | null;
  const modelRadioBase = document.getElementById('modelRadioBase') as HTMLInputElement | null;
  const modelCardCohere2b = document.getElementById('modelCardCohere2b') as HTMLElement | null;
  const modelCardCohereNano = document.getElementById('modelCardCohereNano') as HTMLElement | null;
  const modelCardLarge = document.getElementById('modelCardLarge') as HTMLElement | null;
  const modelCardBase = document.getElementById('modelCardBase') as HTMLElement | null;
  const cohere2bRecBadge = document.getElementById('cohere2bRecBadge') as HTMLElement | null;
  const cohereNanoRecBadge = document.getElementById('cohereNanoRecBadge') as HTMLElement | null;
  const baseRecBadge = document.getElementById('baseRecBadge') as HTMLElement | null;
  const activeModelSummaryText = document.getElementById('activeModelSummaryText') as HTMLElement | null;
  const modelMemoryEstimate = document.getElementById('modelMemoryEstimate') as HTMLElement | null;
  const modelTimeEstimate = document.getElementById('modelTimeEstimate') as HTMLElement | null;
  const hardwareAccText = document.getElementById('hardwareAccText') as HTMLElement | null;
  const step3ModelBadge = document.getElementById('step3ModelBadge') as HTMLElement | null;

  // DOM Elements - Mode Switcher (Single Surah vs Salat Jama'ah vs Auto-Detect)
  const modeSingleBtn = document.getElementById('modeSingleBtn') as HTMLButtonElement | null;
  const modeSalatBtn = document.getElementById('modeSalatBtn') as HTMLButtonElement | null;
  const modeAutoBtn = document.getElementById('modeAutoBtn') as HTMLButtonElement | null;
  const activeModeTitle = document.getElementById('activeModeTitle') as HTMLElement | null;
  const activeModeDescription = document.getElementById('activeModeDescription') as HTMLElement | null;
  const salatModeBanner = document.getElementById('salatModeBanner') as HTMLElement | null;
  const autoModeBanner = document.getElementById('autoModeBanner') as HTMLElement | null;
  const singleSurahSelectorCard = document.getElementById('singleSurahSelectorCard') as HTMLElement | null;
  const singleSurahOptionsContainer = document.getElementById('singleSurahOptionsContainer') as HTMLElement | null;

  // Auto-Detect Modal & Step 3 Controls
  const autoDetectModal = document.getElementById('autoDetectModal') as HTMLElement | null;
  const autoDetectModalStatus = document.getElementById('autoDetectModalStatus') as HTMLElement | null;
  const autoDetectModalPercent = document.getElementById('autoDetectModalPercent') as HTMLElement | null;
  const autoDetectModalBar = document.getElementById('autoDetectModalBar') as HTMLElement | null;
  const autoDetectStep3SingleBtn = document.getElementById('autoDetectStep3SingleBtn') as HTMLButtonElement | null;
  const autoDetectStep3SalatBtn = document.getElementById('autoDetectStep3SalatBtn') as HTMLButtonElement | null;
  const autoDetectSummaryBanner = document.getElementById('autoDetectSummaryBanner') as HTMLElement | null;
  const autoDetectSummaryTitle = document.getElementById('autoDetectSummaryTitle') as HTMLElement | null;
  const autoDetectChipsContainer = document.getElementById('autoDetectChipsContainer') as HTMLElement | null;
  const dismissAutoDetectBannerBtn = document.getElementById('dismissAutoDetectBannerBtn') as HTMLButtonElement | null;

  // DOM Elements - Upload Form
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

  // Step 3 Splitter & Salat Elements
  const step3Section = document.getElementById('step3Section') as HTMLElement;
  const step3Title = document.getElementById('step3Title') as HTMLElement | null;
  const step3Subtitle = document.getElementById('step3Subtitle') as HTMLElement | null;
  const singleSurahHeaderControls = document.getElementById('singleSurahHeaderControls') as HTMLElement | null;
  const salatHeaderControls = document.getElementById('salatHeaderControls') as HTMLElement | null;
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
  const resetSplitsBtnBottom = document.getElementById('resetSplitsBtnBottom') as HTMLButtonElement | null;
  const confirmAndAlignBtn = document.getElementById('confirmAndAlignBtn') as HTMLButtonElement;

  // Single Surah Parts Schedule
  const singleSurahPartsContainer = document.getElementById('singleSurahPartsContainer') as HTMLElement | null;
  const partsTableBody = document.getElementById('partsTableBody') as HTMLElement;
  const partsCount = document.getElementById('partsCount') as HTMLElement;
  const step3ScopeSummaryBadge = document.getElementById('step3ScopeSummaryBadge') as HTMLElement;
  const step3SurahText = document.getElementById('step3SurahText') as HTMLElement;
  const step3AyahRangeText = document.getElementById('step3AyahRangeText') as HTMLElement;
  const step3PreamblesText = document.getElementById('step3PreamblesText') as HTMLElement;

  // Salat Jama'ah Segments Table & Controls
  const salatSegmentsContainer = document.getElementById('salatSegmentsContainer') as HTMLElement | null;
  const addFatihahPresetBtn = document.getElementById('addFatihahPresetBtn') as HTMLButtonElement | null;
  const addSurahPresetBtn = document.getElementById('addSurahPresetBtn') as HTMLButtonElement | null;
  const addSalatSegmentFromCurrentBtn = document.getElementById('addSalatSegmentFromCurrentBtn') as HTMLButtonElement | null;
  const salatSegmentsCount = document.getElementById('salatSegmentsCount') as HTMLElement | null;
  const salatSegmentsTableBody = document.getElementById('salatSegmentsTableBody') as HTMLElement | null;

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
  const karaokeVideoContainer = document.getElementById('karaokeVideoContainer') as HTMLElement | null;
  const karaokeVideo = document.getElementById('karaokeVideo') as HTMLVideoElement | null;
  const toggleVideoBtn = document.getElementById('toggleVideoBtn') as HTMLButtonElement | null;
  const toggleVideoBtnText = document.getElementById('toggleVideoBtnText') as HTMLElement | null;
  const karaokeAyahsContainer = document.getElementById('karaokeAyahsContainer') as HTMLElement;
  const downloadJsonBtn = document.getElementById('downloadJsonBtn') as HTMLAnchorElement;
  const toggleJsonBtn = document.getElementById('toggleJsonBtn') as HTMLButtonElement;
  const jsonDrawer = document.getElementById('jsonDrawer') as HTMLElement;
  const jsonPreviewText = document.getElementById('jsonPreviewText') as HTMLElement;
  const copyJsonBtn = document.getElementById('copyJsonBtn') as HTMLButtonElement;

  // Step 1 Section
  const step1Section = document.getElementById('step1Section') as HTMLElement;

  // Reset & Restored Session Elements
  const resetStudioBtn = document.getElementById('resetStudioBtn') as HTMLButtonElement | null;
  const step3ResetBtn = document.getElementById('step3ResetBtn') as HTMLButtonElement | null;
  const step4ResetBtn = document.getElementById('step4ResetBtn') as HTMLButtonElement | null;
  const restoredSessionBanner = document.getElementById('restoredSessionBanner') as HTMLElement | null;
  const restoredSessionTitle = document.getElementById('restoredSessionTitle') as HTMLElement | null;
  const restoredSessionDesc = document.getElementById('restoredSessionDesc') as HTMLElement | null;
  const resumeSessionBtn = document.getElementById('resumeSessionBtn') as HTMLButtonElement | null;
  const clearRestoredSessionBtn = document.getElementById('clearRestoredSessionBtn') as HTMLButtonElement | null;

  resetStudioBtn?.addEventListener('click', () => resetStudio(true));
  step3ResetBtn?.addEventListener('click', () => resetStudio(true));
  step4ResetBtn?.addEventListener('click', () => resetStudio(true));
  clearRestoredSessionBtn?.addEventListener('click', () => resetStudio(true));

  resumeSessionBtn?.addEventListener('click', () => {
    if (state.currentStep === 'step4' && state.karaokeResult) {
      step1Section.classList.add('hidden');
      step3Section.classList.add('hidden');
      step4VerifySection.classList.remove('hidden');
      step4VerifySection.scrollIntoView({ behavior: 'smooth' });
    } else if (state.audioUrl) {
      step1Section.classList.add('hidden');
      initWaveSurferStudio();
    }
  });

  // Window global handlers for inline onclicks
  window.seekToMs = (ms: number) => {
    const activeMedia: HTMLMediaElement = (state.isVideo && karaokeVideo && state.videoUrl) ? karaokeVideo : karaokeAudio;
    if (activeMedia) {
      activeMedia.currentTime = ms / 1000.0;
      karaokeAyahsContainer.querySelectorAll('.word-active').forEach(el => el.classList.remove('word-active'));
      karaokeAyahsContainer.querySelectorAll('.ayah-active').forEach(el => el.classList.remove('ayah-active'));
      karaokeAyahsContainer.querySelectorAll('.preamble-active').forEach(el => el.classList.remove('preamble-active'));
      karaokeAyahsContainer.querySelectorAll('.preamble-row-active').forEach(el => el.classList.remove('preamble-row-active'));
      activeMedia.play();
    }
  };

  window.seekWord = (el: HTMLElement, defaultMs: number) => {
    const activeMedia: HTMLMediaElement = (state.isVideo && karaokeVideo && state.videoUrl) ? karaokeVideo : karaokeAudio;
    if (!activeMedia) return;

    const rawIntervals = el.getAttribute('data-intervals');
    if (rawIntervals) {
      try {
        const intervals = JSON.parse(rawIntervals);
        if (Array.isArray(intervals) && intervals.length > 1) {
          const curMs = activeMedia.currentTime * 1000;
          // If currently near or within the first occurrence, toggle to repeat interval
          const inv0 = intervals[0];
          const inv1 = intervals[1];
          if (curMs >= inv0.start_ms - 300 && curMs < inv1.start_ms - 300) {
            window.seekToMs(inv1.start_ms);
            return;
          } else {
            window.seekToMs(inv0.start_ms);
            return;
          }
        }
      } catch (_) {}
    }
    window.seekToMs(defaultMs);
  };

  window.previewSlice = (startSec: number, endSec: number) => {
    if (studioPlayer) {
      studioPlayer.previewSlice(startSec, endSec);
    }
  };

  window.removeSplit = (index: number) => {
    if (studioPlayer) {
      setActiveSplitPreset(null);
      studioPlayer.removeSplitPoint(index);
      saveStudioSession();
    }
  };

  window.nudgeSplit = (index: number, deltaSec: number) => {
    if (!studioPlayer) return;
    const currentSplits = studioPlayer.getSplitPoints();
    if (index >= 0 && index < currentSplits.length) {
      const dur = studioPlayer.getDuration();
      const prevBound = index > 0 ? currentSplits[index - 1] + 5 : 5;
      const nextBound = index < currentSplits.length - 1 ? currentSplits[index + 1] - 5 : dur - 5;
      const newT = Math.max(prevBound, Math.min(nextBound, currentSplits[index] + deltaSec));
      currentSplits[index] = Math.round(newT * 100) / 100;
      setActiveSplitPreset(null);
      studioPlayer.setSplitPoints(currentSplits, true);
      saveStudioSession();
    }
  };

  window.previewSalatSegment = (startSec: number, endSec: number) => {
    if (studioPlayer) {
      studioPlayer.playSegment(startSec, endSec);
    }
  };

  window.removeSalatSegment = (segId: number) => {
    state.salatSegments = state.salatSegments.filter(s => s.segment_id !== segId);
    if (studioPlayer) {
      studioPlayer.setSalatSegments(state.salatSegments);
    }
    renderSalatSegmentsTable();
    saveStudioSession();
  };

  window.setSegmentTimeFromScrubber = (segId: number, field: 'start' | 'end') => {
    if (!studioPlayer) return;
    const curTime = Math.round(studioPlayer.getCurrentTime() * 100) / 100;
    const seg = state.salatSegments.find(s => s.segment_id === segId);
    if (seg) {
      if (field === 'start') {
        seg.start_sec = curTime;
        if (seg.end_sec <= seg.start_sec) seg.end_sec = Math.round((seg.start_sec + 15) * 100) / 100;
      } else {
        seg.end_sec = curTime;
        if (seg.start_sec >= seg.end_sec) seg.start_sec = Math.max(0, Math.round((seg.end_sec - 15) * 100) / 100);
      }
      studioPlayer.setSalatSegments(state.salatSegments);
      renderSalatSegmentsTable();
      saveStudioSession();
    }
  };

  window.updateSegmentLabel = (segId: number, val: string) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      s.label = val;
      studioPlayer?.setSalatSegments(state.salatSegments);
      saveStudioSession();
    }
  };

  window.updateSegmentSurah = (segId: number, val: number) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      s.surah_number = val;
      const surahObj = state.surahList.find(x => x.number === val);
      if (surahObj) {
        s.start_ayah = 1;
        s.end_ayah = surahObj.ayah_count;
      }
      studioPlayer?.setSalatSegments(state.salatSegments);
      renderSalatSegmentsTable();
      saveStudioSession();
    }
  };

  window.updateSegmentStartAyah = (segId: number, val: number) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      s.start_ayah = Math.max(1, isNaN(val) ? 1 : val);
      saveStudioSession();
    }
  };

  window.updateSegmentEndAyah = (segId: number, val: number) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      s.end_ayah = Math.max(s.start_ayah, isNaN(val) ? s.start_ayah : val);
      saveStudioSession();
    }
  };

  window.updateSegmentStartTime = (segId: number, val: number) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      s.start_sec = Math.max(0, isNaN(val) ? 0 : val);
      studioPlayer?.setSalatSegments(state.salatSegments);
      saveStudioSession();
    }
  };

  window.updateSegmentEndTime = (segId: number, val: number) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      s.end_sec = Math.max(s.start_sec + 0.5, isNaN(val) ? s.start_sec + 1 : val);
      studioPlayer?.setSalatSegments(state.salatSegments);
      saveStudioSession();
    }
  };

  window.updateSegmentPreambles = (segId: number, type: 'istiadha' | 'basmala', val: boolean) => {
    const s = state.salatSegments.find(x => x.segment_id === segId);
    if (s) {
      if (type === 'istiadha') s.has_istiadha = val;
      if (type === 'basmala') s.has_basmala = val;
      saveStudioSession();
    }
  };

  // 1. Initialize Hardware Detection & CPU Management
  let currentHardware: HardwareInfo | null = null;

  async function loadAndSyncHardware(): Promise<void> {
    try {
      currentHardware = await fetchHardware();
      renderHardwareUI(currentHardware);
    } catch (e) {
      console.warn("Failed to fetch full hardware info:", e);
      if (deviceBadgeText) deviceBadgeText.textContent = "Hardware Ready";
    }
  }

  function renderHardwareUI(info: HardwareInfo): void {
    const pct = Math.round((info.active_threads / info.logical_threads) * 100);

    // Update Header Badge
    if (deviceBadgeText) {
      deviceBadgeText.textContent = `${info.physical_cores}C / ${info.logical_threads}T (Active: ${info.active_threads}T)`;
    }

    // Update Step 1 Inline Controls
    const maxThreads = Math.max(12, info.logical_threads);
    if (cpuModelText) cpuModelText.textContent = info.cpu_model;
    if (cpuCoresText) cpuCoresText.textContent = `${info.physical_cores} Cores / ${info.logical_threads} Threads`;
    if (activeThreadsBadge) activeThreadsBadge.textContent = `${info.active_threads} Threads (${pct}%)`;
    if (cpuThreadSlider) {
      cpuThreadSlider.max = String(maxThreads);
      cpuThreadSlider.value = String(info.active_threads);
    }
    if (cpuSliderValue) cpuSliderValue.textContent = `${info.active_threads} Threads`;
    if (cpuWorkerSummary) {
      cpuWorkerSummary.textContent = `Allocating ${info.active_threads} threads runs ${info.num_workers} parallel workers with ${info.threads_per_worker} threads each. Full parallel acceleration across all CPU cores.`;
    }

    // Update Modal
    if (modalPhysicalCores) modalPhysicalCores.textContent = `${info.physical_cores} Cores`;
    if (modalLogicalThreads) modalLogicalThreads.textContent = `${info.logical_threads} Threads`;
    if (modalRam) modalRam.textContent = `${info.ram_available_gb} / ${info.ram_total_gb} GB`;
    if (modalCpuPercent) modalCpuPercent.textContent = `${info.cpu_percent || 0}%`;
    if (modalCpuModel) modalCpuModel.textContent = info.cpu_model;
    if (modalThreadSlider) {
      modalThreadSlider.max = String(maxThreads);
      modalThreadSlider.value = String(info.active_threads);
    }
    if (modalActiveThreadsLabel) {
      modalActiveThreadsLabel.textContent = `${info.active_threads} / ${info.logical_threads} Threads (${pct}%)`;
    }
    if (modalWorkerDetail) {
      modalWorkerDetail.textContent = `Configured for ${info.num_workers} parallel worker instances x ${info.threads_per_worker} threads per worker.`;
    }
  }

  async function applyCpuAllocation(threads: number, save = true): Promise<void> {
    try {
      const updated = await updateHardwareConfig(threads);
      currentHardware = updated;
      state.cpuThreads = threads;
      renderHardwareUI(updated);
      if (save) saveStudioSession();
      if (cpuApplyStatus) {
        cpuApplyStatus.classList.remove('hidden');
        setTimeout(() => cpuApplyStatus.classList.add('hidden'), 2500);
      }
    } catch (e) {
      console.error("Failed to set CPU threads:", e);
    }
  }

  // Header Badge -> Opens Hardware Modal
  deviceBadge?.addEventListener('click', () => {
    hardwareModal?.classList.remove('hidden');
    loadAndSyncHardware();
  });

  closeHardwareModalBtn?.addEventListener('click', () => {
    hardwareModal?.classList.add('hidden');
  });

  hardwareModal?.addEventListener('click', (e) => {
    if (e.target === hardwareModal) {
      hardwareModal.classList.add('hidden');
    }
  });

  saveHardwareConfigBtn?.addEventListener('click', () => {
    hardwareModal?.classList.add('hidden');
  });

  // Step 1 Inline Slider
  cpuThreadSlider?.addEventListener('input', (e) => {
    const val = parseInt((e.target as HTMLInputElement).value, 10);
    if (cpuSliderValue) cpuSliderValue.textContent = `${val} Threads`;
    if (activeThreadsBadge && currentHardware) {
      const pct = Math.round((val / currentHardware.logical_threads) * 100);
      activeThreadsBadge.textContent = `${val} Threads (${pct}%)`;
    }
  });

  cpuThreadSlider?.addEventListener('change', (e) => {
    const val = parseInt((e.target as HTMLInputElement).value, 10);
    applyCpuAllocation(val);
  });

  // Step 1 Presets
  cpuPresetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const th = parseInt(btn.dataset.threads || '8', 10);
      applyCpuAllocation(th);
    });
  });

  // Modal Slider & Presets
  modalThreadSlider?.addEventListener('input', (e) => {
    const val = parseInt((e.target as HTMLInputElement).value, 10);
    if (modalActiveThreadsLabel && currentHardware) {
      const pct = Math.round((val / currentHardware.logical_threads) * 100);
      modalActiveThreadsLabel.textContent = `${val} / ${currentHardware.logical_threads} Threads (${pct}%)`;
    }
  });

  modalThreadSlider?.addEventListener('change', (e) => {
    const val = parseInt((e.target as HTMLInputElement).value, 10);
    applyCpuAllocation(val);
  });

  modalPresetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const th = parseInt(btn.dataset.threads || '8', 10);
      applyCpuAllocation(th);
    });
  });

  // Initial load
  loadAndSyncHardware();

  // Load Surahs & Initialize Combobox & Controls (with built-in 114-Surah fallback)
  function populateSurahOptions(surahs: SurahMeta[]): void {
    let optionsHtml = '';
    surahs.forEach((s: SurahMeta) => {
      optionsHtml += `<option value="${s.number}">${s.number}. ${s.name_en} — ${s.name_ar} (${s.ayah_count} Ayahs)</option>`;
    });
    surahSelect.innerHTML = optionsHtml;
  }

  state.surahList = SURAH_CATALOG;
  populateSurahOptions(state.surahList);
  selectSurah(1, false, 1, 7, false);

  let backendSynced = false;
  try {
    const remoteSurahs = await fetchSurahs();
    if (remoteSurahs.length > 0) {
      state.surahList = remoteSurahs;
      populateSurahOptions(state.surahList);
      selectSurah(state.surahNumber || 1, undefined, undefined, undefined, false);
      backendSynced = true;
    }
  } catch (err) {
    console.warn('Backend surahs not ready yet, using built-in Surah catalog:', err);
  }

  function selectSurah(surahNum: number, isPartial?: boolean, startAyah?: number, endAyah?: number, save = true): void {
    const s = state.surahList.find((item) => item.number === surahNum) || {
      number: 1,
      name_en: 'Al-Faatiha',
      name_ar: 'الفاتحة',
      ayah_count: 7
    };

    state.surahNumber = s.number;
    surahSelect.value = String(s.number);
    selectedSurahNumberBadge.textContent = String(s.number);
    selectedSurahNameEn.textContent = s.name_en;
    selectedSurahNameAr.textContent = s.name_ar;
    surahAyahCount.textContent = `${s.ayah_count} Ayahs`;

    startAyahInput.max = String(s.ayah_count);
    endAyahInput.max = String(s.ayah_count);

    if (isPartial !== undefined) {
      state.isPartial = isPartial;
      if (isPartial) {
        scopePartialBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-950 bg-emerald-400 transition';
        scopeFullBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition';
        ayahRangeInputsContainer.classList.remove('hidden');
      } else {
        scopeFullBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-950 bg-emerald-400 transition';
        scopePartialBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition';
        ayahRangeInputsContainer.classList.add('hidden');
      }
    }

    if (startAyah !== undefined) state.startAyah = startAyah;
    if (endAyah !== undefined) state.endAyah = endAyah;

    if (!state.isPartial) {
      state.startAyah = 1;
      state.endAyah = s.ayah_count;
      startAyahInput.value = '1';
      endAyahInput.value = String(s.ayah_count);
    } else {
      if (state.endAyah > s.ayah_count) state.endAyah = s.ayah_count;
      if (state.startAyah > state.endAyah) state.startAyah = state.endAyah;
      startAyahInput.value = String(state.startAyah);
      endAyahInput.value = String(state.endAyah);
    }

    // Basmala notes (Surah 9 has no Basmala, Surah 1 has Basmala as Ayah 1)
    if (s.number === 9) {
      basmalaSubtitle.textContent = 'Note: Surah At-Tawbah does not have a Basmala';
      hasBasmalaCheckbox.checked = false;
      state.hasBasmala = false;
    } else if (s.number === 1) {
      basmalaSubtitle.textContent = 'In Surah Al-Fatihah, Basmala is canonically Ayah 1';
      hasBasmalaCheckbox.checked = true;
      state.hasBasmala = true;
    } else {
      basmalaSubtitle.textContent = 'Audio begins with Basmala before the Ayahs';
      hasBasmalaCheckbox.checked = true;
      state.hasBasmala = true;
    }

    updateAyahRangeBadge(false);
    updateStep3Summary();
    if (save) saveStudioSession();
  }

  function renderSurahDropdown(filterText: string = ''): void {
    const q = filterText.trim().toLowerCase();
    const matches = q
      ? state.surahList.filter(
          (s) =>
            s.number.toString() === q ||
            s.name_en.toLowerCase().includes(q) ||
            s.name_ar.includes(q)
        )
      : state.surahList;

    if (matches.length === 0) {
      surahDropdownMenu.innerHTML = `<div class="p-4 text-center text-xs text-slate-400">No Surahs found matching "${filterText}"</div>`;
      return;
    }

    surahDropdownMenu.innerHTML = matches
      .map(
        (s) => `
        <div class="surah-option px-4 py-2.5 hover:bg-slate-100 dark:hover:bg-slate-800/80 cursor-pointer flex items-center justify-between transition ${
          s.number === state.surahNumber ? 'bg-emerald-50 dark:bg-emerald-500/10' : ''
        }" data-surah="${s.number}">
          <div class="flex items-center gap-2.5">
            <span class="w-7 h-7 rounded-lg bg-emerald-500/15 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-400 font-bold font-mono flex items-center justify-center text-xs border border-emerald-500/20">${s.number}</span>
            <div>
              <div class="font-semibold text-slate-900 dark:text-white text-xs">${s.name_en}</div>
              <div class="text-[11px] text-slate-500 dark:text-slate-400">${s.ayah_count} Ayahs</div>
            </div>
          </div>
          <div class="font-quran text-slate-700 dark:text-slate-300 text-sm">${s.name_ar}</div>
        </div>
      `
      )
      .join('');
  }

  // Combobox Interactions
  function openSurahDropdown(): void {
    surahDropdownMenu.classList.remove('hidden');
    renderSurahDropdown(surahSearchInput.value);
  }

  function closeSurahDropdown(): void {
    surahDropdownMenu.classList.add('hidden');
  }

  surahSearchInput.addEventListener('focus', openSurahDropdown);
  surahSearchInput.addEventListener('input', () => {
    openSurahDropdown();
  });

  surahDropdownToggleBtn.addEventListener('click', () => {
    if (surahDropdownMenu.classList.contains('hidden')) {
      openSurahDropdown();
      surahSearchInput.focus();
    } else {
      closeSurahDropdown();
    }
  });

  surahDropdownMenu.addEventListener('click', (e) => {
    const option = (e.target as HTMLElement).closest('.surah-option') as HTMLElement;
    if (option) {
      const num = parseInt(option.dataset.surah || '1', 10);
      selectSurah(num);
      surahSearchInput.value = '';
      closeSurahDropdown();
    }
  });

  surahSearchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const firstOption = surahDropdownMenu.querySelector('.surah-option') as HTMLElement;
      if (firstOption) {
        const num = parseInt(firstOption.dataset.surah || '1', 10);
        selectSurah(num);
        surahSearchInput.value = '';
        closeSurahDropdown();
        surahSearchInput.blur();
      }
    } else if (e.key === 'Escape') {
      closeSurahDropdown();
    }
  });

  document.addEventListener('click', (e) => {
    const target = e.target as HTMLElement;
    if (
      !surahSearchInput.contains(target) &&
      !surahDropdownMenu.contains(target) &&
      !surahDropdownToggleBtn.contains(target)
    ) {
      closeSurahDropdown();
    }
  });

  // Scope Toggle (Full Surah vs Partial Range)
  scopeFullBtn.addEventListener('click', () => {
    state.isPartial = false;
    scopeFullBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-950 bg-emerald-400 transition';
    scopePartialBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition';
    ayahRangeInputsContainer.classList.add('hidden');

    const cur = state.surahList.find((s) => s.number === state.surahNumber);
    const maxAyah = cur ? cur.ayah_count : 7;
    state.startAyah = 1;
    state.endAyah = maxAyah;
    startAyahInput.value = '1';
    endAyahInput.value = String(maxAyah);

    updateAyahRangeBadge(false);
    updateStep3Summary();
    saveStudioSession();
  });

  scopePartialBtn.addEventListener('click', () => {
    state.isPartial = true;
    scopePartialBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-950 bg-emerald-400 transition';
    scopeFullBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition';
    ayahRangeInputsContainer.classList.remove('hidden');

    updateAyahRangeBadge(false);
    updateStep3Summary();
    saveStudioSession();
  });

  function updateAyahRangeBadge(save = true): void {
    const cur = state.surahList.find((s) => s.number === state.surahNumber);
    const maxAyah = cur ? cur.ayah_count : 7;

    let startVal = parseInt(startAyahInput.value, 10);
    let endVal = parseInt(endAyahInput.value, 10);

    if (isNaN(startVal)) startVal = 1;
    if (isNaN(endVal)) endVal = maxAyah;

    startVal = Math.max(1, Math.min(startVal, maxAyah));
    endVal = Math.max(startVal, Math.min(endVal, maxAyah));

    state.startAyah = startVal;
    state.endAyah = endVal;

    const count = endVal - startVal + 1;
    ayahRangeSummaryBadge.innerHTML = `<span>Selected: Ayahs ${startVal} to ${endVal}</span><span class="text-slate-400 font-sans">(${count} Ayah${count > 1 ? 's' : ''} total)</span>`;
    updateStep3Summary();
    if (save) saveStudioSession();
  }

  startAyahInput.addEventListener('input', () => updateAyahRangeBadge(true));
  startAyahInput.addEventListener('change', () => {
    updateAyahRangeBadge(true);
    startAyahInput.value = String(state.startAyah);
  });

  endAyahInput.addEventListener('input', () => updateAyahRangeBadge(true));
  endAyahInput.addEventListener('change', () => {
    updateAyahRangeBadge(true);
    endAyahInput.value = String(state.endAyah);
  });

  // Preambles Checkboxes
  hasIstiadhaCheckbox.addEventListener('change', () => {
    state.hasIstiadha = hasIstiadhaCheckbox.checked;
    updateStep3Summary();
    saveStudioSession();
  });

  hasBasmalaCheckbox.addEventListener('change', () => {
    state.hasBasmala = hasBasmalaCheckbox.checked;
    updateStep3Summary();
    saveStudioSession();
  });

  function updateStep3Summary(): void {
    const currentSurah = state.surahList.find((s) => s.number === state.surahNumber);
    if (!currentSurah) return;

    if (step3ScopeSummaryBadge) {
      step3ScopeSummaryBadge.classList.remove('hidden');
    }

    if (step3SurahText) {
      step3SurahText.textContent = `Surah ${currentSurah.number}: ${currentSurah.name_en}`;
    }

    if (step3AyahRangeText) {
      if (state.isPartial) {
        step3AyahRangeText.textContent = `Ayahs ${state.startAyah}–${state.endAyah} (${state.endAyah - state.startAyah + 1} Ayahs)`;
      } else {
        step3AyahRangeText.textContent = `Full (${currentSurah.ayah_count} Ayahs)`;
      }
    }

    if (step3PreamblesText) {
      const preambles: string[] = [];
      if (state.hasIstiadha) preambles.push("Isti'adha");
      if (state.hasBasmala) preambles.push('Basmala');
      step3PreamblesText.textContent = preambles.length > 0 ? preambles.join(' + ') : 'None';
    }

    if (step3ModelBadge) {
      const badgeMap: Record<string, { text: string; cls: string }> = {
        'cohere-2b': { text: '🏆 Cohere 2B', cls: 'text-emerald-700 dark:text-emerald-400 font-semibold font-mono' },
        'cohere-nano': { text: '⚡ Cohere Nano', cls: 'text-sky-700 dark:text-sky-400 font-semibold font-mono' },
        'tarteel-base': { text: '🛡️ Tarteel Base', cls: 'text-slate-700 dark:text-slate-300 font-semibold font-mono' },
        'tarteel-large-v3': { text: '🎯 Large-v3 (Exp)', cls: 'text-amber-700 dark:text-amber-400 font-semibold font-mono' },
      };
      const b = badgeMap[state.modelChoice] || badgeMap['tarteel-base'];
      step3ModelBadge.textContent = b.text;
      step3ModelBadge.className = b.cls;
    }
  }

  // Model Selection Controller
  type ModelId = 'cohere-2b' | 'cohere-nano' | 'tarteel-base' | 'tarteel-large-v3';
  const VALID_MODEL_IDS: ModelId[] = ['cohere-2b', 'cohere-nano', 'tarteel-base', 'tarteel-large-v3'];
  const MODEL_UI_META: Record<ModelId, {
    summary: string;
    memory: string;
    time: string;
    badge: string;
    badgeClass: string;
    activeCardClass: string;
  }> = {
    'cohere-2b': {
      summary: '🏆 Cohere Transcribe 2.0 (2B • Best Accuracy)',
      memory: 'RAM: ~1.35 GB • GTT: ~1.7 GB',
      time: 'Est: ~32s for 6-min audio',
      badge: '🏆 Cohere 2B (Primary)',
      badgeClass: 'text-emerald-700 dark:text-emerald-400 font-semibold font-mono',
      activeCardClass: 'model-select-card relative p-4 rounded-xl border-2 border-emerald-500 bg-emerald-50/40 dark:bg-emerald-950/20 cursor-pointer transition-all shadow-sm flex flex-col justify-between',
    },
    'cohere-nano': {
      summary: '⚡ Cohere Transcribe 2.0 Nano (450M • Fastest)',
      memory: 'RAM: ~630 MB • GTT: ~1.0 GB',
      time: 'Est: ~11s for 6-min audio',
      badge: '⚡ Cohere Nano (Fast)',
      badgeClass: 'text-sky-700 dark:text-sky-400 font-semibold font-mono',
      activeCardClass: 'model-select-card relative p-4 rounded-xl border-2 border-sky-500 bg-sky-50/40 dark:bg-sky-950/20 cursor-pointer transition-all shadow-sm flex flex-col justify-between',
    },
    'tarteel-base': {
      summary: '🛡️ Tarteel Base (Quran Whisper • Fallback)',
      memory: 'RAM: ~150 MB',
      time: 'Est: ~34s for 6-min audio',
      badge: '🛡️ Base (Fallback)',
      badgeClass: 'text-slate-700 dark:text-slate-300 font-semibold font-mono',
      activeCardClass: 'model-select-card relative p-4 rounded-xl border-2 border-emerald-500 bg-emerald-50/40 dark:bg-emerald-950/20 cursor-pointer transition-all shadow-sm flex flex-col justify-between',
    },
    'tarteel-large-v3': {
      summary: '🎯 Tarteel Large-v3 (Community Experimental)',
      memory: 'RAM: ~3.1 GB',
      time: 'Est: ~7m for 6-min audio',
      badge: '🎯 Large-v3 (Exp)',
      badgeClass: 'text-amber-700 dark:text-amber-400 font-semibold font-mono',
      activeCardClass: 'model-select-card relative p-4 rounded-xl border-2 border-amber-500 bg-amber-50/40 dark:bg-amber-950/20 cursor-pointer transition-all shadow-sm flex flex-col justify-between',
    },
  };
  const INACTIVE_CARD_CLASS = 'model-select-card relative p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 cursor-pointer transition-all hover:border-slate-300 dark:hover:border-slate-700 opacity-85 hover:opacity-100 flex flex-col justify-between';

  function updateModelSelection(modelId: ModelId, save = true): void {
    state.modelChoice = modelId;

    const radios: Record<ModelId, HTMLInputElement | null> = {
      'cohere-2b': modelRadioCohere2b,
      'cohere-nano': modelRadioCohereNano,
      'tarteel-base': modelRadioBase,
      'tarteel-large-v3': modelRadioLarge,
    };
    const cards: Record<ModelId, HTMLElement | null> = {
      'cohere-2b': modelCardCohere2b,
      'cohere-nano': modelCardCohereNano,
      'tarteel-base': modelCardBase,
      'tarteel-large-v3': modelCardLarge,
    };
    const meta = MODEL_UI_META[modelId];
    for (const id of VALID_MODEL_IDS) {
      if (radios[id]) radios[id]!.checked = id === modelId;
      if (cards[id]) cards[id]!.className = id === modelId ? meta.activeCardClass : INACTIVE_CARD_CLASS;
    }

    if (activeModelSummaryText) activeModelSummaryText.textContent = meta.summary;
    if (modelMemoryEstimate) modelMemoryEstimate.textContent = meta.memory;
    if (modelTimeEstimate) modelTimeEstimate.textContent = meta.time;
    if (step3ModelBadge) {
      step3ModelBadge.textContent = meta.badge;
      step3ModelBadge.className = meta.badgeClass;
    }

    if (save) saveStudioSession();
  }

  modelCardCohere2b?.addEventListener('click', () => updateModelSelection('cohere-2b'));
  modelCardCohereNano?.addEventListener('click', () => updateModelSelection('cohere-nano'));
  modelCardBase?.addEventListener('click', () => updateModelSelection('tarteel-base'));
  modelCardLarge?.addEventListener('click', () => updateModelSelection('tarteel-large-v3'));
  modelRadioCohere2b?.addEventListener('change', () => updateModelSelection('cohere-2b'));
  modelRadioCohereNano?.addEventListener('change', () => updateModelSelection('cohere-nano'));
  modelRadioBase?.addEventListener('change', () => updateModelSelection('tarteel-base'));
  modelRadioLarge?.addEventListener('change', () => updateModelSelection('tarteel-large-v3'));

  async function loadModelsCatalog(): Promise<void> {
    try {
      const modelsData: ModelsResponse = await fetchModels();
      state.modelsCatalog = modelsData.models;
      const availMap = new Map(modelsData.models.map((m) => [m.id, m.available !== false]));

      if (cohere2bRecBadge && availMap.get('cohere-2b') === false) {
        cohere2bRecBadge.textContent = 'Unavailable → Fallback';
        cohere2bRecBadge.className = 'px-2 py-0.5 text-[10px] font-semibold rounded-full bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30 whitespace-nowrap';
      }
      if (cohereNanoRecBadge && availMap.get('cohere-nano') === false) {
        cohereNanoRecBadge.textContent = 'Unavailable → Fallback';
        cohereNanoRecBadge.className = 'px-2 py-0.5 text-[10px] font-semibold rounded-full bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30 whitespace-nowrap';
      }
      if (baseRecBadge && modelsData.recommended_model === 'tarteel-base') {
        baseRecBadge.textContent = 'Recommended • Active Fallback';
        baseRecBadge.className = 'px-2 py-0.5 text-[10px] font-bold rounded-full bg-emerald-500 text-slate-950 shadow-sm whitespace-nowrap';
      }

      const rawSession = localStorage.getItem(STORAGE_KEY);
      const savedChoice = rawSession ? JSON.parse(rawSession).modelChoice : null;
      const validSaved = (VALID_MODEL_IDS as string[]).includes(savedChoice) && availMap.get(savedChoice) !== false ? (savedChoice as ModelId) : null;
      const backendRec = (VALID_MODEL_IDS as string[]).includes(modelsData.recommended_model)
        ? (modelsData.recommended_model as ModelId)
        : 'tarteel-base';
      updateModelSelection(validSaved || backendRec, false);

      if (hardwareAccText) {
        if (modelsData.device === 'vulkan' && modelsData.vulkan_device) {
          hardwareAccText.textContent = `Vulkan GPU • ${modelsData.vulkan_device}`;
        } else if (modelsData.device === 'mps') {
          hardwareAccText.textContent = `Apple Metal (MPS) ${modelsData.compute_type.toUpperCase()}`;
        } else if (modelsData.device === 'cuda') {
          hardwareAccText.textContent = `NVIDIA CUDA ${modelsData.compute_type.toUpperCase()}`;
        } else {
          hardwareAccText.textContent = `CPU Multi-Core (${modelsData.compute_type})`;
        }
      }
    } catch (e) {
      console.warn('Failed to load models catalog:', e);
      updateModelSelection('tarteel-base');
    }
  }

  await loadModelsCatalog();
  await restoreSavedSession();

  // If the backend was still booting when the desktop window opened, sync once it becomes ready
  if (!backendSynced || !currentHardware || state.modelsCatalog.length === 0) {
    (async () => {
      for (let attempt = 0; attempt < 20; attempt++) {
        await new Promise((r) => setTimeout(r, 1000));
        try {
          await fetchHealth();
          await Promise.all([
            loadAndSyncHardware(),
            loadModelsCatalog(),
            fetchSurahs().then((remoteSurahs) => {
              if (remoteSurahs.length > 0) {
                state.surahList = remoteSurahs;
                populateSurahOptions(state.surahList);
                selectSurah(state.surahNumber || 1, undefined, undefined, undefined, false);
              }
            })
          ]);
          break;
        } catch {
          // Backend still starting up
        }
      }
    })();
  }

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

  // Recitation Mode Switcher
  const inactiveModeBtnClass = 'px-3.5 py-1.5 rounded-lg font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition flex items-center gap-1.5';
  const activeModeBtnClass = 'px-3.5 py-1.5 rounded-lg font-bold text-slate-950 bg-emerald-400 transition flex items-center gap-1.5 shadow-sm';
  const activeAutoBtnClass = 'px-3.5 py-1.5 rounded-lg font-bold text-slate-950 bg-teal-400 transition flex items-center gap-1.5 shadow-sm';

  function setWorkflowMode(mode: 'single' | 'salat_jammat', save = true, isAutoUi = false): void {
    state.mode = mode;
    state.autoDetectMode = isAutoUi;

    modeSingleBtn?.setAttribute('class', (!isAutoUi && mode === 'single') ? activeModeBtnClass : inactiveModeBtnClass);
    modeSalatBtn?.setAttribute('class', (!isAutoUi && mode === 'salat_jammat') ? activeModeBtnClass : inactiveModeBtnClass);
    modeAutoBtn?.setAttribute('class', isAutoUi ? activeAutoBtnClass : inactiveModeBtnClass);

    if (isAutoUi) {
      if (activeModeTitle) activeModeTitle.textContent = '✨ AI Auto-Detect (Single Surah or Jumu\'ah Multi-Segment)';
      if (activeModeDescription) activeModeDescription.textContent = 'Automatically detect Surah(s), Ayah ranges, and cut timestamps across all 114 Surahs.';
      salatModeBanner?.classList.add('hidden');
      autoModeBanner?.classList.remove('hidden');
      singleSurahSelectorCard?.classList.add('hidden');
      singleSurahOptionsContainer?.classList.add('hidden');
      uploadBtnText.textContent = 'Upload Audio & Auto-Detect Surah/Ayahs →';
    } else if (mode === 'single') {
      if (activeModeTitle) activeModeTitle.textContent = '📿 Single Surah Continuous Recitation';
      if (activeModeDescription) activeModeDescription.textContent = 'Align an entire Surah or selected Ayah range from one continuous recording.';
      salatModeBanner?.classList.add('hidden');
      autoModeBanner?.classList.add('hidden');
      singleSurahSelectorCard?.classList.remove('hidden');
      singleSurahOptionsContainer?.classList.remove('hidden');
      uploadBtnText.textContent = 'Normalize Audio & Inspect Duration →';
    } else {
      if (activeModeTitle) activeModeTitle.textContent = '🕌 Salat Jama\'ah (Mosque Prayer) Mode';
      if (activeModeDescription) activeModeDescription.textContent = 'Define recitation segments on the interactive waveform (e.g. Surah Al-Fatihah, then second Surahs per Rak\'ah).';
      salatModeBanner?.classList.remove('hidden');
      autoModeBanner?.classList.add('hidden');
      singleSurahSelectorCard?.classList.add('hidden');
      singleSurahOptionsContainer?.classList.add('hidden');
      uploadBtnText.textContent = 'Extract/Normalize Audio & Open Salat Segment Studio →';
    }
    if (save) saveStudioSession();
  }

  modeSingleBtn?.addEventListener('click', () => setWorkflowMode('single', true, false));
  modeSalatBtn?.addEventListener('click', () => setWorkflowMode('salat_jammat', true, false));
  modeAutoBtn?.addEventListener('click', () => setWorkflowMode('single', true, true));

  function renderAutoDetectSummaryBanner(res: AutoDetectResponse | null): void {
    if (!autoDetectSummaryBanner || !autoDetectChipsContainer || !autoDetectSummaryTitle) return;
    if (!res || !res.segments || res.segments.length === 0) {
      autoDetectSummaryBanner.classList.add('hidden');
      return;
    }
    autoDetectSummaryTitle.textContent = res.summary;
    autoDetectChipsContainer.innerHTML = res.segments.map((seg) => {
      const confPct = Math.round((seg.confidence || 0) * 100);
      const preambles = [
        seg.has_istiadha ? "Isti'adha" : null,
        seg.has_basmala ? 'Basmala' : null,
      ].filter(Boolean).join(' + ');
      return `
        <div class="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white dark:bg-slate-900 border border-teal-500/30 text-xs shadow-sm">
          <span class="font-bold text-teal-700 dark:text-teal-300">${seg.surah_number}:${seg.start_ayah}–${seg.end_ayah}</span>
          <span class="text-slate-700 dark:text-slate-200 font-medium">${seg.surah_name_en}</span>
          <span class="font-quran text-slate-500 dark:text-slate-400 text-sm">${seg.surah_name_ar}</span>
          <span class="font-mono text-[11px] text-slate-500 dark:text-slate-400">[${formatTime(seg.start_sec)}–${formatTime(seg.end_sec)}]</span>
          ${preambles ? `<span class="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300">${preambles}</span>` : ''}
          <span class="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-mono">${confPct}%</span>
        </div>
      `;
    }).join('');
    autoDetectSummaryBanner.classList.remove('hidden');
  }

  dismissAutoDetectBannerBtn?.addEventListener('click', () => {
    autoDetectSummaryBanner?.classList.add('hidden');
  });

  async function executeAutoDetectAndApply(): Promise<void> {
    if (!state.jobId) return;
    if (autoDetectModal && autoDetectModalStatus && autoDetectModalPercent && autoDetectModalBar) {
      autoDetectModalStatus.textContent = 'Initializing 114-Surah Quran index...';
      autoDetectModalPercent.textContent = '5%';
      autoDetectModalBar.style.width = '5%';
      autoDetectModal.classList.remove('hidden');
    }

    try {
      const res = await runAutoDetect(state.jobId, state.modelChoice, (p) => {
        const pct = Math.min(99, Math.max(5, p.progress || 5));
        if (autoDetectModalStatus) autoDetectModalStatus.textContent = p.message || 'Scanning...';
        if (autoDetectModalPercent) autoDetectModalPercent.textContent = `${pct}%`;
        if (autoDetectModalBar) autoDetectModalBar.style.width = `${pct}%`;
      });

      if (autoDetectModalBar) autoDetectModalBar.style.width = '100%';
      if (autoDetectModalPercent) autoDetectModalPercent.textContent = '100%';
      state.autoDetectResult = res;
      state.autoDetectMode = false;

      if (!res.segments || res.segments.length === 0) {
        autoDetectModal?.classList.add('hidden');
        alert('No Quranic recitation segments were confidently detected. You can select the Surah or segments manually.');
        step1Section.classList.add('hidden');
        initWaveSurferStudio();
        return;
      }

      if (res.segments.length === 1) {
        const s0 = res.segments[0];
        const surahMeta = state.surahList.find(s => s.number === s0.surah_number);
        const totalAyahs = surahMeta ? surahMeta.ayah_count : s0.end_ayah;
        const isPartial = s0.start_ayah > 1 || s0.end_ayah < totalAyahs;

        setWorkflowMode('single', false, false);
        selectSurah(s0.surah_number, isPartial, s0.start_ayah, s0.end_ayah, false);
        state.hasIstiadha = Boolean(s0.has_istiadha);
        state.hasBasmala = Boolean(s0.has_basmala);
        hasIstiadhaCheckbox.checked = state.hasIstiadha;
        hasBasmalaCheckbox.checked = state.hasBasmala;
        state.recitationStartSec = s0.start_sec > 1.0 ? s0.start_sec : null;
      } else {
        setWorkflowMode('salat_jammat', false, false);
        state.salatSegments = res.segments.map((seg) => ({
          segment_id: seg.segment_id,
          label: seg.label,
          surah_number: seg.surah_number,
          start_ayah: seg.start_ayah,
          end_ayah: seg.end_ayah,
          start_sec: seg.start_sec,
          end_sec: seg.end_sec,
          has_istiadha: seg.has_istiadha,
          has_basmala: seg.has_basmala,
        }));
      }

      autoDetectModal?.classList.add('hidden');
      updateStep3Summary();
      renderAutoDetectSummaryBanner(res);
      saveStudioSession('step3');
      step1Section.classList.add('hidden');
      initWaveSurferStudio();
    } catch (err: any) {
      autoDetectModal?.classList.add('hidden');
      console.error('Auto-detect failed:', err);
      alert('Auto-detection error: ' + err.message);
    }
  }

  autoDetectStep3SingleBtn?.addEventListener('click', executeAutoDetectAndApply);
  autoDetectStep3SalatBtn?.addEventListener('click', executeAutoDetectAndApply);

  // Preset Buttons for Salat Jama'ah Segments
  addFatihahPresetBtn?.addEventListener('click', () => {
    const nextId = state.salatSegments.length > 0 ? Math.max(...state.salatSegments.map(s => s.segment_id)) + 1 : 1;
    const curTime = studioPlayer ? Math.round(studioPlayer.getCurrentTime() * 100) / 100 : 0;
    const dur = state.audioDurationSec || (studioPlayer ? studioPlayer.getDuration() : 60);
    const rakahNum = state.salatSegments.filter(s => s.surah_number === 1).length + 1;

    state.salatSegments.push({
      segment_id: nextId,
      label: `Rak'ah ${rakahNum}: Surah Al-Fatihah`,
      surah_number: 1,
      start_ayah: 1,
      end_ayah: 7,
      start_sec: curTime,
      end_sec: Math.min(dur, Math.round((curTime + 45.0) * 10) / 10),
      has_istiadha: rakahNum === 1,
      has_basmala: true
    });
    studioPlayer?.setSalatSegments(state.salatSegments);
    renderSalatSegmentsTable();
    saveStudioSession();
  });

  addSurahPresetBtn?.addEventListener('click', () => {
    const nextId = state.salatSegments.length > 0 ? Math.max(...state.salatSegments.map(s => s.segment_id)) + 1 : 1;
    const lastSeg = state.salatSegments[state.salatSegments.length - 1];
    const curTime = lastSeg ? lastSeg.end_sec + 2.0 : (studioPlayer ? Math.round(studioPlayer.getCurrentTime() * 100) / 100 : 0);
    const dur = state.audioDurationSec || (studioPlayer ? studioPlayer.getDuration() : 120);
    const rakahNum = state.salatSegments.filter(s => s.surah_number === 1).length || 1;

    state.salatSegments.push({
      segment_id: nextId,
      label: `Rak'ah ${rakahNum}: Second Surah`,
      surah_number: 112,
      start_ayah: 1,
      end_ayah: 4,
      start_sec: Math.min(dur - 5.0, Math.round(curTime * 10) / 10),
      end_sec: Math.min(dur, Math.round((curTime + 30.0) * 10) / 10),
      has_istiadha: false,
      has_basmala: true
    });
    studioPlayer?.setSalatSegments(state.salatSegments);
    renderSalatSegmentsTable();
    saveStudioSession();
  });

  addSalatSegmentFromCurrentBtn?.addEventListener('click', () => {
    if (!studioPlayer) return;
    const curTime = Math.round(studioPlayer.getCurrentTime() * 100) / 100;
    const dur = studioPlayer.getDuration();
    const nextId = state.salatSegments.length > 0 ? Math.max(...state.salatSegments.map(s => s.segment_id)) + 1 : 1;
    state.salatSegments.push({
      segment_id: nextId,
      label: `Recitation Part ${nextId}`,
      surah_number: 1,
      start_ayah: 1,
      end_ayah: 7,
      start_sec: curTime,
      end_sec: Math.min(dur, Math.round((curTime + 30.0) * 10) / 10),
      has_istiadha: false,
      has_basmala: true
    });
    studioPlayer.setSalatSegments(state.salatSegments);
    renderSalatSegmentsTable();
    saveStudioSession();
  });

  function renderSalatSegmentsTable(): void {
    if (!salatSegmentsTableBody) return;
    if (salatSegmentsCount) {
      salatSegmentsCount.textContent = `${state.salatSegments.length} Segment${state.salatSegments.length !== 1 ? 's' : ''}`;
    }

    if (state.salatSegments.length === 0) {
      salatSegmentsTableBody.innerHTML = `
        <tr>
          <td colspan="7" class="p-6 text-center text-xs text-slate-400">
            No recitation segments defined yet. Click <span class="font-bold text-emerald-400">+ Add Surah Al-Fatihah</span> above or set from timeline.
          </td>
        </tr>
      `;
      return;
    }

    let html = '';
    state.salatSegments.forEach((seg) => {
      const dur = Math.max(0, seg.end_sec - seg.start_sec);
      const surahOptions = state.surahList.map(s => `
        <option value="${s.number}" ${s.number === seg.surah_number ? 'selected' : ''}>
          ${s.number}. ${s.name_en} (${s.ayah_count} Ayahs)
        </option>
      `).join('');

      html += `
        <tr class="hover:bg-slate-50 dark:hover:bg-slate-900/50 transition">
          <td class="px-3 py-2.5">
            <input type="text" value="${seg.label}" class="w-full bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded px-2 py-1 text-xs text-slate-800 dark:text-slate-200 font-sans" onchange="window.updateSegmentLabel(${seg.segment_id}, this.value)" placeholder="Segment name...">
          </td>
          <td class="px-3 py-2.5">
            <select class="w-full bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded px-2 py-1 text-xs text-slate-800 dark:text-slate-200 font-sans" onchange="window.updateSegmentSurah(${seg.segment_id}, parseInt(this.value, 10))">
              ${surahOptions}
            </select>
          </td>
          <td class="px-3 py-2.5">
            <div class="flex items-center gap-1 font-mono text-xs">
              <input type="number" min="1" max="286" value="${seg.start_ayah}" class="w-12 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded px-1.5 py-1 text-center" onchange="window.updateSegmentStartAyah(${seg.segment_id}, parseInt(this.value, 10))">
              <span>–</span>
              <input type="number" min="1" max="286" value="${seg.end_ayah}" class="w-12 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded px-1.5 py-1 text-center" onchange="window.updateSegmentEndAyah(${seg.segment_id}, parseInt(this.value, 10))">
            </div>
          </td>
          <td class="px-3 py-2.5">
            <div class="flex items-center gap-1 font-mono text-xs">
              <input type="number" step="0.1" min="0" value="${seg.start_sec}" class="w-16 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded px-1.5 py-1 text-center" onchange="window.updateSegmentStartTime(${seg.segment_id}, parseFloat(this.value))">
              <button class="px-1.5 py-1 text-[10px] rounded bg-slate-200 dark:bg-slate-800 hover:bg-emerald-500 hover:text-slate-950 transition cursor-pointer" title="Set start time to current player position" onclick="window.setSegmentTimeFromScrubber(${seg.segment_id}, 'start')">⏱️</button>
            </div>
          </td>
          <td class="px-3 py-2.5">
            <div class="flex items-center gap-1 font-mono text-xs">
              <input type="number" step="0.1" min="0" value="${seg.end_sec}" class="w-16 bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded px-1.5 py-1 text-center" onchange="window.updateSegmentEndTime(${seg.segment_id}, parseFloat(this.value))">
              <button class="px-1.5 py-1 text-[10px] rounded bg-slate-200 dark:bg-slate-800 hover:bg-emerald-500 hover:text-slate-950 transition cursor-pointer" title="Set end time to current player position" onclick="window.setSegmentTimeFromScrubber(${seg.segment_id}, 'end')">⏱️</button>
            </div>
          </td>
          <td class="px-3 py-2.5 text-center">
            <div class="inline-flex items-center gap-2 text-[11px] font-sans">
              <label class="flex items-center gap-1 cursor-pointer" title="Isti'adha (A'udhu billah)">
                <input type="checkbox" ${seg.has_istiadha ? 'checked' : ''} onchange="window.updateSegmentPreambles(${seg.segment_id}, 'istiadha', this.checked)" class="rounded text-emerald-500">
                <span>Ist.</span>
              </label>
              <label class="flex items-center gap-1 cursor-pointer" title="Basmala (Bismillah)">
                <input type="checkbox" ${seg.has_basmala ? 'checked' : ''} onchange="window.updateSegmentPreambles(${seg.segment_id}, 'basmala', this.checked)" class="rounded text-emerald-500">
                <span>Bas.</span>
              </label>
            </div>
          </td>
          <td class="px-3 py-2.5 text-right space-x-1">
            <button class="px-2 py-1 rounded text-xs bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 transition cursor-pointer" onclick="window.previewSalatSegment(${seg.start_sec}, ${seg.end_sec})" title="Preview this segment slice">
              ▶ Play (${formatTime(dur)})
            </button>
            <button class="px-2 py-1 rounded text-xs bg-rose-50 dark:bg-rose-500/10 hover:bg-rose-100 dark:hover:bg-rose-500/20 text-rose-600 dark:text-rose-400 transition cursor-pointer" onclick="window.removeSalatSegment(${seg.segment_id})" title="Delete segment">
              🗑️
            </button>
          </td>
        </tr>
      `;
    });

    salatSegmentsTableBody.innerHTML = html;
  }

  function isVideoFileName(filename: string): boolean {
    const ext = filename.slice(filename.lastIndexOf('.')).toLowerCase();
    return ['.mp4', '.mkv', '.webm', '.mov', '.avi', '.m4v', '.3gp', '.flv', '.ts', '.wmv'].includes(ext);
  }

  function handleFileSelected(file: File): void {
    const isVideo = isVideoFileName(file.name);
    fileNameDisplay.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    if (isVideo) {
      filePromptText.innerHTML = `<span class="text-emerald-400 font-semibold">✓ Video file selected (audio track will be extracted)</span>`;
    } else {
      filePromptText.innerHTML = `<span class="text-emerald-400 font-semibold">✓ Audio file selected</span>`;
    }
  }

  // Submit audio upload
  uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const files = audioFileInput.files;
    if (!files || files.length === 0) {
      alert('Please select an audio or video recitation file first.');
      return;
    }

    const file = files[0];
    const isVideo = isVideoFileName(file.name);

    uploadBtn.disabled = true;
    uploadBtnSpinner.classList.remove('hidden');
    uploadBtnText.textContent = isVideo ? 'Extracting audio from video via FFmpeg...' : 'Normalizing audio via FFmpeg...';

    try {
      const data = await uploadAudioFile(
        file,
        state.surahNumber,
        state.startAyah,
        state.isPartial ? state.endAyah : null,
        state.hasIstiadha,
        state.hasBasmala,
        state.modelChoice
      );
      state.jobId = data.job_id;
      state.filename = file.name;
      state.audioDurationSec = data.duration_sec;
      state.audioDurationFormatted = data.duration_formatted;
      state.audioUrl = apiUrl(data.audio_url);
      state.isVideo = Boolean(data.is_video);
      state.videoUrl = data.video_url ? apiUrl(data.video_url) : null;
      state.splitPoints = [];
      state.recitationStartSec = null;
      setActiveSplitPreset(null);
      state.currentStep = 'step3';

      // Update Step 3 Summary badge
      updateStep3Summary();

      if (state.autoDetectMode) {
        await executeAutoDetectAndApply();
      } else if (state.mode === 'salat_jammat') {
        // In Salat Jama'ah mode: Initialize default segments and proceed directly to Step 3 timeline
        if (state.salatSegments.length === 0) {
          const mid = Math.min(45.0, Math.round(data.duration_sec * 0.4 * 10) / 10);
          state.salatSegments = [
            {
              segment_id: 1,
              label: "Rak'ah 1: Surah Al-Fatihah",
              surah_number: 1,
              start_ayah: 1,
              end_ayah: 7,
              start_sec: 0.0,
              end_sec: mid,
              has_istiadha: true,
              has_basmala: true
            },
            {
              segment_id: 2,
              label: "Rak'ah 1: Second Surah",
              surah_number: 112,
              start_ayah: 1,
              end_ayah: 4,
              start_sec: Math.min(data.duration_sec - 1.0, mid + 2.0),
              end_sec: Math.round(data.duration_sec * 10) / 10,
              has_istiadha: false,
              has_basmala: true
            }
          ];
        }
        saveStudioSession('step3');
        step1Section.classList.add('hidden');
        initWaveSurferStudio();
      } else {
        saveStudioSession('step3');
        // Show Step 2 Modal
        modalDurationText.textContent = state.audioDurationFormatted;
        splitPromptModal.classList.remove('hidden');
      }
    } catch (err: any) {
      console.error(err);
      alert('Upload error: ' + err.message);
    } finally {
      uploadBtn.disabled = false;
      uploadBtnSpinner.classList.add('hidden');
      uploadBtnText.textContent = state.autoDetectMode
        ? 'Upload Audio & Auto-Detect Surah/Ayahs →'
        : (state.mode === 'salat_jammat' ? 'Extract/Normalize Audio & Open Salat Segment Studio →' : 'Normalize Audio & Inspect Duration →');
    }
  });

  // Step 2 Modal Options & Smart Presets
  const splitPreset5mBtn = document.getElementById('splitPreset5mBtn');
  const splitPreset10mBtn = document.getElementById('splitPreset10mBtn');
  const splitPreset15mBtn = document.getElementById('splitPreset15mBtn');
  const splitPresetAutoWaqfBtn = document.getElementById('splitPresetAutoWaqfBtn');

  splitPreset5mBtn?.addEventListener('click', () => applySplitPreset(5));
  splitPreset10mBtn?.addEventListener('click', () => applySplitPreset(10));
  splitPreset15mBtn?.addEventListener('click', () => applySplitPreset(15));
  splitPresetAutoWaqfBtn?.addEventListener('click', () => applyAutoWaqfSplits());

  // Timeline Quick Presets
  const timelinePreset5mBtn = document.getElementById('timelinePreset5mBtn') as HTMLButtonElement | null;
  const timelinePreset10mBtn = document.getElementById('timelinePreset10mBtn') as HTMLButtonElement | null;
  const timelinePreset15mBtn = document.getElementById('timelinePreset15mBtn') as HTMLButtonElement | null;
  const timelinePreset20mBtn = document.getElementById('timelinePreset20mBtn') as HTMLButtonElement | null;

  timelinePreset5mBtn?.addEventListener('click', () => applySplitPreset(5));
  timelinePreset10mBtn?.addEventListener('click', () => applySplitPreset(10));
  timelinePreset15mBtn?.addEventListener('click', () => applySplitPreset(15));
  timelinePreset20mBtn?.addEventListener('click', () => applySplitPreset(20));

  let isCalculatingSplits = false;

  function setActiveSplitPreset(preset: 5 | 10 | 15 | 20 | 'auto' | null): void {
    state.activeSplitPreset = preset;
    const presetVal = preset === null ? '' : String(preset);

    document.querySelectorAll<HTMLButtonElement>('[data-timeline-preset]').forEach((btn) => {
      const isMatch = presetVal !== '' && btn.dataset.timelinePreset === presetVal;
      btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    });

    document.querySelectorAll<HTMLButtonElement>('[data-split-preset]').forEach((btn) => {
      const isMatch = presetVal !== '' && btn.dataset.splitPreset === presetVal;
      btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    });
  }

  function setSplitPresetLoading(loading: boolean): void {
    isCalculatingSplits = loading;
    document.querySelectorAll<HTMLButtonElement>('[data-timeline-preset], [data-split-preset]').forEach((btn) => {
      btn.setAttribute('aria-disabled', loading ? 'true' : 'false');
    });
    if (autoSuggestBtn) {
      autoSuggestBtn.disabled = loading;
    }
  }

  async function applySplitPreset(targetPartDurationMin: 5 | 10 | 15 | 20): Promise<void> {
    if (!state.jobId || isCalculatingSplits) return;
    setActiveSplitPreset(targetPartDurationMin);
    setSplitPresetLoading(true);
    try {
      if (splitPromptModal) splitPromptModal.classList.add('hidden');
      if (step1Section) step1Section.classList.add('hidden');
      if (!studioPlayer || step3Section.classList.contains('hidden')) {
        initWaveSurferStudio();
      }
      const splits = await fetchSuggestedSplits(
        state.jobId,
        targetPartDurationMin,
        undefined,
        state.surahNumber,
        state.startAyah,
        state.isPartial ? state.endAyah : null
      );
      state.splitPoints = splits;
      if (studioPlayer) {
        studioPlayer.setSplitPoints(splits, false);
      }
      updatePartsTable();
      saveStudioSession();
    } catch (err: any) {
      console.error(err);
      alert('Error calculating split preset: ' + err.message);
    } finally {
      setSplitPresetLoading(false);
    }
  }

  async function applyAutoWaqfSplits(): Promise<void> {
    if (!state.jobId || isCalculatingSplits) return;
    setActiveSplitPreset('auto');
    setSplitPresetLoading(true);
    if (autoSuggestBtn) {
      autoSuggestBtn.innerHTML = `<span>⏳</span><span>Finding Ayah pauses...</span>`;
    }
    try {
      if (splitPromptModal) splitPromptModal.classList.add('hidden');
      if (step1Section) step1Section.classList.add('hidden');
      if (!studioPlayer || step3Section.classList.contains('hidden')) {
        initWaveSurferStudio();
      }
      const splits = await fetchSuggestedSplits(
        state.jobId,
        undefined,
        undefined,
        state.surahNumber,
        state.startAyah,
        state.isPartial ? state.endAyah : null
      );
      state.splitPoints = splits;
      if (studioPlayer) {
        studioPlayer.setSplitPoints(splits, false);
      }
      updatePartsTable();
      saveStudioSession();
      if (splits.length === 0) {
        alert('No long pauses (>= 0.35s) found outside short audio. You can manually add split markers with "S".');
      }
    } catch (err: any) {
      console.error(err);
      alert('Error detecting silence waqf pauses: ' + err.message);
    } finally {
      setSplitPresetLoading(false);
      if (autoSuggestBtn) {
        autoSuggestBtn.innerHTML = `<span>✨</span><span>Auto-Waqf Silences</span>`;
      }
    }
  }

  modalOptionA.addEventListener('click', () => {
    splitPromptModal.classList.add('hidden');
    step1Section.classList.add('hidden');
    setActiveSplitPreset(null);
    initWaveSurferStudio();
  });

  modalOptionB.addEventListener('click', () => {
    splitPromptModal.classList.add('hidden');
    step1Section.classList.add('hidden');
    state.splitPoints = [];
    setActiveSplitPreset(null);
    startAlignmentPipeline();
  });

  // Step 3 WaveSurfer Timeline Initialization
  function initWaveSurferStudio(): void {
    state.currentStep = 'step3';
    step1Section.classList.add('hidden');
    step3Section.classList.remove('hidden');
    step3Section.scrollIntoView({ behavior: 'smooth' });

    if (studioPlayer) {
      studioPlayer.destroy();
    }
    window.removeEventListener('keydown', handleTimelineKeys);

    if (state.mode === 'salat_jammat') {
      if (step3Title) step3Title.textContent = "🕌 Salat Jama'ah Recitation Timeline & Segments";
      if (step3Subtitle) step3Subtitle.textContent = "Position each recitation part of the prayer on the timeline. Drag colored blocks on waveform or edit the table.";
      singleSurahHeaderControls?.classList.add('hidden');
      salatHeaderControls?.classList.remove('hidden');
      singleSurahPartsContainer?.classList.add('hidden');
      salatSegmentsContainer?.classList.remove('hidden');
      resetSplitsBtn?.classList.add('hidden');
      step3ScopeSummaryBadge?.classList.add('hidden');
    } else {
      if (step3Title) step3Title.textContent = "Interactive Waveform Splitter Timeline";
      if (step3Subtitle) step3Subtitle.textContent = "Listen to the recitation, find natural waqf/breath pauses, and slice the audio into parts.";
      singleSurahHeaderControls?.classList.remove('hidden');
      salatHeaderControls?.classList.add('hidden');
      singleSurahPartsContainer?.classList.remove('hidden');
      salatSegmentsContainer?.classList.add('hidden');
      resetSplitsBtn?.classList.remove('hidden');
      setActiveSplitPreset(state.activeSplitPreset ?? null);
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
        if (state.mode === 'salat_jammat') {
          studioPlayer?.setSalatSegments(state.salatSegments);
          renderSalatSegmentsTable();
        } else {
          updatePartsTable();
        }
      },
      onSplitPointsChange: (splits, userInitiated) => {
        state.splitPoints = splits;
        if (userInitiated) {
          setActiveSplitPreset(null);
        }
        updatePartsTable();
        saveStudioSession();
      },
      onSalatSegmentsChange: (segs) => {
        state.salatSegments = segs;
        renderSalatSegmentsTable();
        saveStudioSession();
      },
      onPlayStateChange: (isPlaying) => {
        playPauseIcon.textContent = isPlaying ? '❚❚' : '▶';
      }
    });

    if (state.mode === 'salat_jammat') {
      studioPlayer.setSalatSegments(state.salatSegments);
      renderSalatSegmentsTable();
    } else {
      if (state.splitPoints.length > 0) {
        studioPlayer.setSplitPoints(state.splitPoints, false);
      }
      if (state.recitationStartSec !== null) {
        studioPlayer.setRecitationStart(state.recitationStartSec);
        recitationStartBtnText.textContent = `Start: ${state.recitationStartSec.toFixed(2)}s ✕`;
        setRecitationStartBtn.classList.remove('bg-amber-500/10', 'border-amber-500/30');
        setRecitationStartBtn.classList.add('bg-amber-500/40', 'border-amber-400');
      }
    }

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
      recitationStartBtnText.textContent = "Recitation Start (R)";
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
    saveStudioSession();
  }

  setRecitationStartBtn.addEventListener('click', toggleRecitationStart);

  playPauseBtn.addEventListener('click', () => {
    if (!studioPlayer) return;
    studioPlayer.playPause();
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
      saveStudioSession();
    }
  });

  const handleResetSplits = () => {
    setActiveSplitPreset(null);
    studioPlayer?.resetSplits();
    saveStudioSession();
  };

  resetSplitsBtn.addEventListener('click', handleResetSplits);
  resetSplitsBtnBottom?.addEventListener('click', handleResetSplits);

  autoSuggestBtn.addEventListener('click', () => applyAutoWaqfSplits());

  function updatePartsTable(): void {
    const totalDur = state.audioDurationSec || (studioPlayer ? studioPlayer.getDuration() : 0);
    const bounds = [0, ...state.splitPoints, totalDur];
    const totalParts = bounds.length - 1;
    if (partsCount) {
      partsCount.textContent = `${totalParts} Part${totalParts > 1 ? 's' : ''}`;
    }

    const PART_THEMES = [
      { border: 'border-emerald-500/40', bg: 'bg-emerald-500/10', text: 'text-emerald-700 dark:text-emerald-300', dot: 'bg-emerald-500' },
      { border: 'border-blue-500/40', bg: 'bg-blue-500/10', text: 'text-blue-700 dark:text-blue-300', dot: 'bg-blue-500' },
      { border: 'border-purple-500/40', bg: 'bg-purple-500/10', text: 'text-purple-700 dark:text-purple-300', dot: 'bg-purple-500' },
      { border: 'border-amber-500/40', bg: 'bg-amber-500/10', text: 'text-amber-700 dark:text-amber-300', dot: 'bg-amber-500' },
      { border: 'border-pink-500/40', bg: 'bg-pink-500/10', text: 'text-pink-700 dark:text-pink-300', dot: 'bg-pink-500' },
      { border: 'border-teal-500/40', bg: 'bg-teal-500/10', text: 'text-teal-700 dark:text-teal-300', dot: 'bg-teal-500' }
    ];

    let cardsHtml = '';
    let tableHtml = '';

    for (let i = 0; i < totalParts; i++) {
      const pStart = bounds[i];
      const pEnd = bounds[i + 1];
      const pDur = pEnd - pStart;
      const partNum = i + 1;
      const theme = PART_THEMES[i % PART_THEMES.length];
      const isLastPart = (i === totalParts - 1);

      // 1. Interactive Card
      cardsHtml += `
        <div class="rounded-2xl border ${theme.border} bg-white dark:bg-slate-900/90 p-4 shadow-sm hover:shadow-md transition space-y-3">
          <div class="flex items-center justify-between">
            <div class="flex items-center gap-2">
              <span class="w-2.5 h-2.5 rounded-full ${theme.dot}"></span>
              <span class="text-xs font-bold uppercase tracking-wider ${theme.text}">Part ${partNum}</span>
            </div>
            <span class="text-xs font-mono font-semibold px-2 py-0.5 rounded-md ${theme.bg} ${theme.text}">
              ${formatTime(pDur)}
            </span>
          </div>

          <div class="flex items-baseline justify-between text-xs font-mono text-slate-600 dark:text-slate-300 bg-slate-50 dark:bg-slate-950 px-3 py-2 rounded-xl border border-slate-200/70 dark:border-slate-800/70">
            <span>${formatTime(pStart)}</span>
            <span class="text-slate-400">→</span>
            <span>${formatTime(pEnd)}</span>
          </div>

          <!-- Preview & Slicing actions -->
          <div class="flex items-center justify-between gap-1 pt-1">
            <div class="flex items-center gap-1.5">
              <button type="button" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 transition cursor-pointer flex items-center gap-1" onclick="window.previewSlice(${pStart}, ${Math.min(pStart + 5, pEnd)})" title="Play first 5 seconds of this part">
                <span>▶ Start</span>
              </button>
              <button type="button" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 transition cursor-pointer flex items-center gap-1" onclick="window.previewSlice(${Math.max(pStart, pEnd - 5)}, ${pEnd})" title="Play last 5 seconds of this part">
                <span>▶ End</span>
              </button>
            </div>

            ${!isLastPart ? `
              <div class="flex items-center gap-1">
                <button type="button" class="px-1.5 py-1 rounded text-[11px] font-mono text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer" onclick="window.nudgeSplit(${i}, -5)" title="Nudge split boundary 5s earlier">-5s</button>
                <button type="button" class="px-1.5 py-1 rounded text-[11px] font-mono text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer" onclick="window.nudgeSplit(${i}, 5)" title="Nudge split boundary 5s later">+5s</button>
                <button type="button" class="p-1.5 rounded-lg text-rose-500 hover:bg-rose-500/10 transition cursor-pointer" onclick="window.removeSplit(${i})" title="Remove this split point">
                  <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" /></svg>
                </button>
              </div>
            ` : `<span class="text-[11px] text-slate-400 font-medium px-2">End of audio</span>`}
          </div>
        </div>
      `;

      // 2. Detailed Table Row
      tableHtml += `
        <tr class="hover:bg-slate-50 dark:hover:bg-slate-900/50 transition">
          <td class="px-4 py-3 font-semibold text-emerald-600 dark:text-emerald-400">Part ${partNum}</td>
          <td class="px-4 py-3">${formatTime(pStart)}</td>
          <td class="px-4 py-3">${formatTime(pEnd)}</td>
          <td class="px-4 py-3 text-slate-500 dark:text-slate-400">${formatTime(pDur)}</td>
          <td class="px-4 py-3 space-x-2">
            <button class="preview-btn text-xs bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 px-2 py-1 rounded transition" onclick="window.previewSlice(${pStart}, ${Math.min(pStart + 3, pEnd)})">
              ▶ First 3s
            </button>
            <button class="preview-btn text-xs bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 px-2 py-1 rounded transition" onclick="window.previewSlice(${Math.max(pStart, pEnd - 3)}, ${pEnd})">
              ▶ Last 3s
            </button>
          </td>
          <td class="px-4 py-3 text-right">
            ${
              i < state.splitPoints.length
                ? `<button class="text-rose-600 dark:text-rose-400 hover:text-rose-700 dark:hover:text-rose-300 text-xs px-2 py-1 rounded bg-rose-50 dark:bg-rose-500/10 hover:bg-rose-100 dark:hover:bg-rose-500/20 transition" onclick="window.removeSplit(${i})">Remove Split</button>`
                : `<span class="text-slate-400 dark:text-slate-500 text-xs">End of audio</span>`
            }
          </td>
        </tr>
      `;
    }

    const cardsGrid = document.getElementById('partsCardsGrid');
    if (cardsGrid) cardsGrid.innerHTML = cardsHtml;
    if (partsTableBody) partsTableBody.innerHTML = tableHtml;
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
      if (state.autoDetectMode) {
        await executeAutoDetectAndApply();
      } else if (state.mode === 'salat_jammat') {
        if (state.salatSegments.length === 0) {
          alert('Please add at least one recitation segment for the prayer.');
          return;
        }
        await startMultiAlignment({
          job_id: state.jobId!,
          mode: 'salat_jammat',
          segments: state.salatSegments,
          model_choice: state.modelChoice
        });
      } else {
        await startAlignment({
          job_id: state.jobId!,
          surah_number: state.surahNumber,
          start_ayah: state.startAyah,
          end_ayah: state.isPartial ? state.endAyah : null,
          has_istiadha: state.hasIstiadha,
          has_basmala: state.hasBasmala,
          split_points: state.splitPoints,
          recitation_start_sec: state.recitationStartSec,
          model_choice: state.modelChoice
        });
      }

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

        // Handle server-side job failure cleanly instead of staying stuck on progress bar
        if (data.stage === 'failed') {
          if (progressEventSource) {
            progressEventSource.close();
            progressEventSource = null;
          }
          step4ProgressSection.classList.add('hidden');
          initWaveSurferStudio();
          alert('Alignment failed: ' + (data.message || 'Unknown error'));
          return;
        }

        // Only transition to Step 4 when alignment has genuinely completed 100%
        const isJobComplete = (data.stage === 'complete' || data.stage === 'completed') && (percent >= 98 || (data.percent || 0) >= 100);

        if (isJobComplete || percent >= 100) {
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
  async function loadFinalResultAndKaraoke(cachedResult?: AlignmentResult): Promise<void> {
    try {
      const result: AlignmentResult = cachedResult || await fetchAlignmentResult(state.jobId!);
      state.karaokeResult = result;
      state.currentStep = 'step4';

      if (result.is_video !== undefined) {
        state.isVideo = Boolean(result.is_video);
        state.videoUrl = result.video_url ? apiUrl(result.video_url) : state.videoUrl;
      }
      if (!state.audioUrl && result.audio_url) {
        state.audioUrl = apiUrl(result.audio_url);
      }

      step1Section.classList.add('hidden');
      step3Section.classList.add('hidden');
      step4ProgressSection.classList.add('hidden');
      step4VerifySection.classList.remove('hidden');
      step4VerifySection.scrollIntoView({ behavior: 'smooth' });

      downloadJsonBtn.href = apiUrl(`/api/export/${state.jobId}`);
      if (result.mode === 'salat_jammat' || (result.segments && result.segments.length > 0)) {
        downloadJsonBtn.download = `salat_jammat_${state.jobId?.slice(0, 8)}_timestamps.json`;
      } else {
        downloadJsonBtn.download = `surah_${result.surah_number}_timestamps.json`;
      }
      jsonPreviewText.textContent = JSON.stringify(result, null, 2);

      if (result.mode === 'salat_jammat' || (result.segments && result.segments.length > 0)) {
        const segCount = result.segments?.length || 0;
        karaokeSurahTitle.textContent = `🕌 Salat Jama'ah Recitation (${segCount} Segment${segCount !== 1 ? 's' : ''})`;
      } else if (result.is_partial && result.start_ayah && result.end_ayah) {
        karaokeSurahTitle.textContent = `${result.surah_number || ''}. ${result.surah_name_en || 'Recitation'} (${result.surah_name_ar || ''}) — Ayahs ${result.start_ayah} to ${result.end_ayah}`;
      } else if (result.surah_number) {
        karaokeSurahTitle.textContent = `${result.surah_number}. ${result.surah_name_en || ''} (${result.surah_name_ar || ''})`;
      } else {
        karaokeSurahTitle.textContent = `Quran Recitation Playback`;
      }

      const activeMedia: HTMLMediaElement = (state.isVideo && karaokeVideo && state.videoUrl) ? karaokeVideo : karaokeAudio;

      if (state.isVideo && karaokeVideo && state.videoUrl) {
        karaokeVideoContainer?.classList.remove('hidden');
        toggleVideoBtn?.classList.remove('hidden');
        karaokeVideo.src = state.videoUrl;
        karaokeVideo.controls = true;
        karaokeAudio.pause();
        karaokeAudio.src = '';
      } else {
        karaokeVideoContainer?.classList.add('hidden');
        toggleVideoBtn?.classList.add('hidden');
        karaokeAudio.src = state.audioUrl!;
        if (karaokeVideo) {
          karaokeVideo.pause();
          karaokeVideo.src = '';
        }
      }

      karaokeTotalTime.textContent = formatTime((result.total_duration_ms || 0) / 1000);

      const activeAyahs = (result.all_ayahs && result.all_ayahs.length > 0) ? result.all_ayahs : (result.ayahs || []);
      renderKaraokeAyahs(karaokeAyahsContainer, activeAyahs, result.preamble || null, result.segments);
      setupKaraokeSync(activeMedia, karaokePlayBtn, karaokeCurrentTime, karaokeSeekSlider, activeAyahs, karaokeAyahsContainer, result.preamble || null, result.segments || null);

      saveStudioSession('step4');
    } catch (err: any) {
      console.error(err);
      alert('Error loading alignment result: ' + err.message);
    }
  }

  async function restoreSavedSession(): Promise<void> {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;

    try {
      const session: SavedStudioSession = JSON.parse(raw);
      if (!session) return;

      console.log('Restoring saved studio session:', session);

      // 1. Workflow Mode
      if (session.mode) {
        setWorkflowMode(session.mode, false);
      }

      // 2. Surah & Ayah Scope
      if (session.surahNumber) {
        selectSurah(session.surahNumber, session.isPartial, session.startAyah, session.endAyah, false);
      }

      // 3. Preambles
      if (typeof session.hasIstiadha === 'boolean') {
        state.hasIstiadha = session.hasIstiadha;
        hasIstiadhaCheckbox.checked = session.hasIstiadha;
      }
      if (typeof session.hasBasmala === 'boolean') {
        state.hasBasmala = session.hasBasmala;
        hasBasmalaCheckbox.checked = session.hasBasmala;
      }

      // 4. Model Selection
      if ((VALID_MODEL_IDS as string[]).includes(session.modelChoice)) {
        updateModelSelection(session.modelChoice as ModelId, false);
      }

      // 5. CPU Threads
      if (typeof session.cpuThreads === 'number' && session.cpuThreads > 0) {
        state.cpuThreads = session.cpuThreads;
        applyCpuAllocation(session.cpuThreads, false);
      }

      // 6. Audio/Video Job Session
      if (session.jobId) {
        try {
          const jobInfo = await fetchJobInfo(session.jobId);
          if (jobInfo && jobInfo.audio_exists !== false) {
            state.jobId = session.jobId;
            state.filename = session.filename || null;
            state.isVideo = Boolean(session.isVideo);
            state.videoUrl = session.videoUrl ? apiUrl(session.videoUrl) : null;
            state.audioUrl = apiUrl(session.audioUrl || jobInfo.audio_url || null);
            state.audioDurationSec = session.audioDurationSec || jobInfo.duration_sec || 0;
            state.audioDurationFormatted = session.audioDurationFormatted || jobInfo.duration_formatted || '00:00:00';
            state.splitPoints = session.splitPoints || [];
            state.activeSplitPreset = session.activeSplitPreset ?? null;
            state.recitationStartSec = session.recitationStartSec ?? null;
            state.salatSegments = session.salatSegments || [];
            state.currentStep = session.currentStep || 'step1';

            updateStep3Summary();

            if (session.currentStep === 'step4' && session.karaokeResult) {
              // Direct restore into Step 4 Karaoke verification player!
              step1Section.classList.add('hidden');
              step3Section.classList.add('hidden');
              step4ProgressSection.classList.add('hidden');
              await loadFinalResultAndKaraoke(session.karaokeResult);
            } else if (session.currentStep === 'step3' && state.audioUrl) {
              // Direct restore into Step 3 Waveform timeline
              step1Section.classList.add('hidden');
              initWaveSurferStudio();
            } else {
              // Show Restored Session Banner on Step 1
              if (restoredSessionBanner && restoredSessionTitle && restoredSessionDesc) {
                restoredSessionBanner.classList.remove('hidden');
                const name = session.filename || `Job ${session.jobId.slice(0, 8)}`;
                const modeLabel = session.mode === 'salat_jammat' ? 'Salat Jama\'ah Mode' : 'Single Surah Mode';
                restoredSessionTitle.textContent = `Restored Session: ${name} (${modeLabel})`;
                restoredSessionDesc.textContent = `Duration: ${state.audioDurationFormatted} • ${session.mode === 'salat_jammat' ? `${state.salatSegments.length} Segments` : `${state.splitPoints.length} Splits`}`;
              }
            }
          } else {
            console.warn('Persisted job audio not found on server disk.');
          }
        } catch (jobErr) {
          console.warn('Could not verify persisted job on server:', jobErr);
        }
      }
    } catch (e) {
      console.error('Failed to parse or restore saved studio session:', e);
    }
  }

  // Toggle Video Recitation Player Visibility
  toggleVideoBtn?.addEventListener('click', () => {
    if (!karaokeVideoContainer) return;
    const isHidden = karaokeVideoContainer.classList.toggle('hidden');
    if (toggleVideoBtnText) {
      toggleVideoBtnText.textContent = isHidden ? 'Show Video' : 'Hide Video';
    }
  });

  karaokeVideo?.addEventListener('click', (e) => {
    if (!karaokeVideo) return;
    // Toggle play/pause if user taps video directly
    const rect = karaokeVideo.getBoundingClientRect();
    const clickY = (e as MouseEvent).clientY - rect.top;
    if (clickY < rect.height - 45) {
      if (karaokeVideo.paused) {
        karaokeVideo.play();
      } else {
        karaokeVideo.pause();
      }
    }
  });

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
