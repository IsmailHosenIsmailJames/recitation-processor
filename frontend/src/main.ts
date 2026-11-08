/**
 * Quran Audio Forced Aligner & Interactive Timestamp Studio
 * TypeScript Modern Modular Architecture
 */

import { SurahMeta, AlignmentResult } from './types/quran.ts';
import { StudioState, HardwareInfo, ModelsResponse } from './types/api.ts';
import {
  fetchHardware,
  updateHardwareConfig,
  fetchModels,
  fetchSurahs,
  uploadAudioFile,
  fetchSuggestedSplits,
  startAlignment,
  fetchAlignmentResult,
  subscribeToProgress
} from './services/api.ts';
import { WaveSurferStudioController } from './services/player.ts';
import { formatTime, renderKaraokeAyahs, setupKaraokeSync } from './components/karaoke.ts';
import { initTheme } from './services/theme.ts';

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
    startAyah: 1,
    endAyah: 7,
    isPartial: false,
    hasIstiadha: true,
    hasBasmala: true,
    modelChoice: 'tarteel-large-v3',
    modelsCatalog: [],
    audioDurationSec: 0,
    audioDurationFormatted: '00:00:00',
    audioUrl: null,
    isVideo: false,
    videoUrl: null,
    splitPoints: [],
    surahList: [],
    karaokeResult: null,
    recitationStartSec: null
  };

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
  const modelRadioLarge = document.getElementById('modelRadioLarge') as HTMLInputElement | null;
  const modelRadioBase = document.getElementById('modelRadioBase') as HTMLInputElement | null;
  const modelCardLarge = document.getElementById('modelCardLarge') as HTMLElement | null;
  const modelCardBase = document.getElementById('modelCardBase') as HTMLElement | null;
  const activeModelSummaryText = document.getElementById('activeModelSummaryText') as HTMLElement | null;
  const modelMemoryEstimate = document.getElementById('modelMemoryEstimate') as HTMLElement | null;
  const modelTimeEstimate = document.getElementById('modelTimeEstimate') as HTMLElement | null;
  const hardwareAccText = document.getElementById('hardwareAccText') as HTMLElement | null;
  const step3ModelBadge = document.getElementById('step3ModelBadge') as HTMLElement | null;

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
  const step3ScopeSummaryBadge = document.getElementById('step3ScopeSummaryBadge') as HTMLElement;
  const step3SurahText = document.getElementById('step3SurahText') as HTMLElement;
  const step3AyahRangeText = document.getElementById('step3AyahRangeText') as HTMLElement;
  const step3PreamblesText = document.getElementById('step3PreamblesText') as HTMLElement;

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

  // Window global handlers for inline onclicks
  window.seekToMs = (ms: number) => {
    const activeMedia: HTMLMediaElement = (state.isVideo && karaokeVideo && state.videoUrl) ? karaokeVideo : karaokeAudio;
    if (activeMedia) {
      activeMedia.currentTime = ms / 1000.0;
      karaokeAyahsContainer.querySelectorAll('.word-active').forEach(el => el.classList.remove('word-active'));
      karaokeAyahsContainer.querySelectorAll('.ayah-active').forEach(el => el.classList.remove('ayah-active'));
      activeMedia.play();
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

  async function applyCpuAllocation(threads: number): Promise<void> {
    try {
      const updated = await updateHardwareConfig(threads);
      currentHardware = updated;
      renderHardwareUI(updated);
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

  // Load Surahs & Initialize Combobox & Controls
  try {
    state.surahList = await fetchSurahs();
    let optionsHtml = '';
    state.surahList.forEach((s: SurahMeta) => {
      optionsHtml += `<option value="${s.number}">${s.number}. ${s.name_en} — ${s.name_ar} (${s.ayah_count} Ayahs)</option>`;
    });
    surahSelect.innerHTML = optionsHtml;
    selectSurah(1);
  } catch (err) {
    console.error('Failed to fetch surahs:', err);
    surahSelect.innerHTML = `<option value="1">1. Al-Faatiha — الفاتحة (7 Ayahs)</option>`;
    selectSurah(1);
  }

  function selectSurah(surahNum: number): void {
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
    }

    updateAyahRangeBadge();
    updateStep3Summary();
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

    updateAyahRangeBadge();
    updateStep3Summary();
  });

  scopePartialBtn.addEventListener('click', () => {
    state.isPartial = true;
    scopePartialBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-950 bg-emerald-400 transition';
    scopeFullBtn.className = 'px-2.5 py-1 rounded-md font-medium text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white transition';
    ayahRangeInputsContainer.classList.remove('hidden');

    updateAyahRangeBadge();
    updateStep3Summary();
  });

  function updateAyahRangeBadge(): void {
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
  }

  startAyahInput.addEventListener('input', updateAyahRangeBadge);
  startAyahInput.addEventListener('change', () => {
    updateAyahRangeBadge();
    startAyahInput.value = String(state.startAyah);
  });

  endAyahInput.addEventListener('input', updateAyahRangeBadge);
  endAyahInput.addEventListener('change', () => {
    updateAyahRangeBadge();
    endAyahInput.value = String(state.endAyah);
  });

  // Preambles Checkboxes
  hasIstiadhaCheckbox.addEventListener('change', () => {
    state.hasIstiadha = hasIstiadhaCheckbox.checked;
    updateStep3Summary();
  });

  hasBasmalaCheckbox.addEventListener('change', () => {
    state.hasBasmala = hasBasmalaCheckbox.checked;
    updateStep3Summary();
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
      if (state.modelChoice === 'tarteel-large-v3') {
        step3ModelBadge.textContent = '🎯 Large-v3';
        step3ModelBadge.className = 'text-emerald-700 dark:text-emerald-400 font-semibold font-mono';
      } else {
        step3ModelBadge.textContent = '⚡ Base';
        step3ModelBadge.className = 'text-amber-700 dark:text-amber-400 font-semibold font-mono';
      }
    }
  }

  // Model Selection Controller
  function updateModelSelection(modelId: 'tarteel-large-v3' | 'tarteel-base'): void {
    state.modelChoice = modelId;

    if (modelRadioLarge) modelRadioLarge.checked = modelId === 'tarteel-large-v3';
    if (modelRadioBase) modelRadioBase.checked = modelId === 'tarteel-base';

    if (modelCardLarge && modelCardBase) {
      if (modelId === 'tarteel-base') {
        modelCardBase.className = 'model-select-card relative p-4 rounded-xl border-2 border-emerald-500 bg-emerald-50/40 dark:bg-emerald-950/20 cursor-pointer transition-all shadow-sm flex flex-col justify-between';
        modelCardLarge.className = 'model-select-card relative p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 cursor-pointer transition-all hover:border-slate-300 dark:hover:border-slate-700 opacity-80 hover:opacity-100 flex flex-col justify-between';
      } else {
        modelCardBase.className = 'model-select-card relative p-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 cursor-pointer transition-all hover:border-slate-300 dark:hover:border-slate-700 opacity-80 hover:opacity-100 flex flex-col justify-between';
        modelCardLarge.className = 'model-select-card relative p-4 rounded-xl border-2 border-amber-500 bg-amber-50/40 dark:bg-amber-950/20 cursor-pointer transition-all shadow-sm flex flex-col justify-between';
      }
    }

    if (activeModelSummaryText) {
      activeModelSummaryText.textContent =
        modelId === 'tarteel-base'
          ? '⚡ Tarteel Base (Official SOTA • 100% Stable)'
          : '🎯 Tarteel Large-v3 (Community Experimental)';
    }

    if (modelMemoryEstimate) {
      modelMemoryEstimate.textContent =
        modelId === 'tarteel-base' ? 'RAM: ~150 MB' : 'RAM: ~3.1 GB';
    }

    if (modelTimeEstimate) {
      modelTimeEstimate.textContent =
        modelId === 'tarteel-base'
          ? 'Est: ~45s for 6-min audio'
          : 'Est: ~7m for 6-min audio';
    }

    if (step3ModelBadge) {
      if (modelId === 'tarteel-base') {
        step3ModelBadge.textContent = '⚡ Base (Stable)';
        step3ModelBadge.className = 'text-emerald-700 dark:text-emerald-400 font-semibold font-mono';
      } else {
        step3ModelBadge.textContent = '🎯 Large-v3 (Exp)';
        step3ModelBadge.className = 'text-amber-700 dark:text-amber-400 font-semibold font-mono';
      }
    }
  }

  modelCardLarge?.addEventListener('click', () => updateModelSelection('tarteel-large-v3'));
  modelCardBase?.addEventListener('click', () => updateModelSelection('tarteel-base'));
  modelRadioLarge?.addEventListener('change', () => updateModelSelection('tarteel-large-v3'));
  modelRadioBase?.addEventListener('change', () => updateModelSelection('tarteel-base'));

  async function loadModelsCatalog(): Promise<void> {
    try {
      const modelsData: ModelsResponse = await fetchModels();
      state.modelsCatalog = modelsData.models;
      const rec = (modelsData.recommended_model as 'tarteel-large-v3' | 'tarteel-base') || 'tarteel-base';
      updateModelSelection(rec);

      if (hardwareAccText) {
        if (modelsData.device === 'mps') {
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

  loadModelsCatalog();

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
      state.audioDurationSec = data.duration_sec;
      state.audioDurationFormatted = data.duration_formatted;
      state.audioUrl = data.audio_url;
      state.isVideo = Boolean(data.is_video);
      state.videoUrl = data.video_url || null;

      // Update Step 3 Summary badge
      updateStep3Summary();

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
        start_ayah: state.startAyah,
        end_ayah: state.isPartial ? state.endAyah : null,
        has_istiadha: state.hasIstiadha,
        has_basmala: state.hasBasmala,
        split_points: state.splitPoints,
        recitation_start_sec: state.recitationStartSec,
        model_choice: state.modelChoice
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

      if (result.is_video !== undefined) {
        state.isVideo = Boolean(result.is_video);
        state.videoUrl = result.video_url || state.videoUrl;
      }

      step4ProgressSection.classList.add('hidden');
      step4VerifySection.classList.remove('hidden');
      step4VerifySection.scrollIntoView({ behavior: 'smooth' });

      downloadJsonBtn.href = `/api/export/${state.jobId}`;
      downloadJsonBtn.download = `surah_${result.surah_number}_timestamps.json`;
      jsonPreviewText.textContent = JSON.stringify(result, null, 2);

      if (result.is_partial && result.start_ayah && result.end_ayah) {
        karaokeSurahTitle.textContent = `${result.surah_number}. ${result.surah_name_en} (${result.surah_name_ar}) — Ayahs ${result.start_ayah} to ${result.end_ayah}`;
      } else {
        karaokeSurahTitle.textContent = `${result.surah_number}. ${result.surah_name_en} (${result.surah_name_ar})`;
      }

      const activeMedia: HTMLMediaElement = (state.isVideo && karaokeVideo && state.videoUrl) ? karaokeVideo : karaokeAudio;

      if (state.isVideo && karaokeVideo && state.videoUrl) {
        karaokeVideoContainer?.classList.remove('hidden');
        toggleVideoBtn?.classList.remove('hidden');
        karaokeVideo.src = state.videoUrl;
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

      karaokeTotalTime.textContent = formatTime(result.total_duration_ms / 1000);

      renderKaraokeAyahs(karaokeAyahsContainer, result.ayahs, result.preamble);
      setupKaraokeSync(activeMedia, karaokePlayBtn, karaokeCurrentTime, karaokeSeekSlider, result.ayahs, karaokeAyahsContainer);
    } catch (err: any) {
      console.error(err);
      alert('Error loading alignment result: ' + err.message);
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
