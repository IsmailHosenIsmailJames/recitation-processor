import { AyahTimestamp, PreambleMeta, RecitationSegmentData } from '../types/quran.ts';

export function toArabicNumerals(num: number): string {
  const arabicDigits = ['٠', '١', '٢', '٣', '٤', '٥', '٦', '٧', '٨', '٩'];
  return String(num).replace(/[0-9]/g, (d) => arabicDigits[Number(d)]);
}

export function formatTime(seconds: number): string {
  if (isNaN(seconds) || seconds < 0) return '00:00:00';
  const hrs = Math.floor(seconds / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  const secs = Math.floor(seconds % 60);
  const ms = Math.floor((seconds % 1) * 1000);

  if (hrs > 0) {
    return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(ms).padStart(3, '0').slice(0, 2)}`;
}

function renderPreambleHtml(preamble: PreambleMeta | null): string {
  if (!preamble || (!preamble.has_istiadha && !preamble.has_basmala)) return '';

  let html = `
    <div class="preamble-card bg-amber-50 dark:bg-amber-950/20 border border-amber-200 dark:border-amber-500/30 rounded-2xl p-5 mb-5 relative shadow-sm dark:shadow-lg">
      <div class="flex items-center justify-between border-b border-amber-200 dark:border-amber-500/20 pb-2.5 mb-3 text-xs">
        <span class="flex items-center gap-2 text-amber-700 dark:text-amber-400 font-semibold uppercase tracking-wider">
          <span>🛡️</span>
          <span>Recitation Preamble</span>
        </span>
        <span class="text-amber-600/70 dark:text-amber-400/60 font-mono text-xs">Separated from Quranic text</span>
      </div>
      <div class="space-y-3 font-quran text-xl sm:text-2xl text-right text-amber-900 dark:text-amber-200/90" dir="rtl">
  `;

  if (preamble.has_istiadha && preamble.istiadha) {
    const ist = preamble.istiadha;
    html += `
      <div class="flex items-center justify-between gap-4 py-1.5 border-b border-amber-200/60 dark:border-amber-500/10">
        <div class="font-sans text-xs text-amber-700 dark:text-amber-400/80 font-mono flex items-center gap-2" dir="ltr">
          <button class="px-2.5 py-1 rounded-lg bg-amber-500/15 dark:bg-amber-500/20 hover:bg-amber-500/25 dark:hover:bg-amber-500/30 text-amber-800 dark:text-amber-300 font-medium transition" onclick="window.seekToMs(${ist.start_ms})">▶ Play</button>
          <span>${formatTime(ist.start_ms / 1000)} – ${formatTime(ist.end_ms / 1000)}</span>
        </div>
        <span class="text-amber-950 dark:text-amber-100 font-medium">${ist.text}</span>
      </div>
    `;
  }

  if (preamble.has_basmala && preamble.basmala) {
    const bas = preamble.basmala;
    const wordsHtml = bas.words && bas.words.length > 0
      ? bas.words.map((w) => `
          <span class="inline-block px-1.5 py-0.5 rounded-lg cursor-pointer transition hover:bg-amber-500/20 text-amber-950 dark:text-amber-100 font-medium" 
                id="preamble-word-basmala-${w.word_index}" 
                data-start-ms="${w.start_ms}" 
                data-end-ms="${w.end_ms}" 
                onclick="window.seekToMs(${w.start_ms})">
            ${w.text_uthmani}
          </span>
        `).join(' ')
      : `<span class="text-amber-950 dark:text-amber-100 font-medium">${bas.text}</span>`;

    html += `
      <div class="flex items-center justify-between gap-4 py-1.5">
        <div class="font-sans text-xs text-amber-700 dark:text-amber-400/80 font-mono flex items-center gap-2" dir="ltr">
          <button class="px-2.5 py-1 rounded-lg bg-amber-500/15 dark:bg-amber-500/20 hover:bg-amber-500/25 dark:hover:bg-amber-500/30 text-amber-800 dark:text-amber-300 font-medium transition" onclick="window.seekToMs(${bas.start_ms})">▶ Play</button>
          <span>${formatTime(bas.start_ms / 1000)} – ${formatTime(bas.end_ms / 1000)}</span>
        </div>
        <div class="flex items-center gap-1.5">${wordsHtml}</div>
      </div>
    `;
  }

  html += `
      </div>
    </div>
  `;
  return html;
}

function renderAyahCardsHtml(ayahs: AyahTimestamp[], segId?: number): string {
  let html = '';
  ayahs.forEach((ayah) => {
    const cardId = segId !== undefined ? `ayah-card-${segId}-${ayah.ayah_number}` : `ayah-card-${ayah.ayah_number}`;
    html += `
      <div class="ayah-card bg-white dark:bg-slate-950/80 rounded-2xl p-6 relative group mb-4 border border-slate-200 dark:border-slate-800 shadow-sm"
           id="${cardId}" 
           data-ayah="${ayah.ayah_number}" 
           data-start-ms="${ayah.start_ms}" 
           data-end-ms="${ayah.end_ms}">
        
        <div class="flex items-center justify-between border-b border-slate-100 dark:border-slate-800/80 pb-3 mb-4 text-xs">
          <div class="flex items-center gap-2">
            <span class="w-7 h-7 rounded-lg bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/20 text-emerald-700 dark:text-emerald-400 font-bold flex items-center justify-center font-mono">
              ${ayah.ayah_number}
            </span>
            <span class="text-slate-600 dark:text-slate-400 font-medium">
              ${ayah.surah_name_en ? `${ayah.surah_name_en} • ` : ''}Ayah ${ayah.ayah_number}
            </span>
          </div>
          
          <div class="flex items-center gap-3 font-mono text-slate-500 dark:text-slate-400">
            <span>${formatTime(ayah.start_ms / 1000)} – ${formatTime(ayah.end_ms / 1000)}</span>
            <button class="play-ayah-btn text-xs text-emerald-700 dark:text-emerald-400 hover:text-emerald-800 dark:hover:text-emerald-300 bg-emerald-50 dark:bg-emerald-500/10 hover:bg-emerald-100 dark:hover:bg-emerald-500/20 px-2.5 py-1 rounded-lg transition" 
                    onclick="window.seekToMs(${ayah.start_ms})">
              ▶ Play Ayah
            </button>
          </div>
        </div>

        <!-- Uthmani Text with Clickable Words -->
        <div class="font-quran text-2xl sm:text-3xl leading-loose text-right text-slate-900 dark:text-slate-100 select-none py-2" dir="rtl">
    `;

    ayah.words.forEach((word) => {
      const wordId = segId !== undefined ? `word-${segId}-${ayah.ayah_number}-${word.word_index}` : `word-${ayah.ayah_number}-${word.word_index}`;
      const repeatCount = word.intervals && word.intervals.length > 1 ? word.intervals.length : 1;
      const repeatBadge = repeatCount > 1 ? ` (${repeatCount}x repeat)` : '';
      const titleTooltip = `${formatTime(word.start_ms / 1000)} - ${formatTime(word.end_ms / 1000)}${repeatBadge}`;
      const repeatHtml = repeatCount > 1
        ? `<span class="repeat-pill inline-flex items-center text-[10px] font-sans font-bold text-amber-600 dark:text-amber-400 bg-amber-500/15 border border-amber-500/20 px-1 py-0.2 rounded ml-1 align-middle" title="${repeatCount}x in recitation (Click to jump)">↺${repeatCount}x</span>`
        : '';
      const intervalsAttr = word.intervals ? `data-intervals='${JSON.stringify(word.intervals)}'` : '';
      html += `
        <span class="quran-word inline-block px-1.5 py-0.5 rounded cursor-pointer transition-all duration-150 hover:bg-emerald-500/20 hover:text-emerald-300" 
              id="${wordId}"
              data-ayah="${ayah.ayah_number}"
              data-word-index="${word.word_index}"
              data-start-ms="${word.start_ms}"
              data-end-ms="${word.end_ms}"
              ${intervalsAttr}
              title="${titleTooltip}"
              onclick="window.seekWord ? window.seekWord(this, ${word.start_ms}) : window.seekToMs(${word.start_ms})">
          ${word.text_uthmani}${repeatHtml}
        </span>
      `;
    });

    html += `
          <span class="ayah-end-symbol font-serif text-emerald-400/90 text-2xl mr-1 select-none">
            ۝${toArabicNumerals(ayah.ayah_number)}
          </span>
        </div>

      </div>
    `;
  });
  return html;
}

export function renderKaraokeAyahs(
  container: HTMLElement,
  ayahs: AyahTimestamp[],
  preamble: PreambleMeta | null,
  segments?: RecitationSegmentData[]
): void {
  let html = '';

  if (segments && segments.length > 0) {
    // Multi-segment Salat Jama'ah rendering
    segments.forEach((seg, sIdx) => {
      html += `
        <div class="salat-segment-group mb-8">
          <div class="salat-segment-header sticky top-[138px] z-20 bg-slate-100/95 dark:bg-slate-900/95 backdrop-blur border border-slate-200 dark:border-slate-800 rounded-2xl p-4 mb-4 flex items-center justify-between shadow-sm">
            <div class="flex items-center gap-3">
              <div class="w-9 h-9 rounded-xl bg-emerald-500/15 dark:bg-emerald-500/20 text-emerald-600 dark:text-emerald-400 font-bold flex items-center justify-center text-base border border-emerald-500/20">
                🕌
              </div>
              <div>
                <div class="font-bold text-slate-900 dark:text-white text-sm flex items-center gap-2">
                  <span>${seg.label || `Segment ${sIdx + 1}`}</span>
                  <span class="text-[11px] font-mono font-normal text-emerald-700 dark:text-emerald-400 px-2 py-0.5 rounded bg-emerald-500/10">Surah ${seg.surah_number}</span>
                </div>
                <div class="text-xs text-slate-500 dark:text-slate-400 font-sans mt-0.5">
                  ${seg.surah_name_en} (${seg.surah_name_ar}) • Ayahs ${seg.start_ayah} to ${seg.end_ayah}
                </div>
              </div>
            </div>
            <div class="flex items-center gap-2">
              <button class="px-3 py-1.5 rounded-xl text-xs font-mono font-medium bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 transition flex items-center gap-1.5 cursor-pointer" 
                      onclick="window.seekToMs(${seg.start_ms})">
                <span>▶ Play Segment</span>
                <span class="text-[10px] text-slate-400">(${formatTime(seg.start_sec)} – ${formatTime(seg.end_sec)})</span>
              </button>
            </div>
          </div>

          ${renderPreambleHtml(seg.preamble)}
          ${renderAyahCardsHtml(seg.ayahs, seg.segment_id)}
        </div>
      `;
    });
  } else {
    // Single Surah rendering
    html += renderPreambleHtml(preamble);
    html += renderAyahCardsHtml(ayahs);
  }

  container.innerHTML = html;
}

let cleanupPreviousSync: (() => void) | null = null;

export function setupKaraokeSync(
  mediaEl: HTMLMediaElement,
  playBtn: HTMLButtonElement,
  currentTimeEl: HTMLElement,
  seekSlider: HTMLInputElement,
  ayahs: AyahTimestamp[],
  containerEl?: HTMLElement | null,
  preamble?: PreambleMeta | null
): void {
  // If an active cleanup function exists from a previous alignment result, unbind everything cleanly
  if (cleanupPreviousSync) {
    cleanupPreviousSync();
    cleanupPreviousSync = null;
  }

  let currentActiveWordEl: HTMLElement | null = null;
  let currentActiveAyahEl: HTMLElement | null = null;
  const root = containerEl || document;

  let animFrameId: number | null = null;

  const onPlayBtnClick = () => {
    if (mediaEl.paused) {
      mediaEl.play();
    } else {
      mediaEl.pause();
    }
  };

  const startAnimLoop = () => {
    if (animFrameId === null) {
      animFrameId = requestAnimationFrame(tick);
    }
  };

  const stopAnimLoop = () => {
    if (animFrameId !== null) {
      cancelAnimationFrame(animFrameId);
      animFrameId = null;
    }
  };

  const onAudioPlay = () => {
    playBtn.textContent = '❚❚';
    startAnimLoop();
  };

  const onAudioPause = () => {
    playBtn.textContent = '▶';
    stopAnimLoop();
  };

  const onAudioEnded = () => {
    playBtn.textContent = '▶';
    stopAnimLoop();
    root.querySelectorAll('.word-active').forEach((el) => el.classList.remove('word-active'));
    root.querySelectorAll('.ayah-active').forEach((el) => el.classList.remove('ayah-active'));
    currentActiveWordEl = null;
    currentActiveAyahEl = null;
  };

  const onSeekInput = (e: Event) => {
    const target = e.target as HTMLInputElement;
    if (mediaEl.duration) {
      mediaEl.currentTime = (parseFloat(target.value) / 100) * mediaEl.duration;
      onTimeUpdate();
    }
  };

  const onTimeUpdate = () => {
    const curSec = mediaEl.currentTime;
    const curMs = curSec * 1000;
    currentTimeEl.textContent = formatTime(curSec);

    if (mediaEl.duration) {
      seekSlider.value = String((curSec / mediaEl.duration) * 100);
    }

    // 1. Locate active Ayah
    let activeAyah: AyahTimestamp | null = null;
    for (const a of ayahs) {
      if (curMs >= a.start_ms && curMs <= a.end_ms) {
        activeAyah = a;
        break;
      }
    }

    // 2. Synchronize active Ayah card (guaranteeing strictly ONE active card)
    let activeAyahCard: HTMLElement | null = null;
    if (activeAyah) {
      const cardId = activeAyah.segment_id !== undefined
        ? `ayah-card-${activeAyah.segment_id}-${activeAyah.ayah_number}`
        : `ayah-card-${activeAyah.ayah_number}`;
      activeAyahCard = document.getElementById(cardId);
      if (activeAyahCard && activeAyahCard !== currentActiveAyahEl) {
        activeAyahCard.classList.add('ayah-active');
        activeAyahCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }

    root.querySelectorAll('.ayah-active').forEach((el) => {
      if (el !== activeAyahCard) {
        el.classList.remove('ayah-active');
      }
    });
    currentActiveAyahEl = activeAyahCard;

    // 3. Locate active Word (supports repeated words / ibtida' via timeline_segments & intervals)
    let activeWordEl: HTMLElement | null = null;
    if (activeAyah) {
      let activeWordIndex = -1;

      // Method A: Check timeline_segments (exact chronological stream)
      if (activeAyah.timeline_segments && activeAyah.timeline_segments.length > 0) {
        let seg = activeAyah.timeline_segments.find(
          (s) => curMs >= s.start_ms && curMs <= s.end_ms
        );
        // Micro-gap bridging (up to 650ms)
        if (!seg) {
          const prevSeg = activeAyah.timeline_segments
            .filter((s) => s.end_ms <= curMs && curMs - s.end_ms <= 650)
            .pop();
          if (prevSeg) seg = prevSeg;
        }
        if (seg) {
          activeWordIndex = seg.word_index;
        }
      }

      // Method B: Check word intervals if timeline_segments did not match
      if (activeWordIndex === -1 && activeAyah.words && activeAyah.words.length > 0) {
        for (const w of activeAyah.words) {
          if (w.intervals && w.intervals.length > 0) {
            const matchInv = w.intervals.find(
              (inv) => curMs >= inv.start_ms && curMs <= inv.end_ms
            );
            if (matchInv) {
              activeWordIndex = w.word_index;
              break;
            }
          }
          if (curMs >= w.start_ms && curMs <= w.end_ms) {
            activeWordIndex = w.word_index;
            break;
          }
        }
      }

      if (activeWordIndex !== -1) {
        const wordId = activeAyah.segment_id !== undefined
          ? `word-${activeAyah.segment_id}-${activeAyah.ayah_number}-${activeWordIndex}`
          : `word-${activeAyah.ayah_number}-${activeWordIndex}`;
        activeWordEl = document.getElementById(wordId);
      }
    } else if (preamble?.has_basmala && preamble?.basmala?.words) {
      for (const w of preamble.basmala.words) {
        if (curMs >= w.start_ms && curMs <= w.end_ms) {
          activeWordEl = document.getElementById(`preamble-word-basmala-${w.word_index}`);
          break;
        }
      }
    }

    // 4. Synchronize active Word highlight (guaranteeing strictly ONE active word across container)
    if (activeWordEl && activeWordEl !== currentActiveWordEl) {
      activeWordEl.classList.add('word-active');
    }

    root.querySelectorAll('.word-active').forEach((el) => {
      if (el !== activeWordEl) {
        el.classList.remove('word-active');
      }
    });
    currentActiveWordEl = activeWordEl;
  };

  const tick = () => {
    onTimeUpdate();
    if (!mediaEl.paused && !mediaEl.ended) {
      animFrameId = requestAnimationFrame(tick);
    } else {
      animFrameId = null;
    }
  };

  playBtn.addEventListener('click', onPlayBtnClick);
  mediaEl.addEventListener('play', onAudioPlay);
  mediaEl.addEventListener('pause', onAudioPause);
  mediaEl.addEventListener('ended', onAudioEnded);
  mediaEl.addEventListener('timeupdate', onTimeUpdate);
  seekSlider.addEventListener('input', onSeekInput);

  cleanupPreviousSync = () => {
    stopAnimLoop();
    playBtn.removeEventListener('click', onPlayBtnClick);
    mediaEl.removeEventListener('play', onAudioPlay);
    mediaEl.removeEventListener('pause', onAudioPause);
    mediaEl.removeEventListener('ended', onAudioEnded);
    mediaEl.removeEventListener('timeupdate', onTimeUpdate);
    seekSlider.removeEventListener('input', onSeekInput);
    root.querySelectorAll('.word-active').forEach((el) => el.classList.remove('word-active'));
    root.querySelectorAll('.ayah-active').forEach((el) => el.classList.remove('ayah-active'));
    currentActiveWordEl = null;
    currentActiveAyahEl = null;
  };
}
