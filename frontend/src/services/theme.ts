/**
 * Theme Manager for Quran Audio Forced Aligner Studio
 * Supports Light, Dark, and System (default) themes.
 */

export type ThemePreference = 'system' | 'light' | 'dark';

const STORAGE_KEY = 'theme_preference';

export function getThemePreference(): ThemePreference {
  const stored = localStorage.getItem(STORAGE_KEY);
  if (stored === 'light' || stored === 'dark' || stored === 'system') {
    return stored;
  }
  return 'system';
}

export function isDarkModeActive(): boolean {
  const pref = getThemePreference();
  if (pref === 'dark') return true;
  if (pref === 'light') return false;
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}

export function applyTheme(pref: ThemePreference = getThemePreference()): void {
  const isDark = pref === 'dark' || (pref === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches);
  
  if (isDark) {
    document.documentElement.classList.add('dark');
  } else {
    document.documentElement.classList.remove('dark');
  }

  // Update meta theme-color if present
  let metaThemeColor = document.querySelector('meta[name="theme-color"]') as HTMLMetaElement | null;
  if (!metaThemeColor) {
    metaThemeColor = document.createElement('meta');
    metaThemeColor.name = 'theme-color';
    document.head.appendChild(metaThemeColor);
  }
  metaThemeColor.content = isDark ? '#020617' : '#f8fafc';
}

export function initTheme(elements?: {
  lightBtn?: HTMLElement | null;
  darkBtn?: HTMLElement | null;
  systemBtn?: HTMLElement | null;
}): void {
  // Apply initial theme
  applyTheme();

  // Watch for OS preference changes
  const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
  mediaQuery.addEventListener('change', () => {
    if (getThemePreference() === 'system') {
      applyTheme('system');
      if (elements) updateSwitcherUI(elements, 'system');
    }
  });

  if (elements) {
    const { lightBtn, darkBtn, systemBtn } = elements;

    const updateUI = () => updateSwitcherUI(elements, getThemePreference());
    updateUI();

    lightBtn?.addEventListener('click', () => {
      localStorage.setItem(STORAGE_KEY, 'light');
      applyTheme('light');
      updateUI();
    });

    darkBtn?.addEventListener('click', () => {
      localStorage.setItem(STORAGE_KEY, 'dark');
      applyTheme('dark');
      updateUI();
    });

    systemBtn?.addEventListener('click', () => {
      localStorage.setItem(STORAGE_KEY, 'system');
      applyTheme('system');
      updateUI();
    });
  }
}

function updateSwitcherUI(
  elements: {
    lightBtn?: HTMLElement | null;
    darkBtn?: HTMLElement | null;
    systemBtn?: HTMLElement | null;
  },
  currentPref: ThemePreference
): void {
  const { lightBtn, darkBtn, systemBtn } = elements;

  const activeClasses = ['bg-white', 'dark:bg-slate-700', 'text-emerald-600', 'dark:text-emerald-400', 'shadow-sm', 'font-semibold'];
  const inactiveClasses = ['text-slate-500', 'dark:text-slate-400', 'font-medium'];

  const setBtnState = (btn: HTMLElement | null | undefined, isActive: boolean) => {
    if (!btn) return;
    if (isActive) {
      btn.classList.add(...activeClasses);
      btn.classList.remove(...inactiveClasses);
      btn.setAttribute('aria-pressed', 'true');
    } else {
      btn.classList.remove(...activeClasses);
      btn.classList.add(...inactiveClasses);
      btn.setAttribute('aria-pressed', 'false');
    }
  };

  setBtnState(lightBtn, currentPref === 'light');
  setBtnState(darkBtn, currentPref === 'dark');
  setBtnState(systemBtn, currentPref === 'system');
}
