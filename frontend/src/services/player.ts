import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin, { type Region } from 'wavesurfer.js/dist/plugins/regions.js';
import TimelinePlugin from 'wavesurfer.js/dist/plugins/timeline.js';
import HoverPlugin from 'wavesurfer.js/dist/plugins/hover.js';
import { RecitationSegmentConfig } from '../types/api.ts';

export interface WaveSurferControllerOptions {
  container: HTMLElement;
  timelineContainer: HTMLElement;
  audioUrl: string;
  onTimeUpdate: (currentTimeSec: number, totalDurationSec: number) => void;
  onReady: (durationSec: number) => void;
  onSplitPointsChange: (splits: number[], userInitiated?: boolean) => void;
  onSalatSegmentsChange?: (segments: RecitationSegmentConfig[]) => void;
  onPlayStateChange?: (isPlaying: boolean) => void;
}

export type RegionsPluginInstance = ReturnType<typeof RegionsPlugin.create>;

const SEGMENT_COLORS = [
  'rgba(16, 185, 129, 0.28)', // Emerald
  'rgba(6, 182, 212, 0.28)',  // Cyan
  'rgba(168, 85, 247, 0.28)', // Purple
  'rgba(245, 158, 11, 0.28)', // Amber
  'rgba(236, 72, 153, 0.28)', // Pink
  'rgba(59, 130, 246, 0.28)', // Blue
];

export class WaveSurferStudioController {
  private ws: WaveSurfer;
  private wsRegions: RegionsPluginInstance;
  private isReady: boolean = false;
  private previewTimer: ReturnType<typeof setTimeout> | null = null;
  private activeRegionIds: string[] = [];
  private splitPoints: number[] = [];
  private recitationStartSec: number | null = null;
  private salatSegments: RecitationSegmentConfig[] = [];
  private isSalatMode: boolean = false;
  private onSplitPointsChange: (splits: number[], userInitiated?: boolean) => void;
  private onSalatSegmentsChange?: (segments: RecitationSegmentConfig[]) => void;
  private onPlayStateChange?: (isPlaying: boolean) => void;

  constructor(options: WaveSurferControllerOptions) {
    this.onSplitPointsChange = options.onSplitPointsChange;
    this.onSalatSegmentsChange = options.onSalatSegmentsChange;
    this.onPlayStateChange = options.onPlayStateChange;

    this.wsRegions = RegionsPlugin.create();

    this.ws = WaveSurfer.create({
      container: options.container,
      waveColor: '#059669',
      progressColor: '#34d399',
      cursorColor: '#f59e0b',
      cursorWidth: 2,
      height: 128,
      normalize: true,
      plugins: [
        this.wsRegions,
        TimelinePlugin.create({
          container: options.timelineContainer,
          height: 20
        }),
        HoverPlugin.create({
          lineColor: '#f59e0b',
          lineWidth: 2,
          labelBackground: '#0f172a',
          labelColor: '#f8fafc'
        })
      ]
    });

    this.ws.load(options.audioUrl);

    this.ws.on('ready', () => {
      this.isReady = true;
      const dur = this.ws.getDuration();
      if (this.isSalatMode) {
        this.renderSalatRegions();
      } else {
        this.renderRegions();
      }
      options.onReady(dur);
    });

    this.ws.on('play', () => this.onPlayStateChange?.(true));
    this.ws.on('pause', () => {
      this.clearPreviewTimer();
      this.onPlayStateChange?.(false);
    });
    this.ws.on('finish', () => {
      this.clearPreviewTimer();
      this.onPlayStateChange?.(false);
    });

    this.ws.on('timeupdate', (cur: number) => {
      options.onTimeUpdate(cur, this.ws.getDuration());
    });

    // Handle dragged split markers or resized Salat regions
    this.wsRegions.on('region-updated', (region: Region) => {
      if (this.isSalatMode) {
        // Handle Salat segment region update
        const segId = parseInt(region.id.replace('salat-seg-', ''), 10);
        const seg = this.salatSegments.find((s) => s.segment_id === segId);
        if (seg) {
          seg.start_sec = Math.round(region.start * 100) / 100;
          seg.end_sec = Math.round(region.end * 100) / 100;
          if (this.onSalatSegmentsChange) {
            this.onSalatSegmentsChange([...this.salatSegments]);
          }
        }
      } else {
        // Handle split points
        const idx = this.activeRegionIds.indexOf(region.id);
        if (idx !== -1) {
          const dur = this.ws.getDuration() || 0;
          const clamped = Math.max(0.5, Math.min(Math.max(0.5, dur - 0.5), region.start));
          this.splitPoints[idx] = Math.round(clamped * 100) / 100;
          this.splitPoints = Array.from(new Set(this.splitPoints)).sort((a, b) => a - b);
          this.renderRegions();
          this.onSplitPointsChange([...this.splitPoints], true);
        }
      }
    });
  }

  private clearPreviewTimer(): void {
    if (this.previewTimer !== null) {
      clearTimeout(this.previewTimer);
      this.previewTimer = null;
    }
  }

  public playPause(): void {
    this.ws.playPause();
  }

  public isPlaying(): boolean {
    return this.ws.isPlaying();
  }

  public getCurrentTime(): number {
    return this.ws.getCurrentTime();
  }

  public getDuration(): number {
    return this.ws.getDuration();
  }

  public skip(seconds: number): void {
    const cur = this.ws.getCurrentTime();
    const dur = this.ws.getDuration();
    const next = Math.max(0, Math.min(dur, cur + seconds));
    this.ws.setTime(next);
  }

  public setPlaybackRate(rate: number): void {
    this.ws.setPlaybackRate(rate);
  }

  public zoom(pxPerSec: number): void {
    this.ws.zoom(pxPerSec);
  }

  public previewSlice(startSec: number, endSec: number): void {
    this.clearPreviewTimer();
    this.ws.setTime(startSec);
    this.ws.play();
    const dur = Math.max(100, (endSec - startSec) * 1000);
    this.previewTimer = setTimeout(() => {
      this.previewTimer = null;
      if (this.ws.isPlaying()) {
        this.ws.pause();
      }
    }, dur);
  }

  public setSplitPoints(splits: number[], userInitiated = false): void {
    this.splitPoints = Array.from(new Set(splits.map((s) => Math.round(s * 100) / 100))).sort((a, b) => a - b);
    this.renderRegions();
    this.onSplitPointsChange([...this.splitPoints], userInitiated);
  }

  public addSplitPoint(timeSec: number): boolean {
    const t = Math.round(timeSec * 100) / 100;
    const dur = this.ws.getDuration();
    if (dur <= 0 || t <= 0.5 || t >= dur - 0.5) return false;

    if (!this.splitPoints.includes(t)) {
      this.splitPoints.push(t);
      this.splitPoints.sort((a, b) => a - b);
      this.renderRegions();
      this.onSplitPointsChange([...this.splitPoints], true);
      return true;
    }
    return false;
  }

  public removeSplitPoint(index: number): void {
    if (index >= 0 && index < this.splitPoints.length) {
      this.splitPoints.splice(index, 1);
      this.renderRegions();
      this.onSplitPointsChange([...this.splitPoints], true);
    }
  }

  public resetSplits(): void {
    this.splitPoints = [];
    this.renderRegions();
    this.onSplitPointsChange([], true);
  }

  public setRecitationStart(timeSec: number | null): void {
    this.recitationStartSec = timeSec !== null ? Math.round(timeSec * 100) / 100 : null;
    this.renderRegions();
  }

  public getRecitationStart(): number | null {
    return this.recitationStartSec;
  }

  public getSplitPoints(): number[] {
    return [...this.splitPoints];
  }

  private renderRegions(): void {
    if (!this.isReady) return;
    const dur = this.ws.getDuration();
    if (!dur || dur <= 0) return;

    this.wsRegions.clearRegions();
    this.activeRegionIds = [];

    // Recitation Start / Preamble Zone
    if (this.recitationStartSec !== null && this.recitationStartSec > 0) {
      this.wsRegions.addRegion({
        start: 0,
        end: Math.min(dur, this.recitationStartSec),
        drag: false,
        resize: false,
        color: 'rgba(245, 158, 11, 0.25)',
        content: `📍 Preamble (${this.recitationStartSec.toFixed(1)}s)`
      });
    }

    const validSplits = this.splitPoints.filter((s) => s > 0.5 && s < dur - 0.5).sort((a, b) => a - b);
    const bounds = [0, ...validSplits, dur];
    const PART_COLORS = [
      'rgba(16, 185, 129, 0.15)', // emerald
      'rgba(59, 130, 246, 0.15)', // blue
      'rgba(168, 85, 247, 0.15)', // purple
      'rgba(245, 158, 11, 0.15)', // amber
      'rgba(236, 72, 153, 0.15)', // pink
      'rgba(20, 184, 166, 0.15)', // teal
      'rgba(99, 102, 241, 0.15)'  // indigo
    ];

    // 1. Add colored background block for each part so the timeline is instantly readable
    for (let i = 0; i < bounds.length - 1; i++) {
      const pStart = bounds[i];
      const pEnd = bounds[i + 1];
      if (pEnd > pStart) {
        this.wsRegions.addRegion({
          id: `part-bg-${i}`,
          start: pStart,
          end: pEnd,
          drag: false,
          resize: false,
          color: PART_COLORS[i % PART_COLORS.length],
          content: `Part ${i + 1}`
        });
      }
    }

    // 2. Add draggable vertical split handles at each split point
    validSplits.forEach((sp, idx) => {
      const markerWidth = Math.max(0.2, Math.min(4.0, dur * 0.002));
      const region = this.wsRegions.addRegion({
        id: `split-marker-${idx}`,
        start: sp,
        end: Math.min(dur, sp + markerWidth),
        drag: true,
        resize: false,
        color: 'rgba(16, 185, 129, 0.85)',
        content: `✂️ #${idx + 1}`
      });
      this.activeRegionIds.push(region.id);
    });
  }

  public setSalatMode(enabled: boolean): void {
    this.isSalatMode = enabled;
    if (enabled) {
      this.renderSalatRegions();
    } else {
      this.renderRegions();
    }
  }

  public setSalatSegments(segments: RecitationSegmentConfig[]): void {
    this.salatSegments = [...segments];
    this.isSalatMode = true;
    this.renderSalatRegions();
  }

  public playSegment(startSec: number, endSec: number): void {
    this.clearPreviewTimer();
    this.ws.setTime(startSec);
    this.ws.play();
    const durMs = Math.max(100, (endSec - startSec) * 1000);
    this.previewTimer = setTimeout(() => {
      this.previewTimer = null;
      if (this.ws.isPlaying()) {
        this.ws.pause();
      }
    }, durMs);
  }

  public renderSalatRegions(): void {
    if (!this.isReady) return;
    const dur = this.ws.getDuration();
    if (!dur || dur <= 0) return;

    this.wsRegions.clearRegions();
    this.activeRegionIds = [];

    this.salatSegments.forEach((seg, idx) => {
      const color = SEGMENT_COLORS[idx % SEGMENT_COLORS.length];
      const durSec = Math.max(0, seg.end_sec - seg.start_sec).toFixed(1);
      const region = this.wsRegions.addRegion({
        id: `salat-seg-${seg.segment_id}`,
        start: Math.max(0, Math.min(dur, seg.start_sec)),
        end: Math.max(0, Math.min(dur, seg.end_sec)),
        drag: true,
        resize: true,
        color: color,
        content: `🕌 ${seg.label} (${durSec}s)`
      });
      this.activeRegionIds.push(region.id);
    });
  }

  public destroy(): void {
    this.clearPreviewTimer();
    this.isReady = false;
    this.ws.destroy();
  }
}
