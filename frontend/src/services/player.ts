import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin, { type Region } from 'wavesurfer.js/dist/plugins/regions.js';
import TimelinePlugin from 'wavesurfer.js/dist/plugins/timeline.js';
import HoverPlugin from 'wavesurfer.js/dist/plugins/hover.js';

export interface WaveSurferControllerOptions {
  container: HTMLElement;
  timelineContainer: HTMLElement;
  audioUrl: string;
  onTimeUpdate: (currentTimeSec: number, totalDurationSec: number) => void;
  onReady: (durationSec: number) => void;
  onSplitPointsChange: (splits: number[]) => void;
}

export type RegionsPluginInstance = ReturnType<typeof RegionsPlugin.create>;

export class WaveSurferStudioController {
  private ws: WaveSurfer;
  private wsRegions: RegionsPluginInstance;
  private activeRegionIds: string[] = [];
  private splitPoints: number[] = [];
  private recitationStartSec: number | null = null;
  private onSplitPointsChange: (splits: number[]) => void;

  constructor(options: WaveSurferControllerOptions) {
    this.onSplitPointsChange = options.onSplitPointsChange;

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
      const dur = this.ws.getDuration();
      options.onReady(dur);
    });

    this.ws.on('timeupdate', (cur: number) => {
      options.onTimeUpdate(cur, this.ws.getDuration());
    });

    // Handle dragged split markers
    this.wsRegions.on('region-updated', (region: Region) => {
      const idx = this.activeRegionIds.indexOf(region.id);
      if (idx !== -1) {
        this.splitPoints[idx] = Math.round(region.start * 100) / 100;
        this.splitPoints.sort((a, b) => a - b);
        this.onSplitPointsChange([...this.splitPoints]);
      }
    });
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
    this.ws.setTime(startSec);
    this.ws.play();
    const dur = (endSec - startSec) * 1000;
    setTimeout(() => {
      if (this.ws.isPlaying()) {
        this.ws.pause();
      }
    }, dur);
  }

  public setSplitPoints(splits: number[]): void {
    this.splitPoints = [...splits].sort((a, b) => a - b);
    this.renderRegions();
    this.onSplitPointsChange([...this.splitPoints]);
  }

  public addSplitPoint(timeSec: number): boolean {
    const t = Math.round(timeSec * 100) / 100;
    const dur = this.ws.getDuration();
    if (t <= 0.5 || t >= dur - 0.5) return false;

    if (!this.splitPoints.includes(t)) {
      this.splitPoints.push(t);
      this.splitPoints.sort((a, b) => a - b);
      this.renderRegions();
      this.onSplitPointsChange([...this.splitPoints]);
      return true;
    }
    return false;
  }

  public removeSplitPoint(index: number): void {
    if (index >= 0 && index < this.splitPoints.length) {
      this.splitPoints.splice(index, 1);
      this.renderRegions();
      this.onSplitPointsChange([...this.splitPoints]);
    }
  }

  public resetSplits(): void {
    this.splitPoints = [];
    this.renderRegions();
    this.onSplitPointsChange([]);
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
    this.wsRegions.clearRegions();
    this.activeRegionIds = [];

    // Recitation Start / Preamble Zone
    if (this.recitationStartSec !== null && this.recitationStartSec > 0) {
      this.wsRegions.addRegion({
        start: 0,
        end: this.recitationStartSec,
        drag: false,
        resize: false,
        color: 'rgba(245, 158, 11, 0.25)',
        content: `📍 Preamble / Start (${this.recitationStartSec.toFixed(1)}s)`
      });
    }

    // Split markers
    this.splitPoints.forEach((sp, idx) => {
      const region = this.wsRegions.addRegion({
        start: sp,
        end: sp + 0.05,
        drag: true,
        resize: false,
        color: 'rgba(16, 185, 129, 0.4)',
        content: `✂️ Split ${idx + 1}`
      });
      this.activeRegionIds.push(region.id);
    });
  }

  public destroy(): void {
    this.ws.destroy();
  }
}
