// Audio in the browser: measuring and converting clips, recording the microphone, and playing
// streamed speech without gaps.

import { concat, encodeWav, INPUT_SAMPLE_RATE } from "./audio";

let shared: AudioContext | null = null;

/** One AudioContext for the page; browsers limit how many may exist. */
export function audioContext(): AudioContext {
  shared ??= new AudioContext();
  return shared;
}

export interface DecodedClip {
  /** Mono samples at 16 kHz, what the models take. */
  samples: Float32Array;
  durationS: number;
  /** The file's own sample rate and channel count. */
  sourceRate: number;
  sourceChannels: number;
}

/** Mono 16 kHz samples of `samples` at `rate`, through the browser's own resampler. */
export async function toInputRate(channels: Float32Array[], rate: number): Promise<Float32Array> {
  const length = channels[0]?.length ?? 0;
  if (length === 0) return new Float32Array(0);
  const source = new AudioBuffer({ length, numberOfChannels: channels.length, sampleRate: rate });
  channels.forEach((c, i) => source.copyToChannel(c as Float32Array<ArrayBuffer>, i));
  const frames = Math.max(1, Math.ceil((length / rate) * INPUT_SAMPLE_RATE));
  // A one-channel destination mixes the source's channels down.
  const offline = new OfflineAudioContext(1, frames, INPUT_SAMPLE_RATE);
  const node = offline.createBufferSource();
  node.buffer = source;
  node.connect(offline.destination);
  node.start();
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0).slice();
}

/** Decodes any file the browser can read. Throws when it cannot. */
export async function decodeClip(blob: Blob): Promise<DecodedClip> {
  const buffer = await audioContext().decodeAudioData(await blob.arrayBuffer());
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
  return {
    samples: await toInputRate(channels, buffer.sampleRate),
    durationS: buffer.duration,
    sourceRate: buffer.sampleRate,
    sourceChannels: buffer.numberOfChannels,
  };
}

/** A 16 kHz mono WAV, which VoxBridge reads without ffmpeg. */
export function inputWav(samples: Float32Array): Blob {
  return new Blob([encodeWav(samples, INPUT_SAMPLE_RATE)], { type: "audio/wav" });
}

export interface Recording {
  stop(): Promise<Blob>;
  cancel(): void;
  /** 0..1, the current input level. */
  level(): number;
}

/** Starts recording the microphone. Throws if access is refused or there is no microphone. */
export async function startRecording(): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const recorder = new MediaRecorder(stream);
  const parts: Blob[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data.size > 0) parts.push(e.data);
  };
  const ctx = audioContext();
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  const source = ctx.createMediaStreamSource(stream);
  source.connect(analyser);
  const frame = new Float32Array(analyser.fftSize);
  const release = () => {
    source.disconnect();
    stream.getTracks().forEach((t) => t.stop());
  };
  recorder.start(250);
  return {
    level() {
      analyser.getFloatTimeDomainData(frame);
      let sum = 0;
      for (const v of frame) sum += v * v;
      return Math.min(1, Math.sqrt(sum / frame.length) * 4);
    },
    stop() {
      return new Promise((resolve) => {
        recorder.onstop = () => {
          release();
          resolve(new Blob(parts, { type: recorder.mimeType || "audio/webm" }));
        };
        recorder.stop();
      });
    },
    cancel() {
      recorder.onstop = release;
      if (recorder.state !== "inactive") recorder.stop();
      else release();
    },
  };
}

/**
 * Plays streamed audio back to back: each piece is scheduled right after the last one queued,
 * across results, so two syntheses never talk over each other.
 */
export class Playback {
  private playhead = 0;
  private sources = new Map<string, Set<AudioBufferSourceNode>>();
  private ends = new Map<string, number>();

  /**
   * Queues `samples` for result `id`. Returns the delay in ms until it is heard, so callers can
   * report when audio actually started.
   */
  play(id: string, samples: Float32Array, rate: number): number {
    const ctx = audioContext();
    if (ctx.state === "suspended") void ctx.resume();
    const buffer = new AudioBuffer({ length: samples.length, numberOfChannels: 1, sampleRate: rate });
    buffer.copyToChannel(samples as Float32Array<ArrayBuffer>, 0);
    const node = ctx.createBufferSource();
    node.buffer = buffer;
    node.connect(ctx.destination);
    // A small lead when the queue has run dry, so the first piece is not clipped.
    const at = Math.max(this.playhead, ctx.currentTime + 0.04);
    node.start(at);
    this.playhead = at + buffer.duration;
    this.ends.set(id, this.playhead);
    const set = this.sources.get(id) ?? new Set();
    set.add(node);
    this.sources.set(id, set);
    node.onended = () => set.delete(node);
    return (at - ctx.currentTime) * 1000;
  }

  /** Plays a whole clip from the start, after stopping everything else. */
  replay(id: string, chunks: Float32Array[], rate: number): void {
    this.stopAll();
    this.play(id, concat(chunks), rate);
  }

  /** Seconds until `id`'s queued audio has finished, 0 if it has. */
  remaining(id: string): number {
    const end = this.ends.get(id);
    return end === undefined ? 0 : Math.max(0, end - audioContext().currentTime);
  }

  isPlaying(id: string): boolean {
    return (this.sources.get(id)?.size ?? 0) > 0;
  }

  stop(id: string): void {
    for (const node of this.sources.get(id) ?? []) {
      node.onended = null;
      node.stop();
    }
    this.sources.delete(id);
    this.ends.delete(id);
    this.playhead = Math.max(audioContext().currentTime, ...this.ends.values(), 0);
  }

  stopAll(): void {
    for (const id of [...this.sources.keys()]) this.stop(id);
    this.playhead = 0;
  }
}

export const playback = typeof window === "undefined" ? (null as unknown as Playback) : new Playback();
