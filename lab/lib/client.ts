// The browser's side of the VoxBridge API, reached through the Lab's proxy at /api/vb.

import { Pcm16Decoder, SPEECH_SAMPLE_RATE } from "./audio";
import { parseModelList, type Model } from "./models";
import { errorMessage, sendWithStartRetry, type Waiting } from "./retry";

export const API = "/api/vb";

/** A refusal or failure with the server's own message. */
export class ApiFailure extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export async function fetchModels(signal?: AbortSignal): Promise<Model[]> {
  const response = await fetch(`${API}/v1/audio/models`, { signal, cache: "no-store" });
  if (!response.ok) throw new ApiFailure(await errorMessage(response), response.status);
  return parseModelList(await response.json());
}

export interface Transcript {
  text: string;
  /** Detected or given language, as the server reports it. */
  language: string | null;
  /** Audio length as the server decoded it. */
  durationS: number | null;
  /** From sending the request that succeeded to its full answer. */
  elapsedMs: number;
  /** Seconds spent waiting for the model to start before that. */
  waitedS: number;
}

export interface Hooks {
  signal?: AbortSignal;
  onWaiting?: (waiting: Waiting) => void;
  /** The request that will be answered is on its way (after any waiting). */
  onSending?: () => void;
}

export async function transcribe(
  args: { model: string; audio: Blob; filename: string; language: string | null },
  hooks: Hooks = {},
): Promise<Transcript> {
  let started = 0;
  let waitedS = 0;
  const response = await sendWithStartRetry(
    () => {
      const form = new FormData();
      form.set("file", args.audio, args.filename);
      form.set("model", args.model);
      form.set("response_format", "verbose_json");
      if (args.language) form.set("language", args.language);
      hooks.onSending?.();
      started = performance.now();
      return fetch(`${API}/v1/audio/transcriptions`, { method: "POST", body: form, signal: hooks.signal });
    },
    {
      signal: hooks.signal,
      onWaiting: (w) => {
        waitedS = w.waitedS + (w.retryAt - Date.now()) / 1000;
        hooks.onWaiting?.(w);
      },
    },
  );
  if (!response.ok) throw new ApiFailure(await errorMessage(response), response.status);
  const body = (await response.json()) as { text?: unknown; language?: unknown; duration?: unknown };
  return {
    text: typeof body.text === "string" ? body.text : "",
    language: typeof body.language === "string" ? body.language : null,
    durationS: typeof body.duration === "number" ? body.duration : null,
    elapsedMs: performance.now() - started,
    waitedS: Math.round(waitedS),
  };
}

export interface Speech {
  samples: Float32Array[];
  sampleRate: number;
  /** From sending the request that succeeded to its first audio bytes. */
  firstAudioMs: number | null;
  /** From sending it to the end of the stream. */
  totalMs: number;
  waitedS: number;
  /** Set when the stream ended without its final chunk: the audio is what arrived. */
  cutOff: string | null;
}

/**
 * Speaks `input`, handing each piece of audio to `onAudio` as it arrives. Asks for `pcm` (24 kHz
 * 16-bit mono): it needs no ffmpeg on the server and no decoder in the browser, so the first
 * bytes can play the moment they land.
 */
export async function synthesize(
  args: { model: string; voice: string; language: string | null; input: string },
  hooks: Hooks & { onAudio?: (samples: Float32Array, atMs: number) => void } = {},
): Promise<Speech> {
  let started = 0;
  let waitedS = 0;
  const body = JSON.stringify({
    model: args.model,
    voice: args.voice,
    input: args.input,
    response_format: "pcm",
    ...(args.language ? { language: args.language } : {}),
  });
  const response = await sendWithStartRetry(
    () => {
      hooks.onSending?.();
      started = performance.now();
      return fetch(`${API}/v1/audio/speech`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
        signal: hooks.signal,
      });
    },
    {
      signal: hooks.signal,
      onWaiting: (w) => {
        waitedS = w.waitedS + (w.retryAt - Date.now()) / 1000;
        hooks.onWaiting?.(w);
      },
    },
  );
  if (!response.ok || !response.body) throw new ApiFailure(await errorMessage(response), response.status);

  const decoder = new Pcm16Decoder();
  const samples: Float32Array[] = [];
  let firstAudioMs: number | null = null;
  let cutOff: string | null = null;
  const reader = response.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = decoder.push(value);
      if (chunk.length === 0) continue;
      const at = performance.now() - started;
      firstAudioMs ??= at;
      samples.push(chunk);
      hooks.onAudio?.(chunk, at);
    }
  } catch (e) {
    if (hooks.signal?.aborted) throw e;
    cutOff = "The server ended the stream before the speech was finished; what arrived is kept.";
  }
  return {
    samples,
    sampleRate: SPEECH_SAMPLE_RATE,
    firstAudioMs,
    totalMs: performance.now() - started,
    waitedS: Math.round(waitedS),
    cutOff,
  };
}
