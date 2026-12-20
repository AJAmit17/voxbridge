// The shape of `GET /v1/audio/models`, read leniently: a field the server leaves out (or a future
// field it adds) must not break the Lab.

export type Task = "stt" | "tts" | "vad";
export type Mark = "native" | "runtime" | "experimental";

export interface Requirement {
  name: string;
  repository: string;
  revision: string;
  license: string;
}

export interface Measured {
  footprint_mb?: number;
  real_time_factor?: number;
  time_to_first_audio_ms?: number;
}

export interface Backend {
  platform: string;
  runtime: string;
  quantization?: string;
  /** Footprint and speed from a run on that platform; absent until measured. */
  measured?: Measured;
}

export interface Model {
  id: string;
  /** The pinned weights served: Hugging Face repository and commit. */
  repository: string | null;
  revision: string | null;
  tasks: Task[];
  languages: string[];
  voices: string[];
  capabilities: Record<string, Mark>;
  license: { code?: string; weights?: string; gated?: boolean };
  class: string;
  limits: string[];
  requires: Requirement[];
  backends: Backend[];
  /** Longest audio a transcription may be, the server's own cap included; null for no audio. */
  max_audio_seconds: number | null;
  /** A transcription must name `language`: the model does not detect it. */
  requires_language: boolean;
  available: boolean;
  unavailable_reason: string | null;
  loaded: boolean;
}

const MARKS: readonly string[] = ["native", "runtime", "experimental"];

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
}

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function num(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function parseModel(raw: unknown): Model | null {
  const m = record(raw);
  if (typeof m.id !== "string") return null;
  const capabilities: Record<string, Mark> = {};
  for (const [name, mark] of Object.entries(record(m.capabilities))) {
    if (typeof mark === "string" && MARKS.includes(mark)) capabilities[name] = mark as Mark;
  }
  const license = record(m.license);
  const tasks = strings(m.tasks).filter((t): t is Task => t === "stt" || t === "tts" || t === "vad");
  return {
    id: m.id,
    repository: typeof m.repository === "string" ? m.repository : null,
    revision: typeof m.revision === "string" ? m.revision : null,
    tasks,
    languages: strings(m.languages),
    voices: strings(m.voices),
    capabilities,
    license: {
      code: typeof license.code === "string" ? license.code : undefined,
      weights: typeof license.weights === "string" ? license.weights : undefined,
      gated: typeof license.gated === "boolean" ? license.gated : undefined,
    },
    class: typeof m.class === "string" ? m.class : "default",
    limits: strings(m.limits),
    requires: (Array.isArray(m.requires) ? m.requires : []).map((r) => {
      const req = record(r);
      return {
        name: String(req.name ?? ""),
        repository: String(req.repository ?? ""),
        revision: String(req.revision ?? ""),
        license: String(req.license ?? ""),
      };
    }),
    backends: (Array.isArray(m.backends) ? m.backends : []).map((b) => {
      const backend = record(b);
      const measured = record(backend.measured);
      const parsed: Backend = {
        platform: String(backend.platform ?? ""),
        runtime: String(backend.runtime ?? ""),
        quantization: typeof backend.quantization === "string" ? backend.quantization : undefined,
      };
      if (backend.measured && typeof backend.measured === "object") {
        parsed.measured = {
          footprint_mb: num(measured.footprint_mb),
          real_time_factor: num(measured.real_time_factor),
          time_to_first_audio_ms: num(measured.time_to_first_audio_ms),
        };
      }
      return parsed;
    }),
    // A server that predates `requires_language` says it by leaving out language detection, and
    // means its own 30-minute cap by a null `max_audio_seconds`.
    max_audio_seconds: num(m.max_audio_seconds) ?? (tasks.includes("stt") ? DEFAULT_LIMITS.max_audio_seconds : null),
    requires_language:
      typeof m.requires_language === "boolean" ? m.requires_language : tasks.includes("stt") && capabilities.language_detection === undefined,
    // A server that predates `available` serves everything it lists.
    available: m.available !== false,
    unavailable_reason: typeof m.unavailable_reason === "string" ? m.unavailable_reason : null,
    loaded: m.loaded === true,
  };
}

export function parseModelList(raw: unknown): Model[] {
  const data = record(raw).data;
  return (Array.isArray(data) ? data : []).map(parseModel).filter((m): m is Model => m !== null);
}

/** What the server holds every request to, whatever the model. */
export interface ServerLimits {
  max_upload_bytes: number;
  min_audio_seconds: number;
  max_audio_seconds: number;
  max_speech_input_chars: number;
  max_speech_body_bytes: number;
  max_instructions_chars: number;
}

/** The limits of a server too old to state them in its listing. */
export const DEFAULT_LIMITS: ServerLimits = {
  max_upload_bytes: 25 * 1024 * 1024,
  min_audio_seconds: 0.1,
  max_audio_seconds: 30 * 60,
  max_speech_input_chars: 4096,
  max_speech_body_bytes: 64 * 1024,
  max_instructions_chars: 1000,
};

/** The listing's `server_limits`, each missing one taken from [`DEFAULT_LIMITS`]. */
export function parseServerLimits(raw: unknown): ServerLimits {
  const served = record(record(raw).server_limits);
  const limits = { ...DEFAULT_LIMITS };
  for (const key of Object.keys(limits) as (keyof ServerLimits)[]) {
    const value = num(served[key]);
    if (value !== undefined && value >= 0) limits[key] = value;
  }
  return limits;
}

export const TASK_NAMES: Record<Task, string> = {
  stt: "Speech to text",
  tts: "Text to speech",
  vad: "Voice activity detection",
};

const english = typeof Intl !== "undefined" ? new Intl.DisplayNames(["en"], { type: "language" }) : null;

/** "Hindi" for `hi`; the code itself when the platform has no name for it. */
export function languageName(code: string): string {
  try {
    const name = english?.of(code);
    return name && name !== code ? name : code;
  } catch {
    return code;
  }
}

/** The language's name in itself, e.g. "हिन्दी" for `hi`, or null when it is the English name. */
export function nativeLanguageName(code: string): string | null {
  try {
    const name = new Intl.DisplayNames([code], { type: "language" }).of(code);
    return name && name !== code && name !== languageName(code) ? name : null;
  } catch {
    return null;
  }
}

/** Languages every one of `models` lists, in the first model's order. */
export function sharedLanguages(models: Model[]): string[] {
  if (models.length === 0) return [];
  const [first, ...rest] = models;
  return first.languages.filter((l) => rest.every((m) => m.languages.includes(l)));
}

/** Languages any of `models` lists, ordered with the Lab's focus languages first. */
export function anyLanguages(models: Model[]): string[] {
  const seen = new Set<string>();
  for (const m of models) for (const l of m.languages) seen.add(l);
  const focus = ["en", "hi", "kn", "ta"].filter((l) => seen.has(l));
  const rest = [...seen].filter((l) => !focus.includes(l)).sort((a, b) => languageName(a).localeCompare(languageName(b)));
  return [...focus, ...rest];
}

/**
 * The model to pick first for speech: an available one with voices, a default-class one before an
 * experimental one, which may be gated or large and is the user's to choose.
 */
export function defaultSpeaker(models: Model[]): Model | undefined {
  const usable = models.filter((m) => m.available && m.tasks.includes("tts") && m.voices.length);
  return usable.find((m) => m.class !== "experimental") ?? usable[0];
}

/**
 * The model to pick first for transcription: one that can take a request with no language
 * (it detects it), loaded ones first so the first try is quick.
 */
export function defaultTranscriber(models: Model[], language: string | null = null): Model | undefined {
  const usable = models.filter(
    (m) =>
      m.available &&
      m.tasks.includes("stt") &&
      (language ? m.languages.includes(language) : !m.requires_language),
  );
  return usable.find((m) => m.loaded) ?? usable[0] ?? models.find((m) => m.available && m.tasks.includes("stt"));
}
