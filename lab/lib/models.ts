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
  /** Not in the listing today; shown when a server sends it. */
  measured?: Measured;
}

export interface Model {
  id: string;
  tasks: Task[];
  languages: string[];
  voices: string[];
  capabilities: Record<string, Mark>;
  license: { code?: string; weights?: string; gated?: boolean };
  class: string;
  limits: string[];
  requires: Requirement[];
  backends: Backend[];
  max_audio_seconds: number | null;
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
  return {
    id: m.id,
    tasks: strings(m.tasks).filter((t): t is Task => t === "stt" || t === "tts" || t === "vad"),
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
      if (backend.measured) {
        parsed.measured = {
          footprint_mb: num(measured.footprint_mb),
          real_time_factor: num(measured.real_time_factor),
          time_to_first_audio_ms: num(measured.time_to_first_audio_ms),
        };
      }
      return parsed;
    }),
    max_audio_seconds: num(m.max_audio_seconds) ?? null,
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
      (language ? m.languages.includes(language) : m.capabilities.language_detection !== undefined),
  );
  return usable.find((m) => m.loaded) ?? usable[0] ?? models.find((m) => m.available && m.tasks.includes("stt"));
}
