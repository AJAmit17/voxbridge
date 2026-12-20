// What the server would refuse, checked before sending, from the model listing alone. Each
// check mirrors one in the server's gateway so the Lab says why up front instead of after a round trip.

import { languageName, type Model } from "./models";

/** Uploads over this are refused with 413. */
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
/** Audio shorter than this is refused. */
export const MIN_AUDIO_SECONDS = 0.1;
/** Audio longer than this is refused by every model. */
export const MAX_AUDIO_SECONDS = 30 * 60;
/** Speech input longer than this many characters is refused. */
export const MAX_SPEECH_CHARS = 4096;

export interface Clip {
  /** Seconds, or null when the browser could not decode the file to measure it. */
  durationS: number | null;
  sizeBytes: number;
}

function sentence(text: string): string {
  const t = text.trim();
  return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? "" : ".");
}

/** Why the model cannot be used here at all, if it cannot; nothing else matters then. */
function availability(model: Model): string[] {
  return model.available ? [] : [sentence(model.unavailable_reason ?? "Not available on this server")];
}

function languageLabel(code: string): string {
  const name = languageName(code);
  return name === code ? code : `${name} (${code})`;
}

/**
 * Reasons `model` would refuse to transcribe `clip` in `language` (null: detect it). Empty
 * means the request can go.
 */
export function transcriptionProblems(model: Model, language: string | null, clip: Clip | null): string[] {
  const problems = availability(model);
  if (problems.length) return problems;
  if (!model.tasks.includes("stt")) problems.push("Does not transcribe speech.");
  if (language && !model.languages.includes(language)) {
    problems.push(`Does not list ${languageLabel(language)}.`);
  }
  if (!language && model.capabilities.language_detection === undefined) {
    problems.push("Needs a language: it does not detect one.");
  }
  if (clip) {
    if (clip.sizeBytes > MAX_UPLOAD_BYTES) {
      problems.push(`The file is ${(clip.sizeBytes / 1048576).toFixed(1)} MiB; uploads are capped at 25 MiB.`);
    }
    const d = clip.durationS;
    if (d !== null) {
      if (d < MIN_AUDIO_SECONDS) problems.push("The clip is shorter than 0.1 seconds.");
      const max = Math.min(model.max_audio_seconds ?? MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
      if (d > max) problems.push(`Takes at most ${formatSeconds(max)}; this clip is ${formatSeconds(d)}.`);
    }
  }
  return problems;
}

/** Reasons `model` would refuse to speak `text` with `voice` in `language`. */
export function speechProblems(model: Model, voice: string, language: string | null, text: string): string[] {
  const problems = availability(model);
  if (problems.length) return problems;
  if (!model.tasks.includes("tts")) problems.push("Does not synthesize speech.");
  if (!model.voices.some((v) => v.toLowerCase() === voice.toLowerCase())) {
    problems.push(`Has no voice “${voice}”.`);
  }
  if (language && !model.languages.includes(language)) {
    problems.push(`Does not list ${languageLabel(language)}.`);
  }
  return [...problems, ...textProblems(text)];
}

/** Problems with the text itself, the same for every model. */
export function textProblems(text: string): string[] {
  if (text.trim() === "") return ["Type something to say."];
  const chars = [...text].length;
  if (chars > MAX_SPEECH_CHARS) return [`The text is ${chars} characters; the limit is ${MAX_SPEECH_CHARS}.`];
  return [];
}

export function formatSeconds(s: number): string {
  if (s < 60) return `${Number.isInteger(s) ? s : s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  const rest = Math.round(s - m * 60);
  return rest ? `${m} min ${rest} s` : `${m} min`;
}
