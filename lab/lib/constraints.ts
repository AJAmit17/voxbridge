// What the server would refuse, checked before sending, from the model listing alone: each model's
// own facts and the limits the server states for every request. Each check mirrors one in the
// server's gateway so the Lab says why up front instead of after a round trip.

import { DEFAULT_LIMITS, languageName, type Model, type ServerLimits } from "./models";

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

function mebibytes(bytes: number): string {
  const mib = bytes / 1048576;
  return `${Number.isInteger(mib) ? mib : mib.toFixed(1)} MiB`;
}

/**
 * Reasons `model` would refuse to transcribe `clip` in `language` (null: detect it). Empty
 * means the request can go.
 */
export function transcriptionProblems(
  model: Model,
  language: string | null,
  clip: Clip | null,
  limits: ServerLimits = DEFAULT_LIMITS,
): string[] {
  const problems = availability(model);
  if (problems.length) return problems;
  if (!model.tasks.includes("stt")) problems.push("Does not transcribe speech.");
  if (language && !model.languages.includes(language)) {
    problems.push(`Does not list ${languageLabel(language)}.`);
  }
  if (!language && model.requires_language) {
    problems.push("Needs a language: it does not detect one.");
  }
  if (clip) {
    if (clip.sizeBytes > limits.max_upload_bytes) {
      problems.push(`The file is ${mebibytes(clip.sizeBytes)}; uploads are capped at ${mebibytes(limits.max_upload_bytes)}.`);
    }
    const d = clip.durationS;
    if (d !== null) {
      if (d < limits.min_audio_seconds) problems.push(`The clip is shorter than ${limits.min_audio_seconds} seconds.`);
      const max = longestUpload(model, limits);
      if (d > max) problems.push(`Takes at most ${formatSeconds(max)}; this clip is ${formatSeconds(d)}.`);
    }
  }
  return problems;
}

/** Whether the server cuts audio longer than `model` takes at once, and transcribes the pieces. */
export function takesLongAudio(model: Model): boolean {
  return "long_audio" in model.capabilities;
}

/**
 * The longest clip `model` is sent: its own `max_audio_seconds` (the longest it takes at once),
 * unless the server cuts longer audio for it, and never more than the server's cap.
 */
export function longestUpload(model: Model, limits: ServerLimits = DEFAULT_LIMITS): number {
  const own = takesLongAudio(model) ? null : model.max_audio_seconds;
  return Math.min(own ?? limits.max_audio_seconds, limits.max_audio_seconds);
}

/** Reasons `model` would refuse to speak `text` with `voice` in `language`, delivered as `instructions`. */
export function speechProblems(
  model: Model,
  voice: string,
  language: string | null,
  text: string,
  limits: ServerLimits = DEFAULT_LIMITS,
  instructions = "",
): string[] {
  const problems = availability(model);
  if (problems.length) return problems;
  if (!model.tasks.includes("tts")) problems.push("Does not synthesize speech.");
  if (!model.voices.some((v) => v.toLowerCase() === voice.toLowerCase())) {
    problems.push(`Has no voice “${voice}”.`);
  }
  if (language && !model.languages.includes(language)) {
    problems.push(`Does not list ${languageLabel(language)}.`);
  }
  // Blank instructions are none; a model without the capability is simply not sent them.
  if (takesInstructions(model)) problems.push(...instructionProblems(instructions, limits));
  return [...problems, ...textProblems(text, limits)];
}

/** Whether `model` is steered by a free-text description of the delivery. */
export function takesInstructions(model: Model): boolean {
  return model.capabilities.instructions !== undefined;
}

export function instructionProblems(instructions: string, limits: ServerLimits = DEFAULT_LIMITS): string[] {
  const chars = [...instructions].length;
  const max = limits.max_instructions_chars;
  return chars > max ? [`The delivery description is ${chars} characters; the limit is ${max}.`] : [];
}

/** Problems with the text itself, the same for every model. */
export function textProblems(text: string, limits: ServerLimits = DEFAULT_LIMITS): string[] {
  if (text.trim() === "") return ["Type something to say."];
  const chars = [...text].length;
  const max = limits.max_speech_input_chars;
  if (chars > max) return [`The text is ${chars} characters; the limit is ${max}.`];
  return [];
}

export function formatSeconds(s: number): string {
  if (s < 60) return `${Number.isInteger(s) ? s : s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  const rest = Math.round(s - m * 60);
  return rest ? `${m} min ${rest} s` : `${m} min`;
}
