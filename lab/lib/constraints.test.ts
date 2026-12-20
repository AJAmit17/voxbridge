import { describe, expect, it } from "vitest";

import { speechProblems, textProblems, transcriptionProblems } from "./constraints";
import { DEFAULT_LIMITS, parseModel, type Model } from "./models";

function model(overrides: Record<string, unknown>): Model {
  return parseModel({
    id: "m",
    tasks: ["stt"],
    languages: ["en", "hi"],
    capabilities: { language_detection: "native" },
    license: {},
    class: "default",
    limits: [],
    voices: [],
    requires: [],
    backends: [],
    max_audio_seconds: null,
    available: true,
    unavailable_reason: null,
    loaded: false,
    ...overrides,
  })!;
}

const clip = (durationS: number | null, sizeBytes = 1000) => ({ durationS, sizeBytes });

describe("transcriptionProblems", () => {
  it("lets a plain request through", () => {
    expect(transcriptionProblems(model({}), null, clip(5))).toEqual([]);
    expect(transcriptionProblems(model({}), "hi", clip(5))).toEqual([]);
  });

  it("gives only the server's reason for an unavailable model", () => {
    const m = model({ available: false, unavailable_reason: "`x` is experimental; start the server with `--experimental x` to use it", capabilities: {} });
    expect(transcriptionProblems(m, null, clip(5))).toEqual(["`x` is experimental; start the server with `--experimental x` to use it."]);
  });

  it("asks for a language when the model cannot detect one", () => {
    const m = model({ capabilities: {} });
    expect(transcriptionProblems(m, null, null)).toEqual(["Needs a language: it does not detect one."]);
    expect(transcriptionProblems(m, "hi", null)).toEqual([]);
  });

  it("refuses a language the model does not list", () => {
    expect(transcriptionProblems(model({}), "kn", null)).toEqual(["Does not list Kannada (kn)."]);
  });

  it("holds audio to the model's maximum length", () => {
    const m = model({ max_audio_seconds: 30 });
    expect(transcriptionProblems(m, null, clip(30))).toEqual([]);
    expect(transcriptionProblems(m, null, clip(41.2))).toEqual(["Takes at most 30 s; this clip is 41.2 s."]);
    // Unknown length: the server decides.
    expect(transcriptionProblems(m, null, clip(null))).toEqual([]);
  });

  it("leaves longer audio to the server when it cuts audio for the model", () => {
    const m = model({ max_audio_seconds: 30, capabilities: { language_detection: "native", long_audio: "runtime" } });
    expect(transcriptionProblems(m, null, clip(600))).toEqual([]);
    expect(transcriptionProblems(m, null, clip(1801))).toEqual(["Takes at most 30 min; this clip is 30 min 1 s."]);
  });

  it("applies the server-wide limits to every model", () => {
    expect(transcriptionProblems(model({}), null, clip(0.05))).toEqual(["The clip is shorter than 0.1 seconds."]);
    expect(transcriptionProblems(model({}), null, clip(1801))).toEqual(["Takes at most 30 min; this clip is 30 min 1 s."]);
    expect(transcriptionProblems(model({}), null, clip(5, 26 * 1024 * 1024))[0]).toMatch(/capped at 25 MiB/);
  });

  it("holds a request to the limits the server states", () => {
    const limits = { ...DEFAULT_LIMITS, max_upload_bytes: 1048576, min_audio_seconds: 0.5, max_audio_seconds: 60 };
    expect(transcriptionProblems(model({}), null, clip(0.3), limits)).toEqual(["The clip is shorter than 0.5 seconds."]);
    expect(transcriptionProblems(model({}), null, clip(61), limits)).toEqual(["Takes at most 1 min; this clip is 1 min 1 s."]);
    expect(transcriptionProblems(model({}), null, clip(5, 2 * 1048576), limits)).toEqual(["The file is 2 MiB; uploads are capped at 1 MiB."]);
  });

  it("asks for a language when the server says the model needs one", () => {
    const m = model({ requires_language: true });
    expect(transcriptionProblems(m, null, null)).toEqual(["Needs a language: it does not detect one."]);
  });

  it("refuses a model that does not transcribe", () => {
    expect(transcriptionProblems(model({ tasks: ["tts"] }), null, null)).toContain("Does not transcribe speech.");
  });
});

describe("speechProblems", () => {
  const tts = model({ tasks: ["tts"], voices: ["Ahana", "Kayal"], languages: ["en", "hi", "kn"], capabilities: {} });

  it("accepts a listed voice in any case", () => {
    expect(speechProblems(tts, "ahana", "hi", "नमस्ते")).toEqual([]);
  });

  it("names each problem", () => {
    expect(speechProblems(tts, "alloy", "ta", "")).toEqual(["Has no voice “alloy”.", "Does not list Tamil (ta).", "Type something to say."]);
  });

  it("holds instructions to the served limit, for a model that takes them only", () => {
    const parler = model({ tasks: ["tts"], voices: ["Rohit"], capabilities: { instructions: "native" } });
    const limits = { ...DEFAULT_LIMITS, max_instructions_chars: 10 };
    expect(speechProblems(parler, "Rohit", null, "hi", limits, "Very slow.")).toEqual([]);
    expect(speechProblems(parler, "Rohit", null, "hi", limits, "Slow and clear")).toEqual([
      "The delivery description is 14 characters; the limit is 10.",
    ]);
    // A model without the capability is sent none, so they cannot be a problem for it.
    expect(speechProblems(tts, "Ahana", null, "hi", limits, "Slow and clear")).toEqual([]);
  });

  it("holds the text to the served limit", () => {
    expect(textProblems("a".repeat(11), { ...DEFAULT_LIMITS, max_speech_input_chars: 10 })).toEqual(["The text is 11 characters; the limit is 10."]);
  });

  it("counts characters, not UTF-16 units", () => {
    expect(textProblems("क".repeat(4096))).toEqual([]);
    expect(textProblems("😀".repeat(4096))).toEqual([]);
    expect(textProblems("a".repeat(4097))).toEqual(["The text is 4097 characters; the limit is 4096."]);
    expect(textProblems("   ")).toEqual(["Type something to say."]);
  });
});
