import { describe, expect, it } from "vitest";

import {
  anyLanguages,
  DEFAULT_LIMITS,
  defaultSpeaker,
  defaultTranscriber,
  languageName,
  parseModelList,
  parseServerLimits,
  sharedLanguages,
} from "./models";

describe("parseModelList", () => {
  it("reads the listing leniently", () => {
    const [m] = parseModelList({
      object: "list",
      data: [
        {
          id: "maya2-native",
          tasks: ["tts", "vad?"],
          capabilities: { streaming: "native", cloning: "someday" },
          backends: [{ platform: "macos-arm64", runtime: "worker", measured: { footprint_mb: 5950 } }],
          requires: [{ name: "codec", repository: "kyutai/x", revision: "abc", license: "CC-BY-4.0" }],
        },
        { tasks: ["stt"] },
      ],
    });
    expect(m.tasks).toEqual(["tts"]);
    expect(m.capabilities).toEqual({ streaming: "native" });
    expect(m.backends[0].measured).toEqual({ footprint_mb: 5950, real_time_factor: undefined, time_to_first_audio_ms: undefined });
    expect(m.requires[0].license).toBe("CC-BY-4.0");
    expect(m.available).toBe(true);
    expect(m.max_audio_seconds).toBeNull();
  });

  it("reads the pinned weights and what a transcription needs", () => {
    const [conformer] = parseModelList({
      data: [
        {
          id: "indic-conformer-600m",
          repository: "ai4bharat/indic-conformer-600m-multilingual",
          revision: "2a77d305038dfc502fd9464e7d028b90381976cb",
          tasks: ["stt"],
          requires_language: true,
          max_audio_seconds: 30,
        },
      ],
    });
    expect(conformer.repository).toBe("ai4bharat/indic-conformer-600m-multilingual");
    expect(conformer.revision).toBe("2a77d305038dfc502fd9464e7d028b90381976cb");
    expect(conformer.requires_language).toBe(true);
    expect(conformer.max_audio_seconds).toBe(30);
  });

  it("reads an older server's listing as that server meant it", () => {
    const [detects, needs, speaks] = parseModelList({
      data: [
        { id: "whisper", tasks: ["stt"], capabilities: { language_detection: "native" }, max_audio_seconds: null },
        { id: "conformer", tasks: ["stt"], capabilities: {} },
        { id: "maya", tasks: ["tts"] },
      ],
    });
    expect([detects.requires_language, needs.requires_language, speaks.requires_language]).toEqual([false, true, false]);
    // A null limit meant the server's own 30 minutes.
    expect(detects.max_audio_seconds).toBe(1800);
    expect(speaks.max_audio_seconds).toBeNull();
    expect(detects.repository).toBeNull();
  });

  it("keeps the voice activity detector's task", () => {
    const [m] = parseModelList({ data: [{ id: "silero-vad", tasks: ["vad"] }] });
    expect(m.tasks).toEqual(["vad"]);
  });

  it("returns nothing for a malformed listing", () => {
    expect(parseModelList(null)).toEqual([]);
    expect(parseModelList({ data: "x" })).toEqual([]);
  });
});

describe("languages", () => {
  const models = parseModelList({
    data: [
      { id: "a", languages: ["ta", "hi", "fr"] },
      { id: "b", languages: ["hi", "kn", "ta"] },
    ],
  });

  it("names languages, falling back to the code", () => {
    expect(languageName("hi")).toBe("Hindi");
    expect(languageName("zz-not-a-language")).toBe("zz-not-a-language");
  });

  it("finds shared and combined languages, focus languages first", () => {
    expect(sharedLanguages(models)).toEqual(["ta", "hi"]);
    expect(anyLanguages(models)).toEqual(["hi", "kn", "ta", "fr"]);
  });
});

describe("defaultTranscriber", () => {
  const listing = (loaded: string[]) =>
    parseModelList({
      data: [
        { id: "conformer", tasks: ["stt"], languages: ["hi"], capabilities: {}, loaded: loaded.includes("conformer") },
        { id: "large", tasks: ["stt"], languages: ["en", "hi"], capabilities: { language_detection: "native" }, loaded: loaded.includes("large") },
        { id: "tiny", tasks: ["stt"], languages: ["en", "hi"], capabilities: { language_detection: "native" }, loaded: loaded.includes("tiny") },
        { id: "off", tasks: ["stt"], capabilities: { language_detection: "native" }, available: false, loaded: false },
      ],
    });

  it("skips a model that would need a language the user has not chosen", () => {
    expect(defaultTranscriber(listing([]))?.id).toBe("large");
  });

  it("prefers a loaded model", () => {
    expect(defaultTranscriber(listing(["tiny", "conformer"]))?.id).toBe("tiny");
    expect(defaultTranscriber(listing(["conformer"]), "hi")?.id).toBe("conformer");
  });
});

describe("defaultSpeaker", () => {
  const listing = (parler: { class: string; available?: boolean }) =>
    parseModelList({
      data: [
        { id: "indic-parler-tts", tasks: ["tts"], voices: ["Amit"], class: parler.class, available: parler.available ?? true },
        { id: "maya2-native", tasks: ["tts"], voices: ["Ahana"], class: "default" },
        { id: "silent", tasks: ["tts"], voices: [], class: "default" },
      ],
    });

  it("picks a default-class model before an experimental one listed first", () => {
    expect(defaultSpeaker(listing({ class: "experimental" }))?.id).toBe("maya2-native");
  });

  it("takes the first with voices when none is experimental", () => {
    expect(defaultSpeaker(listing({ class: "default" }))?.id).toBe("indic-parler-tts");
  });

  it("falls back to an experimental model when it is the only one", () => {
    const only = parseModelList({ data: [{ id: "x", tasks: ["tts"], voices: ["V"], class: "experimental" }] });
    expect(defaultSpeaker(only)?.id).toBe("x");
  });
});

describe("parseServerLimits", () => {
  it("takes the served limits, and the old ones for any the server leaves out", () => {
    expect(parseServerLimits({ data: [] })).toEqual(DEFAULT_LIMITS);
    const limits = parseServerLimits({ server_limits: { max_upload_bytes: 1024, max_instructions_chars: 50, max_speech_input_chars: "lots" } });
    expect(limits.max_upload_bytes).toBe(1024);
    expect(limits.max_instructions_chars).toBe(50);
    expect(limits.max_speech_input_chars).toBe(4096);
  });
});
