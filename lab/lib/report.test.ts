import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { byLanguage, largeEnough, MIN_UTTERANCES, parseReport, ReportError, sttDataKey } from "./report";

const fixture = JSON.parse(readFileSync(new URL("../e2e/fixtures/sample_report.json", import.meta.url), "utf8"));

describe("parseReport", () => {
  it("reads the full shape", () => {
    const { report, warnings } = parseReport(fixture);
    expect(warnings).toEqual([]);
    expect(report.hardware.chip).toBe("Apple M5");
    expect(report.voxbridge.features).toEqual(["metal"]);
    expect(report.stt).toHaveLength(7);
    expect(report.tts[0].time_to_first_audio_ms).toEqual({ p50: 360, p95: 512 });
    expect(report.memory.map((m) => m.model)).toContain("maya2-native");
    expect(report.normalization.hi).toMatch(/danda/);
  });

  it("tolerates missing optional fields", () => {
    const { report, warnings } = parseReport({ schema: 1, stt: [{ model: "a", language: "hi" }], tts: [{ model: "b", language: "kn" }] });
    expect(warnings).toEqual([]);
    expect(report.stt[0]).toMatchObject({ model: "a", language: "hi", wer: undefined, utterances: undefined });
    expect(report.tts[0].time_to_first_audio_ms).toBeUndefined();
    expect(report.memory).toEqual([]);
    expect(report.hardware).toEqual({});
  });

  it("drops rows without identity and says so", () => {
    const { report, warnings } = parseReport({ schema: 1, stt: [{ model: "a" }, { language: "hi" }, { model: "a", language: "hi" }] });
    expect(report.stt).toHaveLength(1);
    expect(warnings).toEqual(["2 rows without a model or language were left out."]);
  });

  it("warns about an unknown schema and a malformed section", () => {
    const { warnings } = parseReport({ schema: 2, stt: "nope" });
    expect(warnings).toHaveLength(2);
    expect(parseReport({}).warnings[0]).toMatch(/no schema version/);
  });

  it("ignores values of the wrong type", () => {
    const { report } = parseReport({ schema: 1, stt: [{ model: "a", language: "hi", wer: "0.2", utterances: null }] });
    expect(report.stt[0].wer).toBeUndefined();
    expect(report.stt[0].utterances).toBeUndefined();
  });

  it("rejects what is not an object", () => {
    expect(() => parseReport([])).toThrow(ReportError);
    expect(() => parseReport(null)).toThrow(ReportError);
  });
});

describe("the 200-utterance rule", () => {
  it("needs at least 200 utterances", () => {
    expect(MIN_UTTERANCES).toBe(200);
    expect(largeEnough(200)).toBe(true);
    expect(largeEnough(199)).toBe(false);
    expect(largeEnough(undefined)).toBe(false);
  });

  it("marks the fixture's small Kannada rows and only those", () => {
    const small = parseReport(fixture).report.stt.filter((r) => !largeEnough(r.utterances));
    expect(small.map((r) => `${r.language}:${r.model}`)).toEqual(["kn:whisper-large-v3-turbo", "kn:indic-conformer-600m"]);
  });
});

describe("byLanguage", () => {
  it("groups by language and orders models by name, never by score", () => {
    const groups = byLanguage(parseReport(fixture).report.stt, sttDataKey);
    expect(groups.map((g) => g.language)).toEqual(["hi", "kn", "en"]);
    expect(groups[0].rows.map((r) => r.model)).toEqual(["indic-conformer-600m", "whisper-large-v3-turbo", "whisper-tiny"]);
    expect(groups.every((g) => !g.mixedData)).toBe(true);
  });

  it("notices rows measured on different data", () => {
    const rows = [
      { model: "a", language: "hi", dataset: "google/fleurs", subset: "all" },
      { model: "b", language: "hi", dataset: "google/fleurs", subset: "common" },
    ];
    expect(byLanguage(rows, sttDataKey)[0].mixedData).toBe(true);
  });
});
