// The benchmark tool's committed sample report (python/bench/sample_report.json) is what the
// Benchmark screen shows when no run exists, so the Lab must read it, not just its own fixture.

import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { markedAsSample, parseReport } from "./report";

const benchSample = JSON.parse(readFileSync(new URL("../../python/bench/sample_report.json", import.meta.url), "utf8"));

describe("the benchmark tool's sample report", () => {
  it("parses without warnings and is marked as a sample", () => {
    const { report, warnings } = parseReport(benchSample);
    expect(warnings).toEqual([]);
    expect(markedAsSample(benchSample)).toBe(true);
    expect(report.stt.length).toBe(benchSample.stt.length);
    expect(report.tts.length).toBe(benchSample.tts.length);
    expect(report.memory.length).toBe(benchSample.memory.length);
  });
});
