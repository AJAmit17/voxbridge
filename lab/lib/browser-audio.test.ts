import { describe, expect, it } from "vitest";

import { ClockWatch, STALL_MS } from "./browser-audio";

describe("ClockWatch", () => {
  it("counts a clock that keeps moving as moving", () => {
    const watch = new ClockWatch();
    for (let ms = 0; ms <= 5000; ms += 100) {
      watch.observe(ms / 1000, ms);
      expect(watch.stalled(ms)).toBe(false);
    }
  });

  it("counts a clock that stands still past the bound as stalled", () => {
    const watch = new ClockWatch();
    watch.observe(0.005, 0);
    watch.observe(0.005, STALL_MS);
    expect(watch.stalled(STALL_MS)).toBe(false);
    watch.observe(0.005, STALL_MS + 1);
    expect(watch.stalled(STALL_MS + 1)).toBe(true);
    // It moves again: playing resumes.
    watch.observe(0.1, STALL_MS + 50);
    expect(watch.stalled(STALL_MS + 50)).toBe(false);
  });

  it("gives newly queued audio the whole bound", () => {
    const watch = new ClockWatch();
    watch.observe(0.005, 0);
    expect(watch.stalled(5000)).toBe(true);
    watch.restart(5000);
    expect(watch.stalled(5000 + STALL_MS)).toBe(false);
    expect(watch.stalled(5001 + STALL_MS)).toBe(true);
  });
});
