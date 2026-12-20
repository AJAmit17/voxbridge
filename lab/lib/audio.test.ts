import { describe, expect, it } from "vitest";

import { concat, encodeWav, Pcm16Decoder, peaks } from "./audio";

describe("encodeWav", () => {
  it("writes a 16-bit mono header and clamps samples", () => {
    const view = new DataView(encodeWav(new Float32Array([0, 1, -1, 2]), 16_000));
    expect(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))).toBe("RIFF");
    expect(view.getUint32(24, true)).toBe(16_000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getUint32(40, true)).toBe(8);
    expect([0, 1, 2, 3].map((i) => view.getInt16(44 + i * 2, true))).toEqual([0, 32767, -32768, 32767]);
  });
});

describe("Pcm16Decoder", () => {
  it("carries a split sample over to the next chunk", () => {
    const decoder = new Pcm16Decoder();
    // 0x4000 = 16384 (0.5) and 0xC000 = -16384 (-0.5), little-endian, split mid-sample.
    expect([...decoder.push(new Uint8Array([0x00, 0x40, 0x00]))]).toEqual([0.5]);
    expect([...decoder.push(new Uint8Array([0xc0]))]).toEqual([-0.5]);
    expect(decoder.push(new Uint8Array([]))).toHaveLength(0);
  });
});

describe("peaks and concat", () => {
  it("takes the loudest sample per bucket", () => {
    expect(peaks(new Float32Array([0.1, -0.9, 0.2, 0.3]), 2).map((v) => +v.toFixed(2))).toEqual([0.9, 0.3]);
    expect(peaks(new Float32Array(0), 4)).toEqual([]);
  });

  it("joins chunks in order", () => {
    expect([...concat([new Float32Array([1]), new Float32Array([2, 3])])]).toEqual([1, 2, 3]);
  });
});
