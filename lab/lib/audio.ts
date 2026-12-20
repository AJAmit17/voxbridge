// Audio helpers that need no browser: WAV framing, 16-bit PCM decoding, waveform peaks.

/** What VoxBridge's `pcm` speech format carries: 24 kHz, 16-bit little-endian, mono. */
export const SPEECH_SAMPLE_RATE = 24_000;
/** What its models take; a 16 kHz mono 16-bit WAV is decoded without ffmpeg. */
export const INPUT_SAMPLE_RATE = 16_000;

/** A 16-bit mono WAV of `samples` (floats in -1..1). */
export function encodeWav(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const ascii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  ascii(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  ascii(8, "WAVE");
  ascii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  ascii(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

/**
 * Turns a byte stream of 16-bit little-endian PCM into float samples, chunk by chunk. A chunk
 * may end halfway through a sample; its first byte waits for the next chunk.
 */
export class Pcm16Decoder {
  private carry: number | null = null;

  push(chunk: Uint8Array): Float32Array {
    let bytes = chunk;
    if (this.carry !== null) {
      bytes = new Uint8Array(chunk.length + 1);
      bytes[0] = this.carry;
      bytes.set(chunk, 1);
      this.carry = null;
    }
    const count = Math.floor(bytes.length / 2);
    if (bytes.length % 2 === 1) this.carry = bytes[bytes.length - 1];
    const out = new Float32Array(count);
    const view = new DataView(bytes.buffer, bytes.byteOffset, count * 2);
    for (let i = 0; i < count; i++) out[i] = view.getInt16(i * 2, true) / 0x8000;
    return out;
  }
}

/** The loudest absolute sample in each of `buckets` equal slices, for drawing a waveform. */
export function peaks(samples: Float32Array, buckets: number): number[] {
  const out: number[] = [];
  if (samples.length === 0 || buckets <= 0) return out;
  const size = samples.length / buckets;
  for (let b = 0; b < buckets; b++) {
    let max = 0;
    const end = Math.min(samples.length, Math.floor((b + 1) * size));
    for (let i = Math.floor(b * size); i < end; i++) {
      const v = Math.abs(samples[i]);
      if (v > max) max = v;
    }
    out.push(max);
  }
  return out;
}

/** Joins sample chunks into one array. */
export function concat(chunks: Float32Array[]): Float32Array {
  const out = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}
