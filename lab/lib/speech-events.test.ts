import { describe, expect, it } from "vitest";

import { SpeechEvents } from "./speech-events";

const encode = (text: string) => new TextEncoder().encode(text);
const delta = (bytes: number[]) => `data: ${JSON.stringify({ type: "speech.audio.delta", audio: btoa(String.fromCharCode(...bytes)) })}\n\n`;
const done = `data: ${JSON.stringify({ type: "speech.audio.done", usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0 } })}\n\n`;

describe("SpeechEvents", () => {
  it("decodes deltas and notices the done event, even split across chunks", () => {
    const stream = delta([1, 2, 3]) + delta([255, 0]) + done;
    const events = new SpeechEvents();
    const audio: number[] = [];
    let finished = false;
    for (let i = 0; i < stream.length; i += 7) {
      const batch = events.push(encode(stream.slice(i, i + 7)));
      for (const a of batch.audio) audio.push(...a);
      finished ||= batch.done;
    }
    expect(audio).toEqual([1, 2, 3, 255, 0]);
    expect(finished).toBe(true);
  });

  it("does not take a stream that stops after its deltas for a finished one", () => {
    const batch = new SpeechEvents().push(encode(delta([1, 2]) + delta([3, 4])));
    expect(batch.audio).toHaveLength(2);
    expect(batch.done).toBe(false);
  });
});
