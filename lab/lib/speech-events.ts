// The server-sent event form of speech (`stream_format: "sse"`): `speech.audio.delta` events of
// base64 audio, then `speech.audio.done`. The Lab asks for this form because only it says that a
// synthesis finished: a raw audio stream cut off by the server and one ended normally can look
// the same once they have passed through a proxy.

export interface SpeechEventBatch {
  /** Audio bytes of the delta events completed by this chunk, in order. */
  audio: Uint8Array[];
  /** The done event has arrived. */
  done: boolean;
}

function fromBase64(text: string): Uint8Array {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/** Reads the event stream chunk by chunk; an event may be split across chunks. */
export class SpeechEvents {
  private buffer = "";
  private decoder = new TextDecoder();

  push(chunk: Uint8Array): SpeechEventBatch {
    this.buffer += this.decoder.decode(chunk, { stream: true }).replace(/\r\n?/g, "\n");
    const batch: SpeechEventBatch = { audio: [], done: false };
    let end: number;
    while ((end = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) continue;
      const event = JSON.parse(data) as { type?: unknown; audio?: unknown };
      if (event.type === "speech.audio.delta" && typeof event.audio === "string") batch.audio.push(fromBase64(event.audio));
      if (event.type === "speech.audio.done") batch.done = true;
    }
    return batch;
  }
}
