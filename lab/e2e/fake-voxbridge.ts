// A small stand-in for VoxBridge, so the Lab's end-to-end tests run anywhere in seconds with no
// model. It answers the public API with the real server's shapes and messages:
//
//   - the listing has the real models, with indic-conformer-600m unavailable as when the
//     server runs without `--experimental indic-conformer-600m`; the voice listing ends with one
//     stored voice;
//   - whisper-large-v3-turbo answers its first two transcriptions with 503 and `Retry-After: 1`,
//     as a model still loading does;
//   - speech streams 24 kHz 16-bit PCM in 100 ms pieces, 80 ms apart, so streaming is visible, as
//     raw bytes or as server-sent events; maya2-native is not loaded at first, and its first
//     request is held 600 ms and answered with `voxbridge-load-ms: 600`, as a cold load is;
//   - text containing "[cut]" is cut off halfway: the event stream ends without its done event;
//   - indic-parler-tts (opted in) takes `instructions`; the last ones received are in /__requests;
//   - a transcription of `round-trip.wav` returns the text last spoken (whisper-tiny verbatim,
//     whisper-large-v3-turbo without its last word), so a round trip has something to compare.
//
// POST /__reset restores the starting state; GET /__requests counts the API requests since. Run: node e2e/fake-voxbridge.ts [port]

import { createServer, type IncomingMessage, type ServerResponse } from "node:http";

const port = Number(process.argv[2] ?? process.env.FAKE_PORT ?? 8765);

const WHISPER_LANGUAGES = ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "hi", "ta", "kn", "te", "ml", "mr", "bn", "gu", "pa", "ur"];

function models() {
  return [
    {
      id: "whisper-tiny",
      object: "model",
      repository: "ggerganov/whisper.cpp",
      revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
      tasks: ["stt"],
      languages: WHISPER_LANGUAGES,
      capabilities: { language_detection: "native", segment_timestamps: "native" },
      license: { code: "MIT", weights: "MIT", gated: false },
      class: "default",
      limits: ["Language detection listens to the first 30 seconds only."],
      voices: [],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "whisper.cpp", quantization: "f16", measured: { footprint_mb: 194 } }],
      max_audio_seconds: 1800,
      requires_language: false,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("whisper-tiny"),
    },
    {
      id: "whisper-large-v3-turbo",
      object: "model",
      repository: "ggerganov/whisper.cpp",
      revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
      tasks: ["stt"],
      languages: WHISPER_LANGUAGES,
      capabilities: { language_detection: "native", segment_timestamps: "native" },
      license: { code: "MIT", weights: "MIT", gated: false },
      class: "default",
      limits: ["Language detection listens to the first 30 seconds only."],
      voices: [],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "whisper.cpp", quantization: "f16", measured: { footprint_mb: 1765 } }],
      max_audio_seconds: 1800,
      requires_language: false,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("whisper-large-v3-turbo"),
    },
    {
      id: "indic-conformer-600m",
      object: "model",
      repository: "ai4bharat/indic-conformer-600m-multilingual",
      revision: "2a77d305038dfc502fd9464e7d028b90381976cb",
      tasks: ["stt"],
      languages: ["as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"],
      capabilities: { long_audio: "runtime", segment_timestamps: "runtime", turn_detection: "runtime" },
      license: { code: "MIT", weights: "MIT", gated: true },
      class: "experimental",
      limits: [
        "Needs `language` on every request: the model does not detect the language, and a request without one is refused.",
        "The model takes at most 30 seconds at once; past about a minute its transcripts collapse. VoxBridge cuts longer uploads (up to the server's 30 minutes) at pauses that Silero VAD finds.",
      ],
      voices: [],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "onnxruntime", quantization: "f32", measured: { footprint_mb: 2359, real_time_factor: 0.016 } }],
      max_audio_seconds: 30,
      requires_language: true,
      available: false,
      unavailable_reason: "`indic-conformer-600m` is experimental; start the server with `--experimental indic-conformer-600m` to use it",
      loaded: false,
    },
    {
      id: "maya2-native",
      object: "model",
      repository: "maya-research/maya2-native",
      revision: "87a83efdd6551e038246b6b37836a6264713eec3",
      tasks: ["tts"],
      languages: ["as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"],
      capabilities: { streaming: "native", voice_cloning: "native" },
      license: { code: "Apache-2.0", weights: "Apache-2.0", gated: false },
      class: "default",
      limits: ["Speed is fixed at 1.0.", "Without `language`, text is read as English (`en`)."],
      voices: ["Ahana", "Vaidehi", "Kayal", "Nakul"],
      requires: [
        { name: "codec", repository: "kyutai/moshiko-pytorch-bf16", revision: "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289", license: "CC-BY-4.0" },
        { name: "speaker_encoder", repository: "aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX", revision: "e749e6e08557f4a3ceb6ce3bf6f0b79efe592a77", license: "Apache-2.0" },
      ],
      backends: [
        { platform: "macos-arm64", runtime: "worker", quantization: "bf16", measured: { footprint_mb: 5950, real_time_factor: 0.9, time_to_first_audio_ms: 360 } },
      ],
      max_audio_seconds: null,
      requires_language: false,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("maya2-native"),
    },
    {
      id: "indic-parler-tts",
      object: "model",
      repository: "ai4bharat/indic-parler-tts",
      revision: "660bc53c64ae83150613264111708a0465211237",
      tasks: ["tts"],
      languages: ["bn", "en", "hi", "kn", "ta", "te"],
      capabilities: { instructions: "native" },
      license: { code: "Apache-2.0", weights: "Apache-2.0", gated: true },
      class: "experimental",
      limits: ["`instructions` up to 1000 characters."],
      voices: ["Rohit", "Divya"],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "worker", quantization: "f32", measured: { footprint_mb: 7630, real_time_factor: 1.9 } }],
      max_audio_seconds: null,
      requires_language: false,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("indic-parler-tts"),
    },
  ];
}

interface State {
  loaded: Set<string>;
  /** 503s each model still has to give before it is "loaded". */
  starting: Map<string, number>;
  lastSpoken: string;
  /** API requests received, so tests can tell that a refused request never arrived. */
  requests: number;
  /** The `instructions` of the last speech request, or null when it had none. */
  lastInstructions: string | null;
}

let state: State = fresh();

function fresh(): State {
  return {
    loaded: new Set(["whisper-tiny", "indic-parler-tts"]),
    starting: new Map([["whisper-large-v3-turbo", 2]]),
    lastSpoken: "",
    requests: 0,
    lastInstructions: null,
  };
}

function json(res: ServerResponse, status: number, body: unknown, headers: Record<string, string> = {}) {
  res.writeHead(status, { "content-type": "application/json", ...headers });
  res.end(JSON.stringify(body));
}

function fail(res: ServerResponse, status: number, message: string, param: string | null = null, headers: Record<string, string> = {}) {
  json(res, status, { error: { message, type: status >= 500 ? "server_error" : "invalid_request_error", param, code: null } }, headers);
}

async function body(req: IncomingMessage): Promise<Buffer> {
  const parts: Buffer[] = [];
  for await (const part of req) parts.push(part as Buffer);
  return Buffer.concat(parts);
}

/** Seconds of audio in a PCM WAV, or null if it is not one. */
function wavSeconds(bytes: Buffer): number | null {
  if (bytes.length < 44 || bytes.toString("ascii", 0, 4) !== "RIFF" || bytes.toString("ascii", 8, 12) !== "WAVE") return null;
  let offset = 12;
  let byteRate = 0;
  while (offset + 8 <= bytes.length) {
    const id = bytes.toString("ascii", offset, offset + 4);
    const size = bytes.readUInt32LE(offset + 4);
    if (id === "fmt ") byteRate = bytes.readUInt32LE(offset + 16);
    if (id === "data") return byteRate ? Math.min(size, bytes.length - offset - 8) / byteRate : null;
    offset += 8 + size + (size % 2);
  }
  return null;
}

/** A 503 while `model` is "starting"; true if one was sent. */
function stillStarting(res: ServerResponse, model: string): boolean {
  const left = state.starting.get(model) ?? 0;
  if (left > 0) {
    state.starting.set(model, left - 1);
    fail(res, 503, "the model is still starting; try again shortly", null, { "retry-after": "1" });
    return true;
  }
  return false;
}

/**
 * Milliseconds this request waits for `model` to load: none once it is loaded; the tail of the
 * start for the request that sees a slow start finish; a 600 ms load for any other cold model.
 */
async function load(model: string): Promise<number> {
  if (state.loaded.has(model)) return 0;
  state.loaded.add(model);
  if (state.starting.has(model)) return 700;
  await new Promise((r) => setTimeout(r, 600));
  return 600;
}

function find(res: ServerResponse, id: unknown, task: "stt" | "tts", doing: string) {
  const model = models().find((m) => m.id === id);
  if (!model) {
    fail(res, 404, `model \`${String(id)}\` does not exist`, "model");
    return null;
  }
  if (!model.tasks.includes(task)) {
    fail(res, 400, `model \`${model.id}\` does not do ${doing}`, "model");
    return null;
  }
  if (!model.available) {
    fail(res, 400, `model \`${model.id}\` is not available: ${model.unavailable_reason}`, "model");
    return null;
  }
  return model;
}

async function transcribe(req: IncomingMessage, res: ServerResponse) {
  const raw = await body(req);
  const form = await new Request("http://fake/", { method: "POST", headers: { "content-type": req.headers["content-type"] ?? "" }, body: new Uint8Array(raw) }).formData();
  const file = form.get("file");
  if (!(file instanceof Blob)) return fail(res, 400, "missing `file`", "file");
  const model = find(res, form.get("model"), "stt", "speech-to-text");
  if (!model) return;
  const language = (form.get("language") as string | null) || null;
  if (language && !model.languages.includes(language)) {
    return fail(res, 400, `model \`${model.id}\` does not list language \`${language}\``, "language");
  }
  const bytes = Buffer.from(await file.arrayBuffer());
  const seconds = wavSeconds(bytes);
  if (seconds === null) return fail(res, 400, "could not decode the audio file", "file");
  if (seconds < 0.1) return fail(res, 400, "audio is shorter than 0.1 seconds", "file");
  if (stillStarting(res, model.id)) return;
  const loadMs = await load(model.id);
  await new Promise((r) => setTimeout(r, 120));
  const name = (file as File).name ?? "";
  let text: string;
  if (name === "round-trip.wav") {
    const words = state.lastSpoken.split(/\s+/);
    text = model.id === "whisper-tiny" ? state.lastSpoken : words.slice(0, -1).join(" ");
  } else {
    text =
      model.id === "whisper-tiny"
        ? " And so my fellow Americans ask not what your country can do for you, ask what you can do for your country."
        : " And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.";
  }
  json(res, 200, { task: "transcribe", language: language ?? "en", duration: seconds, text, segments: [] }, { "voxbridge-load-ms": String(loadMs) });
}

async function speak(req: IncomingMessage, res: ServerResponse) {
  let input: Record<string, unknown>;
  try {
    input = JSON.parse((await body(req)).toString("utf8"));
  } catch {
    return fail(res, 400, "Failed to parse the request body as JSON");
  }
  const model = find(res, input.model, "tts", "text-to-speech");
  if (!model) return;
  const text = typeof input.input === "string" ? input.input : "";
  if (!text.trim()) return fail(res, 400, "`input` is empty", "input");
  const voice = model.voices.find((v) => v.toLowerCase() === String(input.voice).toLowerCase());
  if (!voice) return fail(res, 400, `model \`${model.id}\` has no voice \`${String(input.voice)}\`; GET /v1/audio/voices lists them`, "voice");
  if (typeof input.language === "string" && !model.languages.includes(input.language)) {
    return fail(res, 400, `model \`${model.id}\` does not list language \`${input.language}\``, "language");
  }
  const format = (input.response_format as string | undefined) ?? "mp3";
  if (format !== "pcm" && format !== "wav") return fail(res, 400, "the fake VoxBridge speaks pcm and wav only", "response_format");
  const sse = input.stream_format === "sse";
  if (input.stream_format !== undefined && input.stream_format !== "audio" && !sse) {
    return fail(res, 400, `stream_format \`${String(input.stream_format)}\` is not supported; use audio or sse`, "stream_format");
  }
  const instructions = typeof input.instructions === "string" && input.instructions.trim() ? input.instructions : null;
  if (instructions !== null && !("instructions" in model.capabilities)) {
    return fail(res, 400, `model \`${model.id}\` does not take instructions`, "instructions");
  }
  if (instructions !== null && [...instructions].length > 1000) return fail(res, 400, "`instructions` is longer than 1000 characters", "instructions");
  if (stillStarting(res, model.id)) return;
  const loadMs = await load(model.id);
  state.lastSpoken = text;
  state.lastInstructions = instructions;

  res.writeHead(200, {
    "content-type": sse ? "text/event-stream" : format === "pcm" ? "audio/pcm" : "audio/wav",
    "voxbridge-load-ms": String(loadMs),
    ...(format === "pcm" ? { "voxbridge-sample-rate": "24000", "voxbridge-channels": "1" } : {}),
  });
  const rate = 24_000;
  const pieces = 12;
  const perPiece = rate / 10;
  // Cut off as a failed synthesis is: the stream ends, without its done event.
  const sent = text.includes("[cut]") ? pieces / 2 : pieces;
  let closed = false;
  res.on("close", () => (closed = true));
  for (let p = 0; p < sent && !closed; p++) {
    const chunk = Buffer.alloc(perPiece * 2);
    for (let i = 0; i < perPiece; i++) {
      const t = (p * perPiece + i) / rate;
      const envelope = Math.sin((Math.PI * (p * perPiece + i)) / (pieces * perPiece));
      chunk.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 220 * t) * envelope * 0.4 * 0x7fff), i * 2);
    }
    res.write(sse ? `data: ${JSON.stringify({ type: "speech.audio.delta", audio: chunk.toString("base64") })}\n\n` : chunk);
    await new Promise((r) => setTimeout(r, 80));
  }
  if (sse && sent === pieces) {
    res.write(`data: ${JSON.stringify({ type: "speech.audio.done", usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0 } })}\n\n`);
  }
  res.end();
}

const server = createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://fake");
  const route = `${req.method} ${url.pathname}`;
  if (!url.pathname.startsWith("/__")) state.requests++;
  const handle = async () => {
    switch (route) {
      case "GET /health":
        return json(res, 200, { status: "ok" });
      case "GET /v1/audio/models":
        return json(res, 200, {
          object: "list",
          data: models(),
          server_limits: {
            max_upload_bytes: 25 * 1024 * 1024,
            min_audio_seconds: 0.1,
            max_audio_seconds: 1800,
            max_speech_input_chars: 4096,
            max_speech_body_bytes: 65536,
            max_instructions_chars: 1000,
            max_recording_bytes: 10 * 1024 * 1024,
            min_consent_seconds: 1,
            max_consent_seconds: 60,
            min_voice_sample_seconds: 3,
            max_voice_sample_seconds: 30,
            max_consents: 100,
            max_voices: 100,
            max_voice_name_chars: 256,
            max_voice_transcript_chars: 1000,
          },
        });
      case "GET /v1/audio/voices":
        return json(res, 200, {
          object: "list",
          // Then one stored voice, as the server lists them after the models' own.
          data: [
            ...models().flatMap((m) => m.voices.map((v) => ({ id: v, object: "voice", model: m.id }))),
            { id: "voice_0123456789abcdef0123456789abcdef", object: "audio.voice", name: "Asha", created_at: 1766000000 },
          ],
        });
      case "POST /v1/audio/transcriptions":
        return transcribe(req, res);
      case "POST /v1/audio/speech":
        return speak(req, res);
      case "GET /__requests":
        return json(res, 200, { requests: state.requests, lastInstructions: state.lastInstructions });
      case "POST /__reset":
        state = fresh();
        return json(res, 200, { ok: true });
      default:
        return fail(res, 404, `no route ${route}`);
    }
  };
  handle().catch((e) => {
    console.error(e);
    if (!res.headersSent) fail(res, 500, "internal server error");
  });
});

server.listen(port, "127.0.0.1", () => console.log(`fake VoxBridge on http://127.0.0.1:${port}`));
