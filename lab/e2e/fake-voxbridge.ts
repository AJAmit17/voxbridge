// A small stand-in for VoxBridge, so the Lab's end-to-end tests run anywhere in seconds with no
// model. It answers the public API with the real server's shapes and messages:
//
//   - the listing has the real four models, with indic-conformer-600m unavailable as when the
//     server runs without `--experimental indic-conformer-600m`;
//   - whisper-large-v3-turbo answers its first two transcriptions with 503 and `Retry-After: 1`,
//     as a model still loading does;
//   - speech streams 24 kHz 16-bit PCM in 100 ms pieces, 80 ms apart, so streaming is visible;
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
      tasks: ["stt"],
      languages: WHISPER_LANGUAGES,
      capabilities: { language_detection: "native", segment_timestamps: "native" },
      license: { code: "MIT", weights: "MIT", gated: false },
      class: "default",
      limits: ["Language detection listens to the first 30 seconds only."],
      voices: [],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "whisper.cpp", quantization: "f16" }],
      max_audio_seconds: null,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("whisper-tiny"),
    },
    {
      id: "whisper-large-v3-turbo",
      object: "model",
      tasks: ["stt"],
      languages: WHISPER_LANGUAGES,
      capabilities: { language_detection: "native", segment_timestamps: "native" },
      license: { code: "MIT", weights: "MIT", gated: false },
      class: "default",
      limits: ["Language detection listens to the first 30 seconds only."],
      voices: [],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "whisper.cpp", quantization: "f16" }],
      max_audio_seconds: null,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("whisper-large-v3-turbo"),
    },
    {
      id: "indic-conformer-600m",
      object: "model",
      tasks: ["stt"],
      languages: ["as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"],
      capabilities: {},
      license: { code: "MIT", weights: "MIT", gated: true },
      class: "experimental",
      limits: [
        "Needs `language` on every request: the model does not detect the language, and a request without one is refused.",
        "Audio up to 30 seconds; longer uploads are refused.",
      ],
      voices: [],
      requires: [],
      backends: [{ platform: "macos-arm64", runtime: "onnxruntime", quantization: "f32" }],
      max_audio_seconds: 30,
      available: false,
      unavailable_reason: "`indic-conformer-600m` is experimental; start the server with `--experimental indic-conformer-600m` to use it",
      loaded: false,
    },
    {
      id: "maya2-native",
      object: "model",
      tasks: ["tts"],
      languages: ["as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"],
      capabilities: { streaming: "native" },
      license: { code: "Apache-2.0", weights: "Apache-2.0", gated: false },
      class: "default",
      limits: ["Speed is fixed at 1.0.", "Without `language`, text is read as English (`en`)."],
      voices: ["Ahana", "Vaidehi", "Kayal", "Nakul"],
      requires: [{ name: "codec", repository: "kyutai/moshiko-pytorch-bf16", revision: "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289", license: "CC-BY-4.0" }],
      backends: [{ platform: "macos-arm64", runtime: "worker", quantization: "bf16" }],
      max_audio_seconds: null,
      available: true,
      unavailable_reason: null,
      loaded: state.loaded.has("maya2-native"),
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
}

let state: State = fresh();

function fresh(): State {
  return { loaded: new Set(["whisper-tiny"]), starting: new Map([["whisper-large-v3-turbo", 2]]), lastSpoken: "", requests: 0 };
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
  state.loaded.add(model);
  return false;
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
  json(res, 200, { task: "transcribe", language: language ?? "en", duration: seconds, text, segments: [] });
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
  if (stillStarting(res, model.id)) return;
  state.lastSpoken = text;

  res.writeHead(200, { "content-type": format === "pcm" ? "audio/pcm" : "audio/wav" });
  const rate = 24_000;
  const pieces = 12;
  const perPiece = rate / 10;
  let closed = false;
  res.on("close", () => (closed = true));
  for (let p = 0; p < pieces && !closed; p++) {
    const chunk = Buffer.alloc(perPiece * 2);
    for (let i = 0; i < perPiece; i++) {
      const t = (p * perPiece + i) / rate;
      const envelope = Math.sin((Math.PI * (p * perPiece + i)) / (pieces * perPiece));
      chunk.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 220 * t) * envelope * 0.4 * 0x7fff), i * 2);
    }
    res.write(chunk);
    await new Promise((r) => setTimeout(r, 80));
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
        return json(res, 200, { object: "list", data: models() });
      case "GET /v1/audio/voices":
        return json(res, 200, {
          object: "list",
          data: models().flatMap((m) => m.voices.map((v) => ({ id: v, object: "voice", model: m.id }))),
        });
      case "POST /v1/audio/transcriptions":
        return transcribe(req, res);
      case "POST /v1/audio/speech":
        return speak(req, res);
      case "GET /__requests":
        return json(res, 200, { requests: state.requests });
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
