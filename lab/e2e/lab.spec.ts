// The Lab against the fake VoxBridge in e2e/fake-voxbridge.ts.

import path from "node:path";

import { expect, test } from "@playwright/test";

const fake = `http://127.0.0.1:${process.env.FAKE_PORT ?? 8765}`;
const jfk = path.resolve(import.meta.dirname, "..", "..", "python", "tests", "fixtures", "jfk.wav");

test.beforeEach(async ({ request }) => {
  await request.post(`${fake}/__reset`);
});

test("the Models screen shows the listing, marks, and an unavailable model with its reason", async ({ page }) => {
  await page.goto("/models");
  for (const id of ["whisper-tiny", "whisper-large-v3-turbo", "indic-conformer-600m", "maya2-native"]) {
    await expect(page.getByTestId(`model-${id}`)).toBeVisible();
  }
  const conformer = page.getByTestId("model-indic-conformer-600m");
  await expect(conformer.getByText("Not available here")).toBeVisible();
  await expect(conformer.getByTestId("unavailable-reason")).toContainText("--experimental indic-conformer-600m");
  await expect(conformer.getByText("Experimental", { exact: true })).toBeVisible();
  await expect(conformer.getByText("Gated weights")).toBeVisible();
  await expect(conformer.getByText(/Needs\s+language\s+on every request/)).toBeVisible();

  const maya = page.getByTestId("model-maya2-native");
  await expect(maya.locator(".caps li", { hasText: "Streaming" }).locator(".mark")).toHaveText("Native");
  await expect(maya.getByText("kyutai/moshiko-pytorch-bf16")).toBeVisible();
  await expect(maya.getByText(/CC-BY-4\.0/)).toBeVisible();
  await expect(maya.getByText("Loaded now")).toHaveCount(0);
  await expect(page.getByTestId("model-whisper-tiny").getByText("Loaded now")).toBeVisible();

  // Served by the listing, not read from files: pinned weights, measurements, needs, limits.
  await expect(maya.getByTestId("weights")).toHaveText("maya-research/maya2-native at 87a83efdd6");
  await expect(maya.getByTestId("measured-macos-arm64")).toHaveText("5,950 MB in memory · real-time factor 0.900 · 360 ms to first audio");
  await expect(conformer.getByText("Must be named on every request")).toBeVisible();
  // The server cuts longer audio for it: the server's cap holds, in pieces of the model's limit.
  await expect(conformer.getByText("30 min (the server's cap), cut by the server into pieces of up to 30 s")).toBeVisible();
  await expect(conformer.locator(".caps li", { hasText: "Long audio" }).locator(".mark")).toHaveAttribute("data-mark", "runtime");
  // Cloning is the model's, and needs a pinned speaker encoder besides its codec.
  await expect(maya.locator(".caps li", { hasText: "Voice cloning" }).locator(".mark")).toHaveAttribute("data-mark", "native");
  await expect(maya.getByText("aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX")).toBeVisible();
  await expect(page.getByTestId("model-whisper-tiny").getByText("30 min (the server's cap)")).toBeVisible();
});

test("the Playground transcribes an uploaded file with two models side by side", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("file-input").setInputFiles(jfk);
  await expect(page.getByText("jfk.wav")).toBeVisible();
  await expect(page.getByText(/11 s ·/)).toBeVisible();
  await page.getByRole("tabpanel", { name: "Speech to text" }).getByTestId("option-whisper-large-v3-turbo").locator("input").check();
  await page.getByRole("button", { name: /Transcribe/ }).click();

  const tiny = page.getByTestId("transcript-whisper-tiny");
  const large = page.getByTestId("transcript-whisper-large-v3-turbo");
  await expect(tiny.getByTestId("transcript-text")).toContainText("ask not what your country can do for you");
  await expect(large.getByTestId("transcript-text")).toContainText("ask not what your country can do for you", { timeout: 15_000 });
  for (const card of [tiny, large]) {
    await expect(card.getByText("Real-time factor")).toBeVisible();
    await expect(card.getByText("Took", { exact: true })).toBeVisible();
  }
  // Side by side: the two cards share a row.
  const [a, b] = [await tiny.boundingBox(), await large.boundingBox()];
  expect(Math.abs(a!.y - b!.y)).toBeLessThan(2);
  expect(b!.x).toBeGreaterThan(a!.x + a!.width - 1);
});

test("a model that is still starting is retried and shown as loading, not as an error", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("file-input").setInputFiles(jfk);
  const panel = page.getByRole("tabpanel", { name: "Speech to text" });
  await panel.getByTestId("option-whisper-tiny").locator("input").uncheck();
  await panel.getByTestId("option-whisper-large-v3-turbo").locator("input").check();
  await page.getByRole("button", { name: /Transcribe/ }).click();

  const card = page.getByTestId("transcript-whisper-large-v3-turbo");
  await expect(card.getByText(/Model starting · retry in \d+ s/)).toBeVisible();
  await expect(card.getByTestId("starting")).toContainText("the model is still starting");
  await expect(card.getByRole("alert")).toHaveCount(0);
  await expect(card.getByTestId("transcript-text")).toContainText("my fellow Americans", { timeout: 15_000 });
  await expect(card.getByTestId("starting")).toHaveCount(0);
  await expect(card.getByText("Waited to load")).toBeVisible();
  // The request that found the start finishing reports its share of the loading apart.
  await expect(card.getByText("Loading model")).toBeVisible();
  await expect(card.getByTestId("timing-note")).toContainText("which took 700 ms");
});

test("recording from the microphone, then transcribing it", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Record" }).click();
  await expect(page.getByText("Recording", { exact: true })).toBeVisible();
  await page.waitForTimeout(2500);
  await page.getByRole("button", { name: "Stop recording" }).click();
  await expect(page.getByText("recording.wav")).toBeVisible();
  await page.getByRole("button", { name: /Transcribe/ }).click();
  // The fake answers only for a WAV it can measure, so this also checks the upload's format.
  await expect(page.getByTestId("transcript-whisper-tiny").getByTestId("transcript-text")).toContainText("my fellow Americans");
  const audio = page.getByTestId("transcript-whisper-tiny").locator("dd").nth(1);
  await expect(audio).toHaveText(/^[2-3]\.\d s$/);
});

test("the server's refusal is shown in its own words", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("file-input").setInputFiles({ name: "notes.wav", mimeType: "audio/wav", buffer: Buffer.from("not audio at all") });
  await expect(page.getByText("length unknown")).toBeVisible();
  await page.getByRole("button", { name: /Transcribe/ }).click();
  await expect(page.getByTestId("transcript-whisper-tiny").getByRole("alert")).toHaveText("could not decode the audio file");
});

test("text to speech streams, plays, and reports time to first audio", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Text to speech" }).click();
  await page.getByRole("button", { name: "ಕನ್ನಡ" }).click();
  await expect(page.locator("#tts-text")).toHaveValue(/ಬೆಂಗಳೂರಿನಲ್ಲಿ/);
  await expect(page.locator("#tts-language")).toHaveValue("kn");
  await page.getByRole("button", { name: /Synthesize/ }).click();

  const card = page.getByTestId("speech-maya2-native-Ahana");
  await expect(card).toHaveAttribute("data-playing", "true");
  await expect(card.getByText("Done")).toBeVisible();
  await expect(card.getByText("First audio")).toBeVisible();
  // Streamed through the Lab's proxy: the first audio arrived well before the last.
  const first = Number(await card.getAttribute("data-first-audio-ms"));
  const total = Number(await card.getAttribute("data-total-ms"));
  expect(total).toBeGreaterThan(800);
  expect(first).toBeLessThan(total / 3);
  await expect(card.getByText("1.2 s")).toBeVisible();
  // The model was not loaded: loading is timed apart from the speech, as the server reported it.
  await expect(card).toHaveAttribute("data-load-ms", "600");
  await expect(card.getByText("Loading model")).toBeVisible();
  await expect(card.getByTestId("timing-note")).toContainText("loaded for this request, which took 600 ms");
  await expect(card.getByRole("link", { name: "WAV" })).toBeVisible();
  await expect(card).toHaveAttribute("data-playing", "false", { timeout: 5_000 });
  await card.getByRole("button", { name: "Play" }).click();
  await expect(card).toHaveAttribute("data-playing", "true");
});

test("speech whose audio output has stopped is not shown as playing or heard", async ({ page }) => {
  // An output device that renders nothing, as when another app holds it: the context says it is
  // running, but its clock stands still and queued audio never starts or ends.
  await page.addInitScript(() => {
    Object.defineProperty(BaseAudioContext.prototype, "currentTime", { get: () => 0.005 });
    AudioBufferSourceNode.prototype.start = () => {};
  });
  await page.goto("/");
  await page.getByRole("tab", { name: "Text to speech" }).click();
  await page.getByRole("button", { name: /Synthesize/ }).click();
  const card = page.getByTestId("speech-maya2-native-Ahana");
  await expect(card.getByText("Done")).toBeVisible();
  await expect(card).toHaveAttribute("data-output", "stalled");
  await expect(card).toHaveAttribute("data-playing", "false");
  await expect(card.getByTestId("output-stalled")).toContainText("audio output has stopped");
  await expect(card.getByText("Heard after")).toHaveCount(0);
  await expect(card).not.toHaveAttribute("data-heard-ms");
  await expect(card.getByRole("button", { name: "Play" })).toBeVisible();
});

test("speech cut off by the server is shown as cut off, keeping what arrived", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Text to speech" }).click();
  await page.locator("#tts-text").fill("This sentence is [cut] off halfway.");
  await page.locator("#tts-language").selectOption("en");
  await page.getByRole("button", { name: /Synthesize/ }).click();
  const card = page.getByTestId("speech-maya2-native-Ahana");
  await expect(card.getByRole("alert")).toHaveText("The server ended the stream before the speech was finished; what arrived is kept.");
  await expect(card.getByText("0.6 s")).toBeVisible();
});

test("a delivery description goes to the model that takes one, and only to it", async ({ page, request }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Text to speech" }).click();
  const panel = page.getByRole("tabpanel", { name: "Text to speech" });
  await panel.getByRole("button", { name: "English" }).click();
  await panel.locator("label.chip", { hasText: "Rohit" }).click();
  const delivery = panel.getByLabel("Delivery");
  await expect(panel.getByText(/Sent as instructions to indic-parler-tts only\. 0 of 1000 characters\./)).toBeVisible();
  await delivery.fill("x".repeat(1001));
  await expect(panel.getByText("The delivery description is 1001 characters; the limit is 1000.")).toBeVisible();
  // Maya 2 takes no instructions, so it can still be sent; Indic Parler-TTS cannot.
  await expect(panel.getByText("1 to synthesize, one after another.")).toBeVisible();

  await delivery.fill("A calm voice, slow and clear, with very clear audio.");
  await panel.getByRole("button", { name: /Synthesize/ }).click();
  await expect(panel.getByTestId("speech-maya2-native-Ahana").getByText("Done")).toBeVisible();
  await expect(panel.getByTestId("speech-indic-parler-tts-Rohit").getByText("Done")).toBeVisible();
  // The fake refuses instructions sent to a model without the capability, so both being done
  // shows Maya 2 got none; the last request, Indic Parler-TTS's, carried them.
  const seen = await (await request.get(`${fake}/__requests`)).json();
  expect(seen.lastInstructions).toBe("A calm voice, slow and clear, with very clear audio.");
});

test("the round trip speaks, transcribes, and lines the transcript up against the text", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Round trip" }).click();
  const panel = page.getByRole("tabpanel", { name: "Round trip" });
  await panel.getByRole("button", { name: "English" }).click();
  await panel.getByTestId("option-whisper-large-v3-turbo").locator("input").check();
  await panel.getByRole("button", { name: /Run round trip/ }).click();

  await expect(panel.getByTestId("speech-maya2-native-Ahana").getByText("Done")).toBeVisible();
  const tiny = panel.getByTestId("heard-whisper-tiny");
  await expect(tiny.getByTestId("diff")).toContainText("the quick brown fox");
  await expect(tiny.getByText("0.0%").first()).toBeVisible();
  const large = panel.getByTestId("heard-whisper-large-v3-turbo");
  await expect(large.getByTestId("diff").locator(".delete")).toHaveText("seven", { timeout: 15_000 });
  await expect(large.getByText("5.6%")).toBeVisible();
});

test("the Benchmark screen shows the sample report and marks small samples", async ({ page }) => {
  await page.goto("/benchmark");
  await expect(page.getByTestId("sample-banner")).toContainText("This is a sample report, not a measured run.");
  await expect(page.getByTestId("provenance")).toContainText("Apple M5, 24 GB");
  await expect(page.getByTestId("provenance")).toContainText("c8e17b9a1f");

  const stt = page.getByTestId("stt-table");
  await expect(stt.locator('tr[data-small="true"]')).toHaveCount(2);
  await expect(stt.locator('tr[data-small="true"]').getByText("Too small to compare")).toHaveCount(2);
  await expect(stt.locator('tr[data-small="false"]').getByText("Too small to compare")).toHaveCount(0);
  await expect(stt.getByText("हिन्दी")).toBeVisible();
  await expect(page.getByTestId("tts-table").locator('tr[data-small="true"]')).toHaveCount(1);
  await expect(page.getByTestId("memory-table")).toContainText("5,950 MB");
  await expect(page.getByText(/at least 200 utterances per language/)).toBeVisible();
});

test("the theme toggle switches to dark and remembers it", async ({ page }) => {
  await page.goto("/models");
  const html = page.locator("html");
  const before = await html.getAttribute("data-theme");
  await page.getByRole("button", { name: /Use the (dark|light) theme/ }).click();
  const after = await html.getAttribute("data-theme");
  expect(after).not.toBe(before);
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", after!);
});
