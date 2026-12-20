// The Lab against a real VoxBridge. Opt-in: runs only when LAB_REAL_VOXBRIDGE names a running
// server (see playwright.config.ts). Keeps to whisper-tiny for transcription and maya2-native for
// speech, so it fits beside whatever else the machine is running. Screenshots go to LAB_SHOTS.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

import { expect, test, type Page } from "@playwright/test";

const fixtures = path.resolve(import.meta.dirname, "..", "..", "python", "tests", "fixtures");
const jfk = path.join(fixtures, "jfk.wav");
const shots = path.resolve(process.env.LAB_SHOTS ?? "test-results/real");
mkdirSync(shots, { recursive: true });

async function shoot(page: Page, name: string) {
  for (const theme of ["light", "dark"] as const) {
    await page.evaluate((t) => (document.documentElement.dataset.theme = t), theme);
    await page.waitForTimeout(150);
    const file = path.join(shots, `${name}-${theme}.png`);
    await page.screenshot({ path: file, fullPage: true });
    console.log(`screenshot: ${file}`);
  }
}

async function onlyModel(page: Page, panelName: string, keep: string) {
  const panel = page.getByRole("tabpanel", { name: panelName });
  await expect(panel.getByTestId(`option-${keep}`)).toBeVisible();
  for (const box of await panel.locator('[data-testid^="option-"] input:not([disabled])').all()) {
    const id = (await box.locator("xpath=ancestor::label").getAttribute("data-testid"))!.replace("option-", "");
    if ((id === keep) !== (await box.isChecked())) await box.setChecked(id === keep);
  }
  return panel;
}

test.describe.configure({ mode: "serial" });

test("Models screen lists the real registry", async ({ page }) => {
  await page.goto("/models");
  await expect(page.getByTestId("model-whisper-tiny")).toBeVisible();
  await expect(page.getByTestId("model-maya2-native")).toBeVisible();
  const lines = await page.locator(".sheet-head").allInnerTexts();
  console.log("models:\n" + lines.map((l) => "  " + l.replace(/\s+/g, " ")).join("\n"));
  // Measured numbers and pinned weights come from the server's listing.
  const maya = page.getByTestId("model-maya2-native");
  await expect(maya.getByTestId("weights")).toContainText("maya-research/maya2-native");
  console.log(`maya2-native measured: ${await maya.getByTestId("measured-macos-arm64").innerText()}`);
  await shoot(page, "models");
});

/** hindi.wav five times with a second of silence after each, 45 s: past IndicConformer's 30. */
function longHindi(): string {
  const wav = readFileSync(path.join(fixtures, "hindi.wav"));
  const pcm = wav.subarray(44);
  const once = Buffer.concat([pcm, Buffer.alloc(32_000)]);
  const data = Buffer.concat(Array.from({ length: 5 }, () => once));
  const header = Buffer.from(wav.subarray(0, 44));
  header.writeUInt32LE(36 + data.length, 4);
  header.writeUInt32LE(data.length, 40);
  const file = path.join(shots, "long-hindi.wav");
  writeFileSync(file, Buffer.concat([header, data]));
  return file;
}

test("the listing's long audio and cloning, and a long upload sent to the model the server cuts it for", async ({ page, request }) => {
  const listing = await (await request.get("/api/vb/v1/audio/models")).json();
  const conformer = listing.data.find((m: { id: string }) => m.id === "indic-conformer-600m");
  test.skip(!conformer?.available, "the server was not started with --experimental indic-conformer-600m");
  await page.goto("/models");
  const sheet = page.getByTestId("model-indic-conformer-600m");
  await expect(sheet.getByText("30 min (the server's cap), cut by the server into pieces of up to 30 s")).toBeVisible();
  const maya = page.getByTestId("model-maya2-native");
  await expect(maya.locator(".caps li", { hasText: "Voice cloning" }).locator(".mark")).toHaveAttribute("data-mark", "native");
  await expect(maya.getByText("aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX")).toBeVisible();

  await page.goto("/");
  const panel = await onlyModel(page, "Speech to text", "indic-conformer-600m");
  await page.locator("#stt-language").selectOption("hi");
  await page.getByTestId("file-input").setInputFiles(longHindi());
  await expect(panel.getByText(/45 s ·/)).toBeVisible();
  await expect(panel.getByText(/Takes at most/)).toHaveCount(0);
  await panel.getByRole("button", { name: /Transcribe/ }).click();
  const card = panel.getByTestId("transcript-indic-conformer-600m");
  await expect(card.getByText("Done")).toBeVisible();
  const text = await card.getByTestId("transcript-text").innerText();
  console.log(`indic-conformer-600m on 45 s of Hindi: ${text}`);
  console.log(`  metrics: ${(await card.locator(".metrics").innerText()).replace(/\s+/g, " ")}`);
  expect(text.split("नमस्ते").length - 1).toBe(5);
});

test("upload jfk.wav and record from the microphone, transcribed by whisper-tiny", async ({ page }) => {
  await page.goto("/");
  const panel = await onlyModel(page, "Speech to text", "whisper-tiny");
  await page.getByTestId("file-input").setInputFiles(jfk);
  await panel.getByRole("button", { name: /Transcribe/ }).click();
  const card = panel.getByTestId("transcript-whisper-tiny");
  await expect(card.getByText("Done")).toBeVisible();
  const text = await card.getByTestId("transcript-text").innerText();
  console.log(`whisper-tiny on jfk.wav: ${text}`);
  console.log(`  metrics: ${(await card.locator(".metrics").innerText()).replace(/\s+/g, " ")}`);
  expect(text.toLowerCase()).toContain("country");
  await shoot(page, "playground-stt");

  await panel.getByRole("button", { name: "Record" }).click();
  await page.waitForTimeout(3500);
  await panel.getByRole("button", { name: "Stop recording" }).click();
  await expect(panel.getByText("recording.wav")).toBeVisible();
  await panel.getByRole("button", { name: /Transcribe/ }).click();
  await expect(card.getByText("Done")).toBeVisible();
  console.log(`whisper-tiny on a 3.5 s microphone recording of jfk.wav: ${await card.getByTestId("transcript-text").innerText()}`);
});

test("synthesize a Hindi sentence with maya2-native, streamed and played", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Text to speech" }).click();
  const panel = page.getByRole("tabpanel", { name: "Text to speech" });
  await panel.getByRole("button", { name: "हिन्दी" }).click();
  await panel.getByRole("button", { name: /Synthesize/ }).click();
  const card = panel.getByTestId("speech-maya2-native-Ahana");
  await expect(card).toHaveAttribute("data-playing", "true");
  await expect(card.getByText("Done")).toBeVisible();
  const first = Number(await card.getAttribute("data-first-audio-ms"));
  const total = Number(await card.getAttribute("data-total-ms"));
  const load = await card.getAttribute("data-load-ms");
  console.log(
    `maya2-native · Ahana, Hindi: loading ${load} ms, then first audio ${Math.round(first)} ms, heard after ${Math.round(Number(await card.getAttribute("data-heard-ms")))} ms, total ${Math.round(total)} ms`,
  );
  // The server reports loading: 0 when the model was in memory, never missing.
  expect(load).not.toBeNull();
  console.log(`  metrics: ${(await card.locator(".metrics").innerText()).replace(/\s+/g, " ")}`);
  expect(first).toBeLessThan(total);
  await shoot(page, "playground-tts");
});

test("the delivery control for a model that takes instructions", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Text to speech" }).click();
  const panel = page.getByRole("tabpanel", { name: "Text to speech" });
  // Shown, not sent: loading Indic Parler-TTS beside Maya 2 would not fit the machine's budget.
  await expect(panel.getByLabel("Delivery")).toBeVisible();
  await panel.getByLabel("Delivery").fill("A calm female voice, slow and clear, with very clear audio.");
  await expect(panel.getByText(/Sent as instructions to indic-parler-tts only/)).toBeVisible();
  await shoot(page, "playground-tts-delivery");
});

test("round trip: maya2-native speaks Hindi, whisper-tiny transcribes it", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Round trip" }).click();
  const panel = await onlyModel(page, "Round trip", "whisper-tiny");
  await panel.getByRole("button", { name: "हिन्दी" }).click();
  await panel.getByRole("button", { name: /Run round trip/ }).click();
  const heard = panel.getByTestId("heard-whisper-tiny");
  await expect(heard.getByText("Done")).toBeVisible();
  console.log(`said:  ${await page.locator("#rt-text").inputValue()}`);
  console.log(`heard: ${await heard.getByTestId("diff").innerText()}`);
  console.log(`  metrics: ${(await heard.locator(".metrics").innerText()).replace(/\s+/g, " ")}`);
  await shoot(page, "playground-roundtrip");
});

test("Benchmark screen", async ({ page }) => {
  await page.goto("/benchmark");
  await expect(page.getByRole("heading", { name: "Benchmark" })).toBeVisible();
  await shoot(page, "benchmark");
});
