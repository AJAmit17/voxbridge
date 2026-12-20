import path from "node:path";

import { defineConfig, devices } from "@playwright/test";

// Two runs from one config:
//   npm run test:e2e                        against a fake VoxBridge (e2e/fake-voxbridge.ts), anywhere
//   LAB_REAL_VOXBRIDGE=http://127.0.0.1:8000 npm run test:e2e
//                                           against a real server already running there (e2e/real.spec.ts)
// Both need a production build first (`npm run build`); the Lab is served with `next start`.

const real = process.env.LAB_REAL_VOXBRIDGE;
const fakePort = Number(process.env.FAKE_PORT ?? 8765);
const labPort = Number(process.env.LAB_PORT ?? 3418);
const jfk = path.resolve(import.meta.dirname, "..", "python", "tests", "fixtures", "jfk.wav");

export default defineConfig({
  testDir: "e2e",
  testMatch: real ? "real.spec.ts" : ["lab.spec.ts", "guard.spec.ts"],
  timeout: real ? 600_000 : 30_000,
  expect: { timeout: real ? 300_000 : 10_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${labPort}`,
    trace: "retain-on-failure",
    ...devices["Desktop Chrome"],
    viewport: { width: 1440, height: 900 },
    permissions: ["microphone"],
    launchOptions: {
      args: [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        // The microphone hears this file, so recording is tested with real speech.
        `--use-file-for-fake-audio-capture=${jfk}`,
        "--autoplay-policy=no-user-gesture-required",
        // Play into a stream that only keeps time, never into this machine's output device: a
        // device held by another app or stalled would stop the audio clock, and with it every
        // test that waits for speech to finish playing.
        "--disable-audio-output",
      ],
    },
  },
  webServer: [
    ...(real
      ? []
      : [
          {
            command: `node e2e/fake-voxbridge.ts ${fakePort}`,
            url: `http://127.0.0.1:${fakePort}/health`,
            reuseExistingServer: false,
          },
        ]),
    {
      command: `npx next start --hostname 127.0.0.1 --port ${labPort}`,
      url: `http://127.0.0.1:${labPort}/api/vb/health`,
      reuseExistingServer: false,
      env: {
        VOXBRIDGE_URL: real ?? `http://127.0.0.1:${fakePort}`,
        ...(real ? {} : { LAB_REPORT: path.resolve(import.meta.dirname, "e2e", "fixtures", "sample_report.json") }),
      },
    },
  ],
});
