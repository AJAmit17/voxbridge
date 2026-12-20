import { describe, expect, it } from "vitest";

import { errorMessage, retryAfterSeconds, sendWithStartRetry, type Waiting } from "./retry";

function reply(status: number, body: unknown = {}, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...headers } });
}

const starting = () => reply(503, { error: { message: "the model is still starting; try again shortly" } }, { "retry-after": "10" });

describe("retryAfterSeconds", () => {
  it("reads seconds and dates", () => {
    expect(retryAfterSeconds("10")).toBe(10);
    expect(retryAfterSeconds(" 3 ")).toBe(3);
    expect(retryAfterSeconds(new Date(20_000).toUTCString(), 10_000)).toBe(10);
    expect(retryAfterSeconds(null)).toBeNull();
    expect(retryAfterSeconds("soon")).toBeNull();
  });
});

describe("sendWithStartRetry", () => {
  it("waits as asked while the model starts, then returns the answer", async () => {
    const replies = [starting(), starting(), reply(200, { text: "ok" })];
    const slept: number[] = [];
    const waits: Waiting[] = [];
    let clock = 0;
    const response = await sendWithStartRetry(async () => replies.shift()!, {
      sleep: async (ms) => {
        slept.push(ms);
        clock += ms;
      },
      now: () => clock,
      onWaiting: (w) => waits.push(w),
    });
    expect(response.status).toBe(200);
    expect(slept).toEqual([10_000, 10_000]);
    expect(waits.map((w) => [w.attempt, w.waitedS, w.retryAt])).toEqual([
      [1, 0, 10_000],
      [2, 10, 20_000],
    ]);
    expect(waits[0].message).toBe("the model is still starting; try again shortly");
  });

  it("does not retry a 503 without Retry-After", async () => {
    const noRoom = reply(503, { error: { message: "no room for the model" } });
    let calls = 0;
    const response = await sendWithStartRetry(async () => (calls++, noRoom), { sleep: async () => {} });
    expect(calls).toBe(1);
    expect(await errorMessage(response)).toBe("no room for the model");
  });

  it("does not retry other errors", async () => {
    let calls = 0;
    const response = await sendWithStartRetry(async () => (calls++, reply(400, { error: { message: "bad" } })), { sleep: async () => {} });
    expect(calls).toBe(1);
    expect(response.status).toBe(400);
  });

  it("gives up once waiting would pass the limit", async () => {
    let calls = 0;
    const response = await sendWithStartRetry(async () => (calls++, starting()), { sleep: async () => {}, maxWaitS: 25 });
    expect(calls).toBe(3);
    expect(response.status).toBe(503);
  });

  it("stops waiting when aborted", async () => {
    const controller = new AbortController();
    const pending = sendWithStartRetry(async () => starting(), { signal: controller.signal });
    setTimeout(() => controller.abort(new Error("stopped")), 10);
    await expect(pending).rejects.toThrow("stopped");
  });
});

describe("errorMessage", () => {
  it("prefers the OpenAI-shaped message, then the text", async () => {
    expect(await errorMessage(reply(400, { error: { message: "nope" } }))).toBe("nope");
    expect(await errorMessage(new Response("plain words", { status: 502 }))).toBe("plain words");
    expect(await errorMessage(new Response("", { status: 500, statusText: "Internal Server Error" }))).toBe("500 Internal Server Error");
  });
});
