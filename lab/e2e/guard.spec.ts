// The forwarding route refuses what does not come from the Lab's own pages, before anything
// reaches VoxBridge. Raw HTTP, so the Host header can be set as an attacker's page would make it.

import { request as httpRequest } from "node:http";

import { expect, test } from "@playwright/test";

const fake = `http://127.0.0.1:${process.env.FAKE_PORT ?? 8765}`;
const labPort = Number(process.env.LAB_PORT ?? 3418);

function send(method: string, path: string, headers: Record<string, string>): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const req = httpRequest({ host: "127.0.0.1", port: labPort, method, path, headers }, (res) => {
      let body = "";
      res.on("data", (c) => (body += c));
      res.on("end", () => resolve({ status: res.statusCode ?? 0, body }));
    });
    req.on("error", reject);
    if (method === "POST") req.end(JSON.stringify({ model: "maya2-native", voice: "Ahana", input: "hi", response_format: "pcm" }));
    else req.end();
  });
}

async function upstreamRequests(request: import("@playwright/test").APIRequestContext): Promise<number> {
  return (await (await request.get(`${fake}/__requests`)).json()).requests;
}

const own = `127.0.0.1:${labPort}`;
const speech = "/api/vb/v1/audio/speech";
const json = { "content-type": "application/json" };

test.beforeEach(async ({ request }) => {
  await request.post(`${fake}/__reset`);
});

test("the Lab's own request goes through", async ({ request }) => {
  const res = await send("POST", speech, { ...json, host: own, origin: `http://${own}`, "sec-fetch-site": "same-origin" });
  expect(res.status).toBe(200);
  expect(await upstreamRequests(request)).toBe(1);
});

for (const [name, headers] of [
  ["a foreign Origin", { host: own, origin: "http://evil.example" }],
  ["a foreign Host (DNS rebinding)", { host: `evil.example:${labPort}` }],
  ["Sec-Fetch-Site: cross-site", { host: own, "sec-fetch-site": "cross-site" }],
] as const) {
  test(`${name} is refused with 403 and never reaches VoxBridge`, async ({ request }) => {
    const res = await send("POST", speech, { ...json, ...headers });
    expect(res.status).toBe(403);
    expect(JSON.parse(res.body).error.code).toBe("lab_forbidden");
    expect(await upstreamRequests(request)).toBe(0);
  });
}

test("a path or method outside the allow list is 404 and never reaches VoxBridge", async ({ request }) => {
  for (const [method, path] of [
    ["GET", "/api/vb/__reset"],
    ["POST", "/api/vb/__reset"],
    ["GET", "/api/vb/v1/realtime"],
    ["GET", speech],
    ["DELETE", "/api/vb/v1/audio/models"],
  ]) {
    const res = await send(method, path, { host: own });
    expect(res.status, `${method} ${path}`).toBe(404);
  }
  expect(await upstreamRequests(request)).toBe(0);
});
