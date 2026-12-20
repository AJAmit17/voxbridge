import { describe, expect, it } from "vitest";

import { checkForward, type Incoming } from "./guard";

const local = { port: "3000", allowedOrigin: undefined };
const ok = (overrides: Partial<Incoming> = {}): Incoming => ({
  method: "GET",
  path: "v1/audio/models",
  host: "127.0.0.1:3000",
  origin: null,
  secFetchSite: "same-origin",
  ...overrides,
});

describe("checkForward", () => {
  it("lets the Lab's own requests through", () => {
    expect(checkForward(ok(), local)).toEqual({ ok: true });
    expect(checkForward(ok({ method: "POST", path: "v1/audio/speech", origin: "http://127.0.0.1:3000" }), local)).toEqual({ ok: true });
    expect(checkForward(ok({ host: "localhost:3000", origin: "http://localhost:3000" }), local)).toEqual({ ok: true });
    expect(checkForward(ok({ host: "[::1]:3000", secFetchSite: null }), local)).toEqual({ ok: true });
  });

  it("forwards only the routes the Lab uses, by method", () => {
    for (const [method, path] of [
      ["GET", "v1/audio/speech"],
      ["POST", "v1/audio/models"],
      ["DELETE", "v1/audio/models"],
      ["GET", "v1/realtime"],
      ["GET", "v1/audio/models/../../admin"],
      ["GET", "__reset"],
    ]) {
      expect(checkForward(ok({ method, path }), local)).toMatchObject({ ok: false, status: 404 });
    }
  });

  it("refuses a host that is not loopback with the Lab's port", () => {
    for (const host of ["evil.example:3000", "127.0.0.1.evil.example:3000", "127.0.0.1:8000", "localhost", "", "192.168.1.5:3000"]) {
      expect(checkForward(ok({ host }), local)).toMatchObject({ ok: false, status: 403 });
    }
    expect(checkForward(ok({ host: null }), local)).toMatchObject({ ok: false, status: 403 });
  });

  it("refuses a foreign origin", () => {
    for (const origin of ["http://evil.example", "http://127.0.0.1:8000", "https://127.0.0.1:3000", "null"]) {
      expect(checkForward(ok({ origin }), local)).toMatchObject({ ok: false, status: 403 });
    }
  });

  it("refuses anything but a same-origin fetch when the browser says", () => {
    for (const secFetchSite of ["cross-site", "same-site", "none"]) {
      expect(checkForward(ok({ secFetchSite }), local)).toMatchObject({ ok: false, status: 403 });
    }
  });

  it("accepts one deliberately exposed host and origin", () => {
    const exposed = { port: "3000", allowedOrigin: "http://lab.example.lan:3000/" };
    expect(checkForward(ok({ host: "lab.example.lan:3000", origin: "http://lab.example.lan:3000" }), exposed)).toEqual({ ok: true });
    expect(checkForward(ok({ host: "other.example.lan:3000" }), exposed)).toMatchObject({ status: 403 });
    expect(checkForward(ok({ host: "lab.example.lan:3000", origin: "http://evil.example" }), exposed)).toMatchObject({ status: 403 });
    expect(checkForward(ok({ host: "lab.example.lan:3000" }), { port: "3000", allowedOrigin: "not a url" })).toMatchObject({ status: 403 });
  });
});
