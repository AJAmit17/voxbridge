// Forwards the Lab's own API calls to VoxBridge, so the Rust server needs no cross-origin
// configuration. Bodies pass through as streams in both directions: an upload is not buffered
// here, and speech reaches the browser chunk by chunk as the model produces it. When the
// browser goes away, the upstream request is aborted, which stops the generation.
//
// Only the Lab's pages may use it (lib/guard.ts), only for the routes they call, and only
// toward the server named in VOXBRIDGE_URL. The browser's cookies, credentials and origin are
// never passed on, and an upstream redirect is not followed.

import { checkForward } from "@/lib/guard";
import { voxbridgeUrl } from "@/lib/upstream";

export const dynamic = "force-dynamic";

const REQUEST_HEADERS = ["content-type", "accept", "content-length"];
// The voxbridge- ones: how long the model took to load, and what raw `pcm` speech is.
const RESPONSE_HEADERS = [
  "content-type",
  "retry-after",
  "content-disposition",
  "voxbridge-load-ms",
  "voxbridge-sample-rate",
  "voxbridge-channels",
];

function error(status: number, message: string, code: string): Response {
  return Response.json({ error: { message, type: "lab_proxy_error", param: null, code } }, { status });
}

async function forward(request: Request, { params }: { params: Promise<{ path: string[] }> }): Promise<Response> {
  const path = (await params).path.join("/");
  const verdict = checkForward(
    {
      method: request.method,
      path,
      host: request.headers.get("host"),
      origin: request.headers.get("origin"),
      secFetchSite: request.headers.get("sec-fetch-site"),
    },
    { port: process.env.PORT, allowedOrigin: process.env.LAB_ALLOWED_ORIGIN },
  );
  if (!verdict.ok) {
    return error(verdict.status, verdict.message, verdict.status === 404 ? "lab_not_forwarded" : "lab_forbidden");
  }

  const base = voxbridgeUrl();
  const target = `${base}/${path}${new URL(request.url).search}`;
  const headers = new Headers();
  for (const name of REQUEST_HEADERS) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const hasBody = request.method === "POST";

  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: request.method,
      headers,
      body: hasBody ? request.body : undefined,
      // Required by fetch to send a streamed body.
      ...(hasBody ? { duplex: "half" } : {}),
      signal: request.signal,
      cache: "no-store",
      redirect: "manual",
    } as RequestInit);
  } catch (e) {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    const cause = (e as { cause?: { code?: string } }).cause?.code ?? (e as Error).message;
    return error(502, `VoxBridge is not reachable at ${base} (${cause}). Start it, or set VOXBRIDGE_URL.`, "lab_upstream_unreachable");
  }
  if (upstream.status >= 300 && upstream.status < 400) {
    await upstream.body?.cancel();
    return error(502, `VoxBridge at ${base} answered with a redirect, which the Lab does not follow.`, "lab_upstream_redirect");
  }

  const out = new Headers({ "cache-control": "no-store, no-transform", "x-accel-buffering": "no" });
  for (const name of RESPONSE_HEADERS) {
    const value = upstream.headers.get(name);
    if (value) out.set(name, value);
  }
  return new Response(upstream.body, { status: upstream.status, statusText: upstream.statusText, headers: out });
}

// Every method lands here so that anything but the Lab's own routes is refused the same way.
export { forward as DELETE, forward as GET, forward as HEAD, forward as OPTIONS, forward as PATCH, forward as POST, forward as PUT };
