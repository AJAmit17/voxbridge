// Forwards the browser's API calls to VoxBridge, so the Rust server needs no cross-origin
// configuration. Bodies pass through as streams in both directions: an upload is not buffered
// here, and speech reaches the browser chunk by chunk as the model produces it. When the
// browser goes away, the upstream request is aborted, which stops the generation.

import { voxbridgeUrl } from "@/lib/upstream";

export const dynamic = "force-dynamic";

// Only the public API; this is not a general proxy.
const ALLOWED = /^(health|v1\/audio\/(models|voices|transcriptions|speech))$/;

const REQUEST_HEADERS = ["content-type", "accept", "content-length"];
const RESPONSE_HEADERS = ["content-type", "retry-after", "content-disposition"];

function error(status: number, message: string, code: string): Response {
  return Response.json({ error: { message, type: "lab_proxy_error", param: null, code } }, { status });
}

async function forward(request: Request, { params }: { params: Promise<{ path: string[] }> }): Promise<Response> {
  const path = (await params).path.join("/");
  if (!ALLOWED.test(path)) return error(404, `The Lab does not forward \`/${path}\`.`, "lab_not_forwarded");

  const base = voxbridgeUrl();
  const target = `${base}/${path}${new URL(request.url).search}`;
  const headers = new Headers();
  for (const name of REQUEST_HEADERS) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const hasBody = request.method !== "GET" && request.method !== "HEAD";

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

  const out = new Headers({ "cache-control": "no-store, no-transform", "x-accel-buffering": "no" });
  for (const name of RESPONSE_HEADERS) {
    const value = upstream.headers.get(name);
    if (value) out.set(name, value);
  }
  return new Response(upstream.body, { status: upstream.status, statusText: upstream.statusText, headers: out });
}

export { forward as GET, forward as POST };
