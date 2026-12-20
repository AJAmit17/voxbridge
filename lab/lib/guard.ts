// Who may use the Lab's forwarding route. The Lab drives models on the user's machine, so a
// request must come from the Lab's own pages: not from another site open in the same browser
// (cross-site request forgery), and not through a hostname that resolves to this machine only
// to read the answers (DNS rebinding).
//
// By default the Lab answers only on loopback. To expose it deliberately, set
// LAB_ALLOWED_ORIGIN to the origin people will use, e.g. http://lab.example.lan:3000; that host
// and that origin are then the only ones accepted.

/** The routes the Lab uses, by method. Everything else is refused with 404. */
const ROUTES: Record<string, readonly string[]> = {
  GET: ["health", "v1/audio/models", "v1/audio/voices"],
  POST: ["v1/audio/transcriptions", "v1/audio/speech"],
};

const LOOPBACK = new Set(["localhost", "127.0.0.1", "[::1]"]);

export interface Incoming {
  method: string;
  /** The path after /api/vb/, without a leading slash. */
  path: string;
  host: string | null;
  origin: string | null;
  secFetchSite: string | null;
}

export interface Settings {
  /** The port the Lab listens on, when known (Next sets PORT). */
  port: string | undefined;
  /** LAB_ALLOWED_ORIGIN: the one origin accepted besides loopback. */
  allowedOrigin: string | undefined;
}

export type Verdict = { ok: true } | { ok: false; status: 403 | 404; message: string };

function refuse(status: 403 | 404, message: string): Verdict {
  return { ok: false, status, message };
}

/** Splits "name:port" (with IPv6 in brackets) into its parts. */
function splitHost(host: string): { name: string; port: string } {
  const match = /^(\[[^\]]*\]|[^:]*)(?::(\d+))?$/.exec(host.trim().toLowerCase());
  return match ? { name: match[1], port: match[2] ?? "" } : { name: host, port: "" };
}

/** The configured origin, normalised, or null when unset or malformed (which allows nothing extra). */
function configured(settings: Settings): URL | null {
  if (!settings.allowedOrigin) return null;
  try {
    return new URL(settings.allowedOrigin);
  } catch {
    return null;
  }
}

function allowedHost(host: string, settings: Settings): boolean {
  if (configured(settings)?.host === host.toLowerCase()) return true;
  const { name, port } = splitHost(host);
  if (!LOOPBACK.has(name)) return false;
  return settings.port === undefined || port === settings.port;
}

export function checkForward(request: Incoming, settings: Settings): Verdict {
  if (!(ROUTES[request.method] ?? []).includes(request.path)) {
    return refuse(404, `The Lab does not forward ${request.method} /${request.path}.`);
  }
  const host = request.host ?? "";
  if (!allowedHost(host, settings)) {
    return refuse(403, `The Lab does not answer requests for host \`${host}\`. Set LAB_ALLOWED_ORIGIN to expose it on another host.`);
  }
  // A browser always says where a cross-origin request comes from; it must be the Lab itself.
  const origin = request.origin?.toLowerCase() ?? null;
  if (origin !== null && origin !== `http://${host.toLowerCase()}` && origin !== configured(settings)?.origin) {
    return refuse(403, "The Lab only answers its own pages.");
  }
  if (request.secFetchSite !== null && request.secFetchSite !== "same-origin") {
    return refuse(403, "The Lab only answers its own pages.");
  }
  return { ok: true };
}
