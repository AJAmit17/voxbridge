// A model that is not in memory yet answers 503 with `Retry-After` while it loads (seconds to a
// minute). That is a normal first use, not a failure: wait as the server asks and send again.
// A 503 without `Retry-After` (no memory for the model, server stopping) is a real refusal.

export interface Waiting {
  /** 1 for the first wait. */
  attempt: number;
  /** The server's own words, e.g. "the model is still starting; try again shortly". */
  message: string;
  /** When the next attempt goes out, in `now()` milliseconds. */
  retryAt: number;
  /** Seconds spent waiting so far, before this wait. */
  waitedS: number;
}

export interface RetryOptions {
  signal?: AbortSignal;
  onWaiting?: (waiting: Waiting) => void;
  /** Give up and hand back the 503 once waiting would pass this. */
  maxWaitS?: number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  now?: () => number;
}

export const DEFAULT_MAX_WAIT_S = 300;

/** Seconds from a `Retry-After` header (delta-seconds or an HTTP date), or null. */
export function retryAfterSeconds(header: string | null, now: number = Date.now()): number | null {
  if (header === null) return null;
  const trimmed = header.trim();
  if (/^\d+$/.test(trimmed)) return Number(trimmed);
  const date = Date.parse(trimmed);
  return Number.isNaN(date) ? null : Math.max(0, Math.ceil((date - now) / 1000));
}

export function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** The message of an OpenAI-shaped error body, or a plain description of the response. */
export async function errorMessage(response: Response): Promise<string> {
  const text = await response.text().catch(() => "");
  try {
    const body = JSON.parse(text) as { error?: { message?: unknown } };
    if (typeof body.error?.message === "string") return body.error.message;
  } catch {
    // Not JSON: fall through to the raw text.
  }
  return text.trim() || `${response.status} ${response.statusText}`.trim();
}

/**
 * Call `send` until it answers anything but a 503 that carries `Retry-After`, waiting as asked
 * between attempts. `send` must build a fresh request each time.
 */
export async function sendWithStartRetry(send: () => Promise<Response>, options: RetryOptions = {}): Promise<Response> {
  const { signal, onWaiting, maxWaitS = DEFAULT_MAX_WAIT_S, sleep = abortableSleep, now = Date.now } = options;
  let waitedS = 0;
  for (let attempt = 1; ; attempt++) {
    const response = await send();
    if (response.status !== 503) return response;
    const seconds = retryAfterSeconds(response.headers.get("retry-after"), now());
    if (seconds === null || waitedS + seconds > maxWaitS) return response;
    const message = await errorMessage(response);
    // Never hammer a server that says 0, and never sit longer than a minute between looks.
    const waitS = Math.min(Math.max(seconds, 1), 60);
    onWaiting?.({ attempt, message, retryAt: now() + waitS * 1000, waitedS });
    await sleep(waitS * 1000, signal);
    waitedS += waitS;
  }
}
