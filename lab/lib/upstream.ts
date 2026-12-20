// Where VoxBridge is. Read at request time, so `next start` picks up the environment it runs in.

export const DEFAULT_VOXBRIDGE_URL = "http://127.0.0.1:8000";

export function voxbridgeUrl(): string {
  return (process.env.VOXBRIDGE_URL ?? DEFAULT_VOXBRIDGE_URL).replace(/\/+$/, "");
}
