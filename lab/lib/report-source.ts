// Where the Benchmark screen's report comes from. Server-side only: it reads the disk.
//
//   LAB_REPORT=/path/to/report.json   that file, always
//   otherwise                         the newest report.json under <repo>/bench-runs/,
//                                     then <repo>/python/bench/sample_report.json
//
// <repo> is LAB_REPO_ROOT, or the directory above the Lab.

import { readdir, readFile, stat } from "node:fs/promises";
import path from "node:path";

import { markedAsSample } from "./report";

export interface ReportSource {
  /** Absolute path of the report shown, or null when none was found. */
  path: string | null;
  /** How it was chosen. */
  origin: "configured" | "latest-run" | "sample" | "none";
  /** An illustrative report rather than a real run. */
  isSample: boolean;
  /** The file's JSON, when it was read and parsed. */
  raw?: unknown;
  /** Why it could not be read. */
  error?: string;
  /** Where the Lab looked, for the empty state. */
  searched: string[];
}

export function repoRoot(): string {
  return path.resolve(process.env.LAB_REPO_ROOT ?? path.join(process.cwd(), ".."));
}

async function newestReport(dir: string, depth = 4): Promise<{ file: string; mtime: number } | null> {
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return null;
  }
  let best: { file: string; mtime: number } | null = null;
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    let candidate: { file: string; mtime: number } | null = null;
    if (entry.isDirectory() && depth > 0) {
      candidate = await newestReport(full, depth - 1);
    } else if (entry.isFile() && entry.name === "report.json") {
      candidate = { file: full, mtime: (await stat(full)).mtimeMs };
    }
    if (candidate && (!best || candidate.mtime > best.mtime)) best = candidate;
  }
  return best;
}

async function read(file: string): Promise<{ raw?: unknown; error?: string }> {
  let text: string;
  try {
    text = await readFile(file, "utf8");
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code;
    return { error: code === "ENOENT" ? "The file does not exist." : `The file could not be read (${code ?? String(e)}).` };
  }
  try {
    return { raw: JSON.parse(text) };
  } catch (e) {
    return { error: `The file is not valid JSON: ${(e as Error).message}` };
  }
}

function looksLikeSample(file: string, raw: unknown): boolean {
  return /sample/i.test(path.basename(file)) || markedAsSample(raw);
}

export async function loadReport(): Promise<ReportSource> {
  const configured = process.env.LAB_REPORT;
  if (configured) {
    const file = path.resolve(configured);
    const { raw, error } = await read(file);
    return { path: file, origin: "configured", isSample: looksLikeSample(file, raw), raw, error, searched: [file] };
  }
  const root = repoRoot();
  const runs = path.join(root, "bench-runs");
  const sample = path.join(root, "python", "bench", "sample_report.json");
  const latest = await newestReport(runs);
  if (latest) {
    const { raw, error } = await read(latest.file);
    return { path: latest.file, origin: "latest-run", isSample: markedAsSample(raw), raw, error, searched: [runs] };
  }
  const { raw, error } = await read(sample);
  if (error && raw === undefined && error === "The file does not exist.") {
    return { path: null, origin: "none", isSample: false, searched: [runs, sample] };
  }
  return { path: sample, origin: "sample", isSample: true, raw, error, searched: [runs, sample] };
}
