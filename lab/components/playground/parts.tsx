"use client";

import { useEffect, useState } from "react";

import { peaks } from "@/lib/audio";
import { formatMs } from "@/lib/format";

/** Re-renders every `ms` while `active`, for live clocks. */
export function useNow(active: boolean, ms = 250): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(timer);
  }, [active, ms]);
  return now;
}

export function Waveform({ samples, bars = 96, label }: { samples: Float32Array | null; bars?: number; label: string }) {
  const values = samples && samples.length > 0 ? peaks(samples, bars) : [];
  const max = Math.max(0.05, ...values);
  const width = bars * 4;
  return (
    <svg className="waveform" viewBox={`0 0 ${width} 48`} preserveAspectRatio="none" role="img" aria-label={label}>
      {Array.from({ length: bars }, (_, i) => {
        const v = values[i];
        const h = v === undefined ? 2 : Math.max(2, (v / max) * 44);
        return <rect key={i} x={i * 4} y={24 - h / 2} width={2.5} height={h} rx={1} className={v === undefined ? "pending" : undefined} />;
      })}
    </svg>
  );
}

export type Phase =
  | { kind: "queued" }
  | { kind: "waiting"; attempt: number; retryAt: number; message: string }
  | { kind: "running"; since: number; label: string }
  | { kind: "done"; label: string }
  | { kind: "failed"; message: string };

/** A one-line state for a result: queued, starting (with countdown), working, done, failed. */
export function PhaseLabel({ phase }: { phase: Phase }) {
  const now = useNow(phase.kind === "waiting" || phase.kind === "running");
  switch (phase.kind) {
    case "queued":
      return <span className="state">Queued</span>;
    case "waiting": {
      const left = Math.max(0, Math.ceil((phase.retryAt - now) / 1000));
      return (
        <span className="state" data-kind="waiting" role="status">
          Model starting · retry in {left} s
        </span>
      );
    }
    case "running":
      return (
        <span className="state num" role="status">
          {phase.label} {((now - phase.since) / 1000).toFixed(1)} s
        </span>
      );
    case "done":
      return (
        <span className="state" data-kind="done">
          {phase.label}
        </span>
      );
    case "failed":
      return (
        <span className="state" data-kind="failed">
          Refused
        </span>
      );
  }
}

/** The explanation under a result while its model loads. */
export function StartingNotice({ phase }: { phase: Phase }) {
  if (phase.kind !== "waiting") return null;
  return (
    <p className="notice" data-testid="starting">
      The model is loading into memory{phase.attempt > 1 ? ` (still, after ${phase.attempt} tries)` : ""}. This can take up to a
      minute on first use, and may unload another model to stay within the memory budget. The server said: “{phase.message}”
    </p>
  );
}

export function Metric({ label, value, title }: { label: string; value: string; title?: string }) {
  return (
    <div title={title}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

/**
 * `ms` less the time the server reported spending on loading the model, so a time measured from
 * sending the request counts only the work once the model was ready.
 */
export function afterLoading(ms: number | null | undefined, loadMs: number | null | undefined): number | null {
  if (ms === null || ms === undefined) return null;
  return Math.max(0, ms - (loadMs ?? 0));
}

/** How long loading the model took, when this request loaded it. */
export function LoadingMetric({ loadMs }: { loadMs: number | null | undefined }) {
  if (!loadMs) return null;
  return <Metric label="Loading model" value={formatMs(loadMs)} title="Time the server spent loading the model for this request, as it reported it" />;
}

/** What the times above include, when loading the model was part of the request. */
export function TimingNote({ cold, loadMs }: { cold: boolean; loadMs: number | null | undefined }) {
  if (loadMs) {
    return (
      <p className="footnote" data-testid="timing-note">
        The model was loaded for this request, which took {formatMs(loadMs)}; the other times start once it was ready.
      </p>
    );
  }
  // A server that does not report loading: say what the times may include.
  if (loadMs === null && cold) {
    return <p className="footnote">The model was not in memory when this was sent, so these times include loading it.</p>;
  }
  return null;
}
