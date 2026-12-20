"use client";

import { useRef, useState } from "react";

import { transcribe, type Transcript } from "@/lib/client";
import { transcriptionProblems } from "@/lib/constraints";
import { formatMs, formatRtf } from "@/lib/format";
import { anyLanguages, defaultTranscriber, type Model, type ServerLimits } from "@/lib/models";

import { ClipInput, type Clip } from "./ClipInput";
import { afterLoading, LoadingMetric, Metric, PhaseLabel, StartingNotice, TimingNote, type Phase } from "./parts";
import { LanguageSelect, ModelOption } from "./pickers";

interface Run {
  model: string;
  phase: Phase | { kind: "skipped"; reasons: string[] };
  result?: Transcript;
  error?: string;
  /** The audio length used for the real-time factor. */
  durationS: number | null;
  language: string | null;
  /** The model was not in memory when the request went out. */
  cold: boolean;
}

export function TranscriptCard({ run }: { run: Run }) {
  const { phase, result } = run;
  const duration = result?.durationS ?? run.durationS;
  const took = afterLoading(result?.elapsedMs, result?.loadMs);
  const rtf = took !== null && duration ? took / 1000 / duration : null;
  return (
    <article className="result" data-state={phase.kind} data-testid={`transcript-${run.model}`} aria-label={`Transcript from ${run.model}`}>
      <div className="result-head">
        <h3 className="result-title">{run.model}</h3>
        {phase.kind === "skipped" ? <span className="state">Not sent</span> : <PhaseLabel phase={phase} />}
      </div>
      {phase.kind === "skipped" && <p className="notice">{phase.reasons.join(" ")}</p>}
      {phase.kind !== "skipped" && <StartingNotice phase={phase} />}
      {phase.kind === "running" && <div className="progress" aria-hidden />}
      {phase.kind === "failed" && (
        <p className="notice error" role="alert">
          {phase.message}
        </p>
      )}
      {result && (
        <>
          <p className="transcript" lang={result.language ?? run.language ?? undefined} data-testid="transcript-text">
            {result.text.trim() || <span className="placeholder">No speech was recognised.</span>}
          </p>
          <dl className="metrics">
            <LoadingMetric loadMs={result.loadMs} />
            <Metric
              label="Took"
              value={formatMs(took)}
              title="From sending the request, or from the model being loaded for it, to the full transcript, through the Lab's proxy"
            />
            <Metric label="Audio" value={duration ? `${duration.toFixed(1)} s` : "—"} />
            <Metric label="Real-time factor" value={formatRtf(rtf)} title="Time taken ÷ audio length; below 1 is faster than real time" />
            <Metric label="Language" value={result.language ?? run.language ?? "—"} />
            {result.waitedS > 0 && <Metric label="Waited to load" value={`${result.waitedS} s`} />}
          </dl>
          <TimingNote cold={run.cold} loadMs={result.loadMs} />
        </>
      )}
    </article>
  );
}

export function SpeechToText({ models, limits }: { models: Model[]; limits: ServerLimits }) {
  const stt = models.filter((m) => m.tasks.includes("stt"));
  const [clip, setClip] = useState<Clip | null>(null);
  const [language, setLanguage] = useState("");
  const [selected, setSelected] = useState<string[]>(() => {
    const first = defaultTranscriber(stt);
    return first ? [first.id] : [];
  });
  const [runs, setRuns] = useState<Run[]>([]);
  const [running, setRunning] = useState(false);
  const abort = useRef<AbortController | null>(null);

  const chosen = stt.filter((m) => selected.includes(m.id) && m.available);
  const languages = anyLanguages(chosen.length ? chosen : stt.filter((m) => m.available));
  const clipFacts = clip ? { durationS: clip.durationS, sizeBytes: clip.sizeBytes } : null;
  const ready = chosen.filter((m) => transcriptionProblems(m, language || null, clipFacts, limits).length === 0);

  function update(model: string, change: Partial<Run>) {
    setRuns((rs) => rs.map((r) => (r.model === model ? { ...r, ...change } : r)));
  }

  async function run() {
    if (!clip || running) return;
    const controller = new AbortController();
    abort.current = controller;
    setRunning(true);
    const lang = language || null;
    const plan: Run[] = chosen.map((m) => {
      const reasons = transcriptionProblems(m, lang, clipFacts, limits);
      return {
        model: m.id,
        phase: reasons.length ? { kind: "skipped", reasons } : { kind: "queued" },
        durationS: clip.durationS,
        language: lang,
        cold: !m.loaded,
      };
    });
    setRuns(plan);
    // One after another, so the models' timings are not competing for the same machine.
    for (const r of plan) {
      if (r.phase.kind === "skipped" || controller.signal.aborted) continue;
      try {
        const result = await transcribe(
          { model: r.model, audio: clip.blob, filename: clip.name, language: lang },
          {
            signal: controller.signal,
            onWaiting: (w) => update(r.model, { phase: { kind: "waiting", attempt: w.attempt, retryAt: w.retryAt, message: w.message } }),
            onSending: () => update(r.model, { phase: { kind: "running", since: Date.now(), label: r.cold ? "Loading the model" : "Transcribing" } }),
          },
        );
        update(r.model, { phase: { kind: "done", label: "Done" }, result });
      } catch (e) {
        if (controller.signal.aborted) {
          update(r.model, { phase: { kind: "failed", message: "Stopped." } });
          break;
        }
        update(r.model, { phase: { kind: "failed", message: (e as Error).message } });
      }
    }
    setRunning(false);
  }

  return (
    <div
      className="bench"
      onKeyDown={(e) => {
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void run();
      }}
    >
      <div className="controls">
        <div className="control-group">
          <span className="field-label">Audio</span>
          <ClipInput clip={clip} onClip={setClip} />
        </div>
        <LanguageSelect
          id="stt-language"
          label="Language"
          languages={languages}
          value={language}
          onChange={setLanguage}
          detect
          hint="Some models cannot detect the language and need it named."
        />
        <fieldset className="control-group" style={{ border: 0, padding: 0, margin: 0 }}>
          <legend className="field-label" style={{ marginBottom: 8 }}>
            Models
          </legend>
          <div className="options">
            {stt.map((m) => (
              <ModelOption
                key={m.id}
                model={m}
                checked={selected.includes(m.id)}
                onChange={(on) => setSelected((s) => (on ? [...s, m.id] : s.filter((id) => id !== m.id)))}
                problems={transcriptionProblems(m, language || null, clipFacts, limits)}
              />
            ))}
          </div>
        </fieldset>
        <div className="run-row">
          <button type="button" className="button primary" disabled={!clip || ready.length === 0 || running} onClick={() => void run()}>
            Transcribe <kbd aria-hidden>⌘↵</kbd>
          </button>
          {running && (
            <button type="button" className="button" onClick={() => abort.current?.abort()}>
              Stop
            </button>
          )}
          <span className="hint">
            {!clip ? "Add audio first." : ready.length === 0 ? "No selected model can take this clip." : "Models run one after another."}
          </span>
        </div>
      </div>
      <section aria-label="Transcripts" aria-live="polite">
        {runs.length === 0 ? (
          <div className="results-empty">
            <h3>Transcripts appear here, side by side</h3>
            <p>Each shows how long it took and its real-time factor. A model that is not loaded yet starts on first use; the Lab waits for it.</p>
          </div>
        ) : (
          <div className="results">
            {runs.map((r) => (
              <TranscriptCard key={r.model} run={r} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
