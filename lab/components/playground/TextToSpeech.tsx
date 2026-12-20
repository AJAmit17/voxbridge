"use client";

import { useMemo, useRef, useState } from "react";

import { concat, encodeWav } from "@/lib/audio";
import { playback } from "@/lib/browser-audio";
import { synthesize, type Speech } from "@/lib/client";
import { instructionProblems, speechProblems, takesInstructions, textProblems } from "@/lib/constraints";
import { formatMs, formatRtf } from "@/lib/format";
import { anyLanguages, defaultSpeaker, type Model, type ServerLimits } from "@/lib/models";
import { SAMPLES } from "@/lib/samples";
import { useObjectUrl } from "@/lib/use-object-url";

import { Download, Play, Stop } from "../icons";
import { afterLoading, LoadingMetric, Metric, PhaseLabel, StartingNotice, TimingNote, useNow, Waveform, type Phase } from "./parts";
import { LanguageSelect } from "./pickers";

export interface SpeechRun {
  key: string;
  model: string;
  voice: string;
  phase: Phase | { kind: "skipped"; reasons: string[] };
  /** Audio so far; grows while streaming. */
  samples: Float32Array | null;
  sampleRate: number;
  result?: Speech;
  /** From sending to the first audio actually playing, when it played live. */
  heardMs?: number;
  /** The model was not in memory when the request went out. */
  cold: boolean;
  /** How long the server spent loading the model for this request, once it has answered. */
  loadMs?: number | null;
}

let runCounter = 0;
export function nextKey(): string {
  runCounter += 1;
  return `run-${runCounter}`;
}

/**
 * Synthesizes one run, playing each piece as it arrives when `live`, and reporting progress
 * through `update`. Resolves with the finished speech, or null if it failed.
 */
export async function speakRun(
  run: SpeechRun,
  args: { input: string; language: string | null; instructions: string | null; live: boolean; signal: AbortSignal },
  update: (change: Partial<SpeechRun>) => void,
): Promise<Speech | null> {
  const chunks: Float32Array[] = [];
  let lastPaint = 0;
  let heard = false;
  try {
    const result = await synthesize(
      { model: run.model, voice: run.voice, language: args.language, input: args.input, instructions: args.instructions },
      {
        signal: args.signal,
        onWaiting: (w) => update({ phase: { kind: "waiting", attempt: w.attempt, retryAt: w.retryAt, message: w.message } }),
        onSending: () => update({ phase: { kind: "running", since: Date.now(), label: run.cold ? "Loading the model" : "Waiting for audio" } }),
        // The server answers once the model is loaded: from here on it is generating.
        onAnswer: (loadMs) => update({ loadMs, phase: { kind: "running", since: Date.now(), label: "Waiting for audio" } }),
        onAudio: (samples, atMs) => {
          chunks.push(samples);
          if (args.live) {
            const delay = playback.play(run.key, samples, run.sampleRate);
            if (!heard) {
              heard = true;
              update({ heardMs: atMs + delay, phase: { kind: "running", since: Date.now() - atMs, label: "Streaming" } });
            }
          }
          // Repaint the growing waveform a few times a second, not on every chunk.
          const now = performance.now();
          if (now - lastPaint > 150) {
            lastPaint = now;
            update({ samples: concat(chunks) });
          }
        },
      },
    );
    update({
      samples: concat(result.samples),
      result,
      phase: result.cutOff ? { kind: "failed", message: result.cutOff } : { kind: "done", label: "Done" },
    });
    return result;
  } catch (e) {
    update({
      samples: chunks.length ? concat(chunks) : null,
      phase: { kind: "failed", message: args.signal.aborted ? "Stopped." : (e as Error).message },
    });
    return null;
  }
}

export function SpeechCard({ run, children }: { run: SpeechRun; children?: React.ReactNode }) {
  const { phase, result } = run;
  const playing = useNow(true, 200) && playback?.isPlaying(run.key);
  // Queued but not moving: the browser's audio output has stopped, and nothing is heard.
  const stalled = playback?.isStalled(run.key) ?? false;
  const finished = phase.kind === "done" || (phase.kind === "failed" && run.samples !== null);
  const audioS = run.samples ? run.samples.length / run.sampleRate : 0;

  const wav = useMemo(
    () => (finished && run.samples ? new Blob([encodeWav(run.samples, run.sampleRate)], { type: "audio/wav" }) : null),
    [finished, run.samples, run.sampleRate],
  );
  const url = useObjectUrl(wav);

  // Times from sending, less any time the server spent loading the model for this request.
  const firstAudioMs = afterLoading(result?.firstAudioMs, result?.loadMs);
  const totalMs = afterLoading(result?.totalMs, result?.loadMs);
  // Not heard until the output's clock has reached it, whatever was scheduled.
  const heardMs = playback?.reached(run.key) === false ? null : afterLoading(run.heardMs, run.loadMs);
  const rtf = totalMs !== null && audioS > 0 ? totalMs / 1000 / audioS : null;
  return (
    <article
      className="result"
      data-state={phase.kind}
      data-testid={`speech-${run.model}-${run.voice}`}
      data-playing={playing ? "true" : "false"}
      data-output={stalled ? "stalled" : undefined}
      data-first-audio-ms={firstAudioMs ?? undefined}
      data-total-ms={totalMs ?? undefined}
      data-heard-ms={heardMs ?? undefined}
      data-load-ms={run.loadMs ?? undefined}
      aria-label={`Speech from ${run.model}, voice ${run.voice}`}
    >
      <div className="result-head">
        <h3 className="result-title">
          {run.model} <span className="voice">· {run.voice}</span>
        </h3>
        {phase.kind === "skipped" ? <span className="state">Not sent</span> : <PhaseLabel phase={phase} />}
      </div>
      {phase.kind === "skipped" && <p className="notice">{phase.reasons.join(" ")}</p>}
      {phase.kind !== "skipped" && <StartingNotice phase={phase} />}
      {phase.kind !== "skipped" && phase.kind !== "waiting" && phase.kind !== "queued" && (
        <Waveform samples={run.samples} label={`Waveform of the speech from ${run.model}`} />
      )}
      {phase.kind === "failed" && (
        <p className="notice error" role="alert">
          {phase.message}
        </p>
      )}
      {stalled && (
        <p className="notice" data-testid="output-stalled">
          Nothing is playing: the browser&rsquo;s audio output has stopped, so its clock stands still. Another app may be holding the
          output device, or it was disconnected. The speech is kept: play it again or download the WAV.
        </p>
      )}
      {(result || run.heardMs !== undefined) && (
        <dl className="metrics">
          <LoadingMetric loadMs={run.loadMs} />
          <Metric
            label="First audio"
            value={formatMs(firstAudioMs)}
            title="From sending the request, or from the model being loaded for it, to its first audio bytes reaching the browser, through the Lab's proxy"
          />
          {heardMs !== null && <Metric label="Heard after" value={formatMs(heardMs)} title="Until that audio started playing" />}
          <Metric label="Total" value={formatMs(totalMs)} />
          <Metric label="Audio" value={audioS ? `${audioS.toFixed(1)} s` : "—"} />
          <Metric label="Real-time factor" value={formatRtf(rtf)} title="Total time ÷ audio length; below 1 is faster than real time" />
          {result && result.waitedS > 0 && <Metric label="Waited to load" value={`${result.waitedS} s`} />}
        </dl>
      )}
      {result && <TimingNote cold={run.cold} loadMs={result.loadMs} />}
      {finished && run.samples && (
        <div className="run-row">
          <button
            type="button"
            className="button"
            onClick={() => (playing ? playback.stop(run.key) : playback.replay(run.key, [run.samples!], run.sampleRate))}
          >
            {playing ? (
              <>
                <Stop /> Stop
              </>
            ) : (
              <>
                <Play /> Play
              </>
            )}
          </button>
          {url && (
            <a className="button quiet" href={url} download={`${run.model}-${run.voice}.wav`}>
              <Download /> WAV
            </a>
          )}
        </div>
      )}
      {children}
    </article>
  );
}

export function SampleChips({ onPick }: { onPick: (text: string, language: string) => void }) {
  return (
    <div className="chips" role="group" aria-label="Sample sentences">
      {SAMPLES.map((s) => (
        <button key={s.language} type="button" className="chip" lang={s.language} onClick={() => onPick(s.text, s.language)}>
          {s.label}
        </button>
      ))}
    </div>
  );
}

export function SpeechText({
  id,
  limits,
  text,
  language,
  onText,
  onPick,
}: {
  id: string;
  limits: ServerLimits;
  text: string;
  language: string;
  onText: (text: string) => void;
  onPick: (text: string, language: string) => void;
}) {
  const chars = [...text].length;
  const problems = text ? textProblems(text, limits) : [];
  return (
    <div className="field">
      <label htmlFor={id}>Text</label>
      <SampleChips onPick={onPick} />
      <textarea
        id={id}
        value={text}
        lang={language || undefined}
        onChange={(e) => onText(e.target.value)}
        placeholder="Type what to say, or pick a sample above."
        aria-describedby={`${id}-count`}
        rows={4}
      />
      <span className={`hint num${problems.length ? " problem" : ""}`} id={`${id}-count`}>
        {problems.length ? problems.join(" ") : `${chars} of ${limits.max_speech_input_chars} characters`}
      </span>
    </div>
  );
}

/**
 * The free-text delivery description (`instructions`) for the models that take one, such as
 * Indic Parler-TTS; models without the capability are sent none.
 */
function Delivery({
  models,
  value,
  limits,
  onChange,
}: {
  models: Model[];
  value: string;
  limits: ServerLimits;
  onChange: (value: string) => void;
}) {
  const problems = instructionProblems(value, limits);
  return (
    <div className="field">
      <label htmlFor="tts-instructions">Delivery</label>
      <textarea
        id="tts-instructions"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="A description of the voice and how it speaks, e.g. “A calm female speaker, slow and clear, with very clear audio.”"
        aria-describedby="tts-instructions-hint"
        rows={2}
      />
      <span className={`hint num${problems.length ? " problem" : ""}`} id="tts-instructions-hint">
        {problems.length
          ? problems.join(" ")
          : `Sent as instructions to ${models.map((m) => m.id).join(", ")} only. ${[...value].length} of ${limits.max_instructions_chars} characters.`}
      </span>
    </div>
  );
}

export function TextToSpeech({ models, limits }: { models: Model[]; limits: ServerLimits }) {
  const tts = models.filter((m) => m.tasks.includes("tts"));
  const instructed = tts.filter((m) => m.available && takesInstructions(m));
  const [instructions, setInstructions] = useState("");
  const [text, setText] = useState(SAMPLES[1].text);
  const [language, setLanguage] = useState(SAMPLES[1].language);
  const [voices, setVoices] = useState<string[]>(() => {
    const first = defaultSpeaker(tts);
    return first ? [`${first.id}\u0000${first.voices[0]}`] : [];
  });
  const [live, setLive] = useState(true);
  const [runs, setRuns] = useState<SpeechRun[]>([]);
  const [running, setRunning] = useState(false);
  const abort = useRef<AbortController | null>(null);

  const languages = anyLanguages(tts.filter((m) => m.available));
  const combos = voices.map((v) => {
    const [model, voice] = v.split("\u0000");
    return { model: tts.find((m) => m.id === model), voice };
  });
  const problemsOf = (model: Model, voice: string) => speechProblems(model, voice, language || null, text, limits, instructions);
  const sendable = combos.filter((c) => c.model && problemsOf(c.model, c.voice).length === 0);

  function toggleVoice(key: string, on: boolean) {
    setVoices((vs) => (on ? [...vs, key] : vs.filter((v) => v !== key)));
  }

  async function run() {
    if (running || sendable.length === 0) return;
    playback.stopAll();
    const controller = new AbortController();
    abort.current = controller;
    setRunning(true);
    const plan: (SpeechRun & { instructed: boolean })[] = combos
      .filter((c) => c.model)
      .map((c) => {
        const reasons = problemsOf(c.model!, c.voice);
        return {
          key: nextKey(),
          model: c.model!.id,
          voice: c.voice,
          phase: reasons.length ? { kind: "skipped", reasons } : { kind: "queued" },
          samples: null,
          sampleRate: 24_000,
          cold: !c.model!.loaded,
          instructed: takesInstructions(c.model!),
        };
      });
    setRuns(plan);
    for (const r of plan) {
      if (r.phase.kind === "skipped" || controller.signal.aborted) continue;
      const sent = r.instructed && instructions.trim() ? instructions : null;
      await speakRun(r, { input: text, language: language || null, instructions: sent, live, signal: controller.signal }, (change) =>
        setRuns((rs) => rs.map((x) => (x.key === r.key ? { ...x, ...change } : x))),
      );
    }
    setRunning(false);
  }

  return (
    <div
      className="bench"
      onKeyDown={(e) => {
        if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
          e.preventDefault();
          void run();
        }
      }}
    >
      <div className="controls">
        <SpeechText
          id="tts-text"
          limits={limits}
          text={text}
          language={language}
          onText={setText}
          onPick={(t, l) => {
            setText(t);
            setLanguage(l);
          }}
        />
        <LanguageSelect id="tts-language" label="Language" languages={languages} value={language} onChange={setLanguage} />
        {instructed.length > 0 && <Delivery models={instructed} value={instructions} limits={limits} onChange={setInstructions} />}
        {tts.map((m) => (
          <fieldset key={m.id} className="control-group" style={{ border: 0, padding: 0, margin: 0 }} disabled={!m.available}>
            <legend className="field-label" style={{ marginBottom: 8 }}>
              Voices of <span className="mono">{m.id}</span>
            </legend>
            {!m.available && <p className="option-note problem">{m.unavailable_reason}</p>}
            {m.available && !m.languages.includes(language) && language && (
              <p className="option-note problem">Does not list this language.</p>
            )}
            <div className="chips">
              {m.voices.map((v) => {
                const key = `${m.id}\u0000${v}`;
                return (
                  <label key={key} className="chip">
                    <input type="checkbox" checked={voices.includes(key)} onChange={(e) => toggleVoice(key, e.target.checked)} />
                    {v}
                  </label>
                );
              })}
            </div>
          </fieldset>
        ))}
        <label className="option" style={{ gridTemplateColumns: "auto 1fr" }}>
          <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} />
          <span>Play each result as it streams</span>
        </label>
        <div className="run-row">
          <button type="button" className="button primary" disabled={sendable.length === 0 || running} onClick={() => void run()}>
            Synthesize <kbd aria-hidden>⌘↵</kbd>
          </button>
          {running && (
            <button
              type="button"
              className="button"
              onClick={() => {
                abort.current?.abort();
                playback.stopAll();
              }}
            >
              Stop
            </button>
          )}
          <span className="hint">
            {voices.length === 0 ? "Pick at least one voice." : sendable.length === 0 ? "Nothing to send yet." : `${sendable.length} to synthesize, one after another.`}
          </span>
        </div>
      </div>
      <section aria-label="Speech" aria-live="polite">
        {runs.length === 0 ? (
          <div className="results-empty">
            <h3>Speech plays here as it is generated</h3>
            <p>
              Each result shows its time to first audio: how long until the first sound arrived. Pick several voices to hear them one after
              another.
            </p>
          </div>
        ) : (
          <div className="results">
            {runs.map((r) => (
              <SpeechCard key={r.key} run={r} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
