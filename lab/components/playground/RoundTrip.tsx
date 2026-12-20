"use client";

import { useRef, useState } from "react";

import { concat, SPEECH_SAMPLE_RATE } from "@/lib/audio";
import { inputWav, playback, toInputRate } from "@/lib/browser-audio";
import { transcribe, type Transcript } from "@/lib/client";
import { speechProblems, transcriptionProblems } from "@/lib/constraints";
import { formatMs, formatPercent, formatRtf } from "@/lib/format";
import { anyLanguages, defaultSpeaker, defaultTranscriber, type Model, type ServerLimits } from "@/lib/models";
import { SAMPLES } from "@/lib/samples";
import { align, charErrorRate, words, wordErrorRate } from "@/lib/text";

import { afterLoading, LoadingMetric, Metric, PhaseLabel, StartingNotice, TimingNote, type Phase } from "./parts";
import { LanguageSelect, ModelOption } from "./pickers";
import { nextKey, SpeechCard, SpeechText, speakRun, type SpeechRun } from "./TextToSpeech";

interface Heard {
  model: string;
  phase: Phase | { kind: "skipped"; reasons: string[] };
  result?: Transcript;
  cold: boolean;
}

function Diff({ said, heard, language }: { said: string; heard: string; language: string }) {
  const ops = align(words(said), words(heard));
  return (
    <p className="diff" lang={language} data-testid="diff">
      {ops.map((op, i) => {
        const space = i ? " " : "";
        switch (op.kind) {
          case "equal":
            return <span key={i}>{space + op.hyp}</span>;
          case "substitute":
            return (
              <span key={i}>
                {space}
                <span className="substitute" title={`Said “${op.ref}”`}>
                  {op.hyp}
                </span>
              </span>
            );
          case "insert":
            return (
              <span key={i}>
                {space}
                <span className="insert" title="Not in the text">
                  {op.hyp}
                </span>
              </span>
            );
          case "delete":
            return (
              <span key={i}>
                {space}
                <span className="delete" title="Said but not heard">
                  {op.ref}
                </span>
              </span>
            );
        }
      })}
    </p>
  );
}

function HeardCard({ heard, said, language, durationS }: { heard: Heard; said: string; language: string; durationS: number | null }) {
  const { phase, result } = heard;
  const wer = result ? wordErrorRate(said, result.text) : null;
  const cer = result ? charErrorRate(said, result.text) : null;
  const took = afterLoading(result?.elapsedMs, result?.loadMs);
  const rtf = took !== null && durationS ? took / 1000 / durationS : null;
  return (
    <article className="result" data-state={phase.kind} data-testid={`heard-${heard.model}`} aria-label={`What ${heard.model} heard`}>
      <div className="result-head">
        <h3 className="result-title">
          {heard.model} <span className="voice">heard</span>
        </h3>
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
          <Diff said={said} heard={result.text} language={language} />
          <div className="diff-legend" aria-hidden>
            <span>
              <span className="diff">
                <span className="substitute">word</span>
              </span>{" "}
              heard differently or added
            </span>
            <span>
              <span className="diff">
                <span className="delete">word</span>
              </span>{" "}
              said, not heard
            </span>
          </div>
          <dl className="metrics">
            <Metric label="Word errors" value={formatPercent(wer)} title="Word error rate of this one clip, after lower-casing and dropping punctuation. Not a benchmark." />
            <Metric label="Char errors" value={formatPercent(cer)} title="Character error rate of this one clip. Not a benchmark." />
            <LoadingMetric loadMs={result.loadMs} />
            <Metric label="Took" value={formatMs(took)} />
            <Metric label="Real-time factor" value={formatRtf(rtf)} />
          </dl>
          <TimingNote cold={heard.cold} loadMs={result.loadMs} />
        </>
      )}
    </article>
  );
}

export function RoundTrip({ models, limits }: { models: Model[]; limits: ServerLimits }) {
  const tts = models.filter((m) => m.tasks.includes("tts") && m.available);
  const stt = models.filter((m) => m.tasks.includes("stt"));
  const [text, setText] = useState(SAMPLES[1].text);
  const [language, setLanguage] = useState(SAMPLES[1].language);
  const [speaker, setSpeaker] = useState(() => {
    const first = defaultSpeaker(tts) ?? tts[0];
    return first ? `${first.id}\u0000${first.voices[0] ?? ""}` : "";
  });
  const [listeners, setListeners] = useState<string[]>(() => {
    const first = defaultTranscriber(stt);
    return first ? [first.id] : [];
  });
  const [speech, setSpeech] = useState<SpeechRun | null>(null);
  const [heard, setHeard] = useState<Heard[]>([]);
  const [said, setSaid] = useState({ text: "", language: "" });
  const [running, setRunning] = useState(false);
  const abort = useRef<AbortController | null>(null);

  const [speakerModelId, voice] = speaker.split("\u0000");
  const speakerModel = tts.find((m) => m.id === speakerModelId);
  const speakProblems = speakerModel ? speechProblems(speakerModel, voice, language || null, text, limits) : ["Choose a voice."];
  const chosen = stt.filter((m) => listeners.includes(m.id) && m.available);
  const listenReady = chosen.filter((m) => transcriptionProblems(m, language || null, null, limits).length === 0);

  async function run() {
    if (running || speakProblems.length || listenReady.length === 0 || !speakerModel) return;
    playback.stopAll();
    const controller = new AbortController();
    abort.current = controller;
    setRunning(true);
    setSaid({ text, language });
    const lang = language || null;
    const first: SpeechRun = {
      key: nextKey(),
      model: speakerModel.id,
      voice,
      phase: { kind: "queued" },
      samples: null,
      sampleRate: SPEECH_SAMPLE_RATE,
      cold: !speakerModel.loaded,
    };
    setSpeech(first);
    setHeard(chosen.map((m) => ({ model: m.id, phase: { kind: "queued" }, cold: !m.loaded })));
    const spoken = await speakRun(first, { input: text, language: lang, instructions: null, live: true, signal: controller.signal }, (change) =>
      setSpeech((s) => (s ? { ...s, ...change } : s)),
    );
    if (!spoken || spoken.samples.length === 0) {
      setHeard([]);
      setRunning(false);
      return;
    }
    // The models take 16 kHz; a 16 kHz mono WAV also needs no ffmpeg on the server.
    const at16k = await toInputRate([concat(spoken.samples)], spoken.sampleRate);
    const wav = inputWav(at16k);
    const durationS = at16k.length / 16_000;
    const update = (model: string, change: Partial<Heard>) =>
      setHeard((hs) => hs.map((h) => (h.model === model ? { ...h, ...change } : h)));
    for (const m of chosen) {
      if (controller.signal.aborted) break;
      const reasons = transcriptionProblems(m, lang, { durationS, sizeBytes: wav.size }, limits);
      if (reasons.length) {
        update(m.id, { phase: { kind: "skipped", reasons } });
        continue;
      }
      try {
        const result = await transcribe(
          { model: m.id, audio: wav, filename: "round-trip.wav", language: lang },
          {
            signal: controller.signal,
            onWaiting: (w) => update(m.id, { phase: { kind: "waiting", attempt: w.attempt, retryAt: w.retryAt, message: w.message } }),
            onSending: () => update(m.id, { phase: { kind: "running", since: Date.now(), label: m.loaded ? "Transcribing" : "Loading the model" } }),
          },
        );
        update(m.id, { phase: { kind: "done", label: "Done" }, result });
      } catch (e) {
        update(m.id, { phase: { kind: "failed", message: controller.signal.aborted ? "Stopped." : (e as Error).message } });
      }
    }
    setRunning(false);
  }

  const languages = anyLanguages(speakerModel ? [speakerModel] : tts);
  const durationS = speech?.samples ? speech.samples.length / speech.sampleRate : null;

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
          id="rt-text"
          limits={limits}
          text={text}
          language={language}
          onText={setText}
          onPick={(t, l) => {
            setText(t);
            setLanguage(l);
          }}
        />
        <LanguageSelect id="rt-language" label="Language" languages={languages} value={language} onChange={setLanguage} />
        <div className="field">
          <label htmlFor="rt-voice">Speak with</label>
          <select id="rt-voice" value={speaker} onChange={(e) => setSpeaker(e.target.value)}>
            {tts.map((m) => (
              <optgroup key={m.id} label={m.id}>
                {m.voices.map((v) => (
                  <option key={v} value={`${m.id}\u0000${v}`}>
                    {v}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          {text && speakProblems.length > 0 && <span className="hint problem">{speakProblems.join(" ")}</span>}
        </div>
        <fieldset className="control-group" style={{ border: 0, padding: 0, margin: 0 }}>
          <legend className="field-label" style={{ marginBottom: 8 }}>
            Then transcribe with
          </legend>
          <div className="options">
            {stt.map((m) => (
              <ModelOption
                key={m.id}
                name="rt"
                model={m}
                checked={listeners.includes(m.id)}
                onChange={(on) => setListeners((s) => (on ? [...s, m.id] : s.filter((id) => id !== m.id)))}
                problems={transcriptionProblems(m, language || null, null, limits)}
              />
            ))}
          </div>
        </fieldset>
        <div className="run-row">
          <button
            type="button"
            className="button primary"
            disabled={running || speakProblems.length > 0 || listenReady.length === 0}
            onClick={() => void run()}
          >
            Run round trip <kbd aria-hidden>⌘↵</kbd>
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
        </div>
      </div>
      <section aria-label="Round trip" aria-live="polite">
        {!speech ? (
          <div className="results-empty">
            <h3>Say it, then hear it back</h3>
            <p>
              The text is synthesized, played as it streams, and sent straight to the speech-to-text models. Their transcripts are lined up
              against the text: the quickest check of whether the speech is intelligible.
            </p>
          </div>
        ) : (
          <div className="results">
            <SpeechCard run={speech}>
              <div className="said">
                <span className="label">Text</span>
                <p className="transcript" lang={said.language}>
                  {said.text}
                </p>
              </div>
            </SpeechCard>
            {heard.map((h) => (
              <HeardCard key={h.model} heard={h} said={said.text} language={said.language} durationS={durationS} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
