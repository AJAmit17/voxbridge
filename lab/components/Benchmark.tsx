"use client";

import { useRef, useState } from "react";

import { formatMs, formatPercent, formatRtf } from "@/lib/format";
import { languageName, nativeLanguageName } from "@/lib/models";
import {
  byLanguage,
  largeEnough,
  markedAsSample,
  MIN_UTTERANCES,
  parseReport,
  ReportError,
  sttDataKey,
  ttsDataKey,
  type Parsed,
  type Report,
} from "@/lib/report";

import { Upload } from "./icons";

export interface SourceInfo {
  path: string | null;
  origin: "configured" | "latest-run" | "sample" | "none" | "opened";
  isSample: boolean;
  error?: string;
  searched: string[];
}

function short(rev: string | undefined, n = 8): string {
  return rev ? rev.slice(0, n) : "—";
}

function count(n: number | undefined): string {
  return n === undefined ? "—" : n.toLocaleString("en");
}

function SampleSize({ utterances }: { utterances: number | undefined }) {
  if (largeEnough(utterances)) return null;
  return (
    <span className="small-sample" title={`Fewer than ${MIN_UTTERANCES} utterances: too small to compare with another model`}>
      {utterances === undefined ? "Sample size unknown" : "Too small to compare"}
    </span>
  );
}

function GroupRow({ language, span, note }: { language: string; span: number; note?: string }) {
  const native = nativeLanguageName(language);
  return (
    <tr className="group-row">
      <th colSpan={span} scope="colgroup">
        {languageName(language)}
        {native && (
          <span className="native-name" lang={language}>
            {native}
          </span>
        )}
        <span className="native-name mono">{language}</span>
        {note && <span className="native-name">· {note}</span>}
      </th>
    </tr>
  );
}

function Provenance({ report }: { report: Report }) {
  const hw = report.hardware;
  const hardware = [hw.machine, hw.chip, hw.memory_gb !== undefined ? `${hw.memory_gb} GB` : undefined].filter(Boolean).join(", ");
  return (
    <dl className="provenance" data-testid="provenance">
      <div>
        <dt>Measured</dt>
        <dd>{report.created ? new Date(report.created).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" }) : "—"}</dd>
      </div>
      <div>
        <dt>Hardware</dt>
        <dd>{hardware || "—"}</dd>
      </div>
      <div>
        <dt>Operating system</dt>
        <dd>{hw.os ?? "—"}</dd>
      </div>
      <div>
        <dt>VoxBridge</dt>
        <dd>
          <span className="mono">{short(report.voxbridge.commit, 10)}</span>
          {report.voxbridge.features.length > 0 && ` with ${report.voxbridge.features.join(", ")}`}
        </dd>
      </div>
    </dl>
  );
}

function SttTable({ report }: { report: Report }) {
  const groups = byLanguage(report.stt, sttDataKey);
  return (
    <div className="table-wrap">
      <table data-testid="stt-table">
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Dataset</th>
            <th scope="col">Subset</th>
            <th scope="col" className="n">
              Utterances
            </th>
            <th scope="col" className="n" title="Word error rate">
              WER
            </th>
            <th scope="col" className="n" title="Character error rate">
              CER
            </th>
            <th scope="col" className="n" title="Processing time ÷ audio length">
              Real-time factor
            </th>
            <th scope="col">Sample size</th>
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => [
            <GroupRow key={`g-${g.language}`} language={g.language} span={8} note={g.mixedData ? "rows measured on different data" : undefined} />,
            ...g.rows.map((r, i) => (
              <tr key={`${g.language}-${r.model}-${i}`} data-small={!largeEnough(r.utterances)}>
                <th scope="row">
                  <span className="mono">{r.model}</span>
                  {r.model_revision && <div className="footnote mono">{short(r.model_revision)}</div>}
                </th>
                <td>
                  {r.dataset ?? "—"}
                  <div className="footnote">
                    {[r.split, r.dataset_revision && `rev ${short(r.dataset_revision)}`].filter(Boolean).join(", ")}
                  </div>
                </td>
                <td>{r.subset ?? "—"}</td>
                <td className="n">
                  {count(r.utterances)}
                  {r.excluded ? <div className="footnote">{r.excluded} excluded</div> : null}
                </td>
                <td className="n score">{formatPercent(r.wer)}</td>
                <td className="n score">{formatPercent(r.cer)}</td>
                <td className="n score">{formatRtf(r.real_time_factor)}</td>
                <td>
                  <SampleSize utterances={r.utterances} />
                </td>
              </tr>
            )),
          ])}
        </tbody>
      </table>
    </div>
  );
}

function TtsTable({ report }: { report: Report }) {
  const groups = byLanguage(report.tts, ttsDataKey);
  return (
    <div className="table-wrap">
      <table data-testid="tts-table">
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Voice</th>
            <th scope="col">Texts</th>
            <th scope="col" className="n">
              Utterances
            </th>
            <th scope="col" className="n" title="Time to first audio, median">
              First audio p50
            </th>
            <th scope="col" className="n" title="Time to first audio, 95th percentile">
              p95
            </th>
            <th scope="col" className="n">
              Real-time factor
            </th>
            <th scope="col">Heard back by</th>
            <th scope="col" className="n">
              WER
            </th>
            <th scope="col" className="n">
              CER
            </th>
            <th scope="col">Sample size</th>
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => [
            <GroupRow key={`g-${g.language}`} language={g.language} span={11} note={g.mixedData ? "rows measured on different texts or listeners" : undefined} />,
            ...g.rows.map((r, i) => (
              <tr key={`${g.language}-${r.model}-${r.voice}-${i}`} data-small={!largeEnough(r.utterances)}>
                <th scope="row">
                  <span className="mono">{r.model}</span>
                  {r.model_revision && <div className="footnote mono">{short(r.model_revision)}</div>}
                </th>
                <td>{r.voice ?? "—"}</td>
                <td>{r.text_source ?? "—"}</td>
                <td className="n">{count(r.utterances)}</td>
                <td className="n score">{formatMs(r.time_to_first_audio_ms?.p50)}</td>
                <td className="n score">{formatMs(r.time_to_first_audio_ms?.p95)}</td>
                <td className="n score">{formatRtf(r.real_time_factor)}</td>
                <td className="mono">{r.round_trip_model ?? "—"}</td>
                <td className="n score">{formatPercent(r.round_trip_wer)}</td>
                <td className="n score">{formatPercent(r.round_trip_cer)}</td>
                <td>
                  <SampleSize utterances={r.utterances} />
                </td>
              </tr>
            )),
          ])}
        </tbody>
      </table>
    </div>
  );
}

function MemoryTable({ report }: { report: Report }) {
  const rows = [...report.memory].sort((a, b) => a.model.localeCompare(b.model));
  const mb = (n: number | undefined) => (n === undefined ? "—" : `${n.toLocaleString("en")} MB`);
  return (
    <div className="table-wrap">
      <table data-testid="memory-table">
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col" className="n">
              Idle
            </th>
            <th scope="col" className="n">
              Loaded
            </th>
            <th scope="col" className="n">
              Peak
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.model}>
              <th scope="row" className="mono">
                {r.model}
              </th>
              <td className="n">{mb(r.idle_mb)}</td>
              <td className="n">{mb(r.loaded_mb)}</td>
              <td className="n">{mb(r.peak_mb)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function parse(raw: unknown): { parsed: Parsed | null; error: string | null } {
  if (raw === undefined) return { parsed: null, error: null };
  try {
    return { parsed: parseReport(raw), error: null };
  } catch (e) {
    return { parsed: null, error: e instanceof ReportError ? e.message : String(e) };
  }
}

export function Benchmark({ raw, source: initialSource }: { raw: unknown; source: SourceInfo }) {
  const [source, setSource] = useState(initialSource);
  const [state, setState] = useState(() => parse(raw));
  const fileInput = useRef<HTMLInputElement>(null);
  const { parsed } = state;
  const error = state.error ?? source.error ?? null;

  async function open(file: File | undefined) {
    if (!file) return;
    let json: unknown;
    try {
      json = JSON.parse(await file.text());
    } catch (e) {
      setSource({ path: file.name, origin: "opened", isSample: false, searched: [] });
      setState({ parsed: null, error: `The file is not valid JSON: ${(e as Error).message}` });
      return;
    }
    setSource({ path: file.name, origin: "opened", isSample: /sample/i.test(file.name) || markedAsSample(json), searched: [] });
    setState(parse(json));
  }

  const report = parsed?.report;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Benchmark</h1>
          <p>Error rates, speed and memory from a benchmark run, with what was measured on what beside every number.</p>
        </div>
        <button type="button" className="button" onClick={() => fileInput.current?.click()}>
          <Upload /> Open a report
        </button>
        <input
          ref={fileInput}
          type="file"
          accept="application/json,.json"
          hidden
          aria-label="Report file"
          onChange={(e) => {
            void open(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>

      {source.isSample ? (
        <div className="banner" role="note" data-testid="sample-banner">
          <strong>This is a sample report, not a measured run.</strong>
          <span>
            Its numbers illustrate the layout and describe no real model. Read from <code>{source.path}</code>.
          </span>
        </div>
      ) : source.path ? (
        <div className="banner info" role="note">
          <span>
            {source.origin === "latest-run" ? "The newest run, " : source.origin === "opened" ? "Opened from " : "Configured report, "}
            <code>{source.path}</code>
          </span>
        </div>
      ) : null}

      {error && (
        <p className="notice error" role="alert" style={{ marginBottom: 24 }}>
          {error}
        </p>
      )}

      {!report && !error && (
        <div className="results-empty">
          <h3>No report yet</h3>
          <p style={{ marginBottom: 8 }}>The Lab looked in:</p>
          <ul>
            {source.searched.map((s) => (
              <li key={s}>
                <code>{s}</code>
              </li>
            ))}
          </ul>
          <p>
            Run the benchmark tool to write one under <code>bench-runs/</code>, set <code>LAB_REPORT</code> to a report&apos;s path, or open
            a file.
          </p>
        </div>
      )}

      {report && (
        <>
          <Provenance report={report} />
          <p className="rule-callout">
            A claim that one model does better than another needs at least {MIN_UTTERANCES} utterances per language. Rows with fewer are
            marked too small to compare and their scores are dimmed. Rows are ordered by language and model name, never by score.
          </p>
          {parsed.warnings.length > 0 && (
            <ul className="notice" style={{ marginTop: 16, paddingLeft: 28 }}>
              {parsed.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}

          <section className="section" aria-labelledby="stt-h">
            <h2 id="stt-h">Speech to text</h2>
            {report.stt.length ? <SttTable report={report} /> : <p>No speech-to-text rows in this report.</p>}
          </section>

          <section className="section" aria-labelledby="tts-h">
            <h2 id="tts-h">Text to speech</h2>
            <p>
              Time to first audio is from sending the request to the first audio bytes. Round-trip error rates come from transcribing the
              synthesized speech with the model named, a measure of intelligibility.
            </p>
            {report.tts.length ? <TtsTable report={report} /> : <p>No text-to-speech rows in this report.</p>}
          </section>

          <section className="section" aria-labelledby="mem-h">
            <h2 id="mem-h">Memory</h2>
            {report.memory.length ? <MemoryTable report={report} /> : <p>No memory rows in this report.</p>}
          </section>

          {Object.keys(report.normalization).length > 0 && (
            <section className="section" aria-labelledby="norm-h">
              <h2 id="norm-h">How text was normalised before scoring</h2>
              <dl className="facts">
                {Object.entries(report.normalization).map(([language, rule]) => (
                  <div key={language} style={{ display: "contents" }}>
                    <dt>
                      {languageName(language)} <span className="mono">({language})</span>
                    </dt>
                    <dd>{rule}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
        </>
      )}
    </>
  );
}
