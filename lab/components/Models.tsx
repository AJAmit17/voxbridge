"use client";

import { formatSeconds, takesLongAudio } from "@/lib/constraints";
import { formatMs, formatRtf } from "@/lib/format";
import { languageName, nativeLanguageName, TASK_NAMES, type Model, type ServerLimits } from "@/lib/models";
import { useModels } from "@/lib/use-models";

import { Refresh } from "./icons";
import { Mark, MARK_MEANINGS } from "./Mark";
import { ServerProblem } from "./ServerProblem";
import { Ticks } from "./Ticks";

function humanize(name: string): string {
  const words = name.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function Availability({ model }: { model: Model }) {
  const state = !model.available ? "unavailable" : model.loaded ? "loaded" : "idle";
  const words = { unavailable: "Not available here", loaded: "Loaded now", idle: "Available, not loaded" }[state];
  return (
    <span className="availability" data-state={state}>
      <span className="dot" aria-hidden />
      {words}
    </span>
  );
}

function Languages({ codes }: { codes: string[] }) {
  return (
    <div className="languages">
      {codes.map((code) => {
        const native = nativeLanguageName(code);
        const name = languageName(code);
        return (
          <span key={code} className="lang" title={name}>
            <span className="code">{code}</span>
            {native ? <span lang={code}>{native}</span> : <span>{name === code ? "" : name}</span>}
          </span>
        );
      })}
    </div>
  );
}

/** One backend's measured numbers, in words: footprint, speed, time to first audio. */
export function measuredText(m: NonNullable<Model["backends"][number]["measured"]>): string {
  return (
    [
      m.footprint_mb !== undefined && `${m.footprint_mb.toLocaleString("en")} MB in memory`,
      m.real_time_factor !== undefined && `real-time factor ${formatRtf(m.real_time_factor)}`,
      m.time_to_first_audio_ms !== undefined && `${formatMs(m.time_to_first_audio_ms)} to first audio`,
    ]
      .filter(Boolean)
      .join(" · ") || "nothing measured yet"
  );
}

function longestAudio(model: Model, limits: ServerLimits): string {
  const max = model.max_audio_seconds;
  if (!model.tasks.includes("stt") || max === null) return "—";
  const cap = `${formatSeconds(limits.max_audio_seconds)} (the server's cap)`;
  if (takesLongAudio(model) && max < limits.max_audio_seconds) {
    return `${cap}, cut by the server into pieces of up to ${formatSeconds(max)}`;
  }
  return max >= limits.max_audio_seconds ? cap : formatSeconds(max);
}

function Sheet({ model, allCapabilities, limits }: { model: Model; allCapabilities: string[]; limits: ServerLimits }) {
  const measured = model.backends.filter((b) => b.measured);
  const absent = allCapabilities.filter((c) => !(c in model.capabilities));
  return (
    <article className="sheet" id={`model-${model.id}`} data-testid={`model-${model.id}`} aria-labelledby={`h-${model.id}`}>
      <header className="sheet-head">
        <h2 id={`h-${model.id}`}>{model.id}</h2>
        {model.tasks.map((t) => (
          <span key={t} className="tag task">
            {TASK_NAMES[t]}
          </span>
        ))}
        {model.class === "experimental" && (
          <span className="tag experimental" title="Opt-in: gated, non-commercial or custom-licensed">
            Experimental
          </span>
        )}
        {model.license.gated && (
          <span className="tag gated" title="Its weights need an accepted access request on Hugging Face">
            Gated weights
          </span>
        )}
        <Availability model={model} />
      </header>
      {!model.available && model.unavailable_reason && (
        <p className="unavailable-reason" data-testid="unavailable-reason">
          <Ticks text={model.unavailable_reason} />
        </p>
      )}
      <div className="sheet-body">
        <section aria-label="Facts">
          <dl className="facts">
            <dt>Languages</dt>
            <dd>
              <Languages codes={model.languages} />
            </dd>
            {model.voices.length > 0 && (
              <>
                <dt>Voices</dt>
                <dd>
                  {model.voices.length}: {model.voices.join(", ")}
                </dd>
              </>
            )}
            {model.repository && (
              <>
                <dt>Weights</dt>
                <dd data-testid="weights">
                  <span className="mono">{model.repository}</span>
                  {model.revision && (
                    <>
                      {" "}
                      at <span className="mono" title={model.revision}>{model.revision.slice(0, 10)}</span>
                    </>
                  )}
                </dd>
              </>
            )}
            <dt>Licence</dt>
            <dd>
              Code {model.license.code ?? "not stated"} · Weights {model.license.weights ?? "not stated"}
            </dd>
            {model.requires.map((r) => (
              <FragmentRow key={r.name} label={`Also needs (${r.name})`}>
                <span className="mono">{r.repository}</span> at <span className="mono">{r.revision.slice(0, 10)}</span>, licensed {r.license}
              </FragmentRow>
            ))}
            <dt>Runs on</dt>
            <dd>
              {model.backends.length === 0
                ? "No backend listed"
                : model.backends.map((b) => (
                    <div key={`${b.platform}-${b.runtime}`}>
                      <span className="mono">{b.platform}</span> with {b.runtime}
                      {b.quantization ? `, ${b.quantization}` : ""}
                    </div>
                  ))}
            </dd>
            {model.tasks.includes("stt") && (
              <>
                <dt>Longest audio</dt>
                <dd>{longestAudio(model, limits)}</dd>
                <dt>Language</dt>
                <dd>{model.requires_language ? "Must be named on every request" : "Detected when not named"}</dd>
              </>
            )}
            {measured.map((b) => (
              <FragmentRow key={`m-${b.platform}`} label={`Measured on ${b.platform}`}>
                <span data-testid={`measured-${b.platform}`}>{measuredText(b.measured!)}</span>
              </FragmentRow>
            ))}
          </dl>
        </section>
        <section aria-label="Capabilities and limits">
          <div>
            <h3 className="sub-head">Capabilities</h3>
            <ul className="caps">
              {Object.entries(model.capabilities).map(([name, mark]) => (
                <li key={name}>
                  <span>{humanize(name)}</span>
                  <Mark mark={mark} />
                </li>
              ))}
              {absent.map((name) => (
                <li key={name}>
                  <span>{humanize(name)}</span>
                  <Mark mark={undefined} />
                </li>
              ))}
              {allCapabilities.length === 0 && <li>None declared.</li>}
            </ul>
          </div>
          <div>
            <h3 className="sub-head">Limits</h3>
            {model.limits.length ? (
              <ul className="limits">
                {model.limits.map((l) => (
                  <li key={l}>
                    <Ticks text={l} />
                  </li>
                ))}
              </ul>
            ) : (
              <p className="footnote">None stated.</p>
            )}
          </div>
        </section>
      </div>
    </article>
  );
}

function FragmentRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </>
  );
}

export function Models() {
  const { models, limits, error, refresh } = useModels();
  if (!models) {
    return error ? <ServerProblem message={error} onRetry={refresh} /> : <p className="footnote">Reading the model list…</p>;
  }
  const capabilities = [...new Set(models.flatMap((m) => Object.keys(m.capabilities)))].sort();
  const loaded = models.filter((m) => m.loaded).length;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Models</h1>
          <p>
            What this server can run, as its registry states it. {models.length} models, {models.filter((m) => m.available).length} available
            here, {loaded} in memory now.
          </p>
        </div>
        <button type="button" className="button" onClick={refresh}>
          <Refresh /> Refresh
        </button>
      </div>
      {error && <ServerProblem message={error} onRetry={refresh} compact />}

      <div className="legend" aria-label="What the marks mean">
        {(["native", "runtime", "experimental"] as const).map((m) => (
          <div key={m}>
            <Mark mark={m} />
            <span>{MARK_MEANINGS[m]}</span>
          </div>
        ))}
        <div>
          <Mark mark={undefined} />
          <span>the registry does not claim it for this model</span>
        </div>
      </div>

      <div className="section">
        <h2 className="visually-hidden">Capabilities at a glance</h2>
        <div className="table-wrap">
          <table className="matrix">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Does</th>
                {capabilities.map((c) => (
                  <th key={c} scope="col">
                    {humanize(c)}
                  </th>
                ))}
                <th scope="col">Licence (weights)</th>
                <th scope="col">Here</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.id}>
                  <th scope="row">
                    <a href={`#model-${m.id}`} className="mono">
                      {m.id}
                    </a>
                  </th>
                  <td>{m.tasks.map((t) => TASK_NAMES[t]).join(", ")}</td>
                  {capabilities.map((c) => (
                    <td key={c}>
                      <Mark mark={m.capabilities[c]} />
                    </td>
                  ))}
                  <td>
                    {m.license.weights ?? "—"}
                    {m.license.gated ? ", gated" : ""}
                  </td>
                  <td>
                    <Availability model={m} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="catalogue">
        {models.map((m) => (
          <Sheet key={m.id} model={m} allCapabilities={capabilities} limits={limits} />
        ))}
      </div>
    </>
  );
}
