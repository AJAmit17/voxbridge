"use client";

import { useRef, useState } from "react";

import { useModels } from "@/lib/use-models";

import { ServerProblem } from "../ServerProblem";
import { RoundTrip } from "./RoundTrip";
import { SpeechToText } from "./SpeechToText";
import { TextToSpeech } from "./TextToSpeech";

const TABS = [
  { id: "stt", label: "Speech to text" },
  { id: "tts", label: "Text to speech" },
  { id: "round-trip", label: "Round trip" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export function Playground() {
  const { models, limits, error, refresh } = useModels();
  const [tab, setTab] = useState<TabId>("stt");
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  if (!models) {
    return error ? <ServerProblem message={error} onRetry={refresh} /> : <p className="footnote">Reading the model list…</p>;
  }

  function onKey(e: React.KeyboardEvent, index: number) {
    const delta = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!delta) return;
    const next = (index + delta + TABS.length) % TABS.length;
    setTab(TABS[next].id);
    tabRefs.current[next]?.focus();
  }

  return (
    <>
      {error && <ServerProblem message={error} onRetry={refresh} compact />}
      <div className="tabs" role="tablist" aria-label="Playground">
        {TABS.map((t, i) => (
          <button
            key={t.id}
            ref={(el) => {
              tabRefs.current[i] = el;
            }}
            type="button"
            role="tab"
            id={`tab-${t.id}`}
            className="tab"
            aria-selected={tab === t.id}
            aria-controls={`panel-${t.id}`}
            tabIndex={tab === t.id ? 0 : -1}
            onClick={() => setTab(t.id)}
            onKeyDown={(e) => onKey(e, i)}
          >
            {t.label}
          </button>
        ))}
      </div>
      {/* Panels stay mounted, so switching tabs keeps what each holds. */}
      <div role="tabpanel" id="panel-stt" aria-labelledby="tab-stt" hidden={tab !== "stt"}>
        <SpeechToText models={models} limits={limits} />
      </div>
      <div role="tabpanel" id="panel-tts" aria-labelledby="tab-tts" hidden={tab !== "tts"}>
        <TextToSpeech models={models} limits={limits} />
      </div>
      <div role="tabpanel" id="panel-round-trip" aria-labelledby="tab-round-trip" hidden={tab !== "round-trip"}>
        <RoundTrip models={models} limits={limits} />
      </div>
    </>
  );
}
