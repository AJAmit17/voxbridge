"use client";

import { Ticks } from "../Ticks";
import { languageName, nativeLanguageName, type Model } from "@/lib/models";

export function languageLabel(code: string): string {
  const name = languageName(code);
  const native = nativeLanguageName(code);
  return `${name}${native ? ` · ${native}` : ""}${name === code ? "" : ` (${code})`}`;
}

export function LanguageSelect({
  id,
  label,
  languages,
  value,
  onChange,
  detect,
  hint,
}: {
  id: string;
  label: string;
  languages: string[];
  value: string;
  onChange: (value: string) => void;
  /** Offer "detect it" as the empty value. */
  detect?: boolean;
  hint?: string;
}) {
  // Keep a chosen language visible even if no selected model lists it, so the problem shows.
  const options = value && !languages.includes(value) ? [value, ...languages] : languages;
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)} aria-describedby={hint ? `${id}-hint` : undefined}>
        {detect && <option value="">Detect it</option>}
        {options.map((code) => (
          <option key={code} value={code} lang={code}>
            {languageLabel(code)}
          </option>
        ))}
      </select>
      {hint && (
        <span className="hint" id={`${id}-hint`}>
          {hint}
        </span>
      )}
    </div>
  );
}

/** A model that can be picked, with why it cannot be used right now if it cannot. */
export function ModelOption({
  model,
  checked,
  onChange,
  problems,
  type = "checkbox",
  name,
}: {
  model: Model;
  checked: boolean;
  onChange: (checked: boolean) => void;
  problems: string[];
  type?: "checkbox" | "radio";
  name?: string;
}) {
  const unavailable = !model.available;
  const noteId = `note-${name ?? "m"}-${model.id}`;
  return (
    <label className="option" data-testid={`option-${model.id}`}>
      <input
        type={type}
        name={name}
        checked={checked && !unavailable}
        disabled={unavailable}
        onChange={(e) => onChange(e.target.checked)}
        aria-describedby={noteId}
      />
      <span className="option-name">{model.id}</span>
      <span id={noteId} className={`option-note${problems.length ? " problem" : ""}`}>
        {problems.length ? <Ticks text={problems.join(" ")} /> : model.loaded ? "Loaded, ready now." : "Not loaded; the first request starts it."}
      </span>
    </label>
  );
}
