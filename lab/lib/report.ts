// The benchmark tool's `report.json`, read leniently: the shape is young, so a missing optional
// field shows as a dash rather than failing the page. Only the row identity (model, language)
// is required of a row; a row without it is dropped with a warning.

/** The project's rule: fewer utterances than this per language is too small to compare models. */
export const MIN_UTTERANCES = 200;

export interface Hardware {
  machine?: string;
  chip?: string;
  memory_gb?: number;
  os?: string;
}

export interface SttRow {
  model: string;
  model_revision?: string;
  dataset?: string;
  dataset_revision?: string;
  split?: string;
  language: string;
  utterances?: number;
  excluded?: number;
  subset?: string;
  wer?: number;
  cer?: number;
  real_time_factor?: number;
}

export interface TtsRow {
  model: string;
  model_revision?: string;
  language: string;
  voice?: string;
  utterances?: number;
  text_source?: string;
  time_to_first_audio_ms?: { p50?: number; p95?: number };
  real_time_factor?: number;
  round_trip_model?: string;
  round_trip_wer?: number;
  round_trip_cer?: number;
}

export interface MemoryRow {
  model: string;
  idle_mb?: number;
  loaded_mb?: number;
  peak_mb?: number;
}

export interface Report {
  schema?: number;
  created?: string;
  hardware: Hardware;
  voxbridge: { commit?: string; features: string[] };
  normalization: Record<string, string>;
  stt: SttRow[];
  tts: TtsRow[];
  memory: MemoryRow[];
}

export interface Parsed {
  report: Report;
  warnings: string[];
}

export class ReportError extends Error {}

type Obj = Record<string, unknown>;

function obj(value: unknown): Obj {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Obj) : {};
}
function str(value: unknown): string | undefined {
  return typeof value === "string" && value !== "" ? value : undefined;
}
function num(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}
function rows(value: unknown, section: string, warnings: string[]): Obj[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) {
    warnings.push(`\`${section}\` is not a list; it is left out.`);
    return [];
  }
  return value.map(obj);
}

export function parseReport(raw: unknown): Parsed {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new ReportError("The report is not a JSON object.");
  }
  const r = raw as Obj;
  const warnings: string[] = [];
  const schema = num(r.schema);
  if (schema !== 1) {
    warnings.push(
      schema === undefined
        ? "The report names no schema version; reading it as version 1."
        : `The report is schema ${schema}; the Lab knows version 1 and shows the fields it recognises.`,
    );
  }

  let dropped = 0;
  const keep = <T,>(row: T | null): row is T => {
    if (row === null) dropped++;
    return row !== null;
  };

  const stt = rows(r.stt, "stt", warnings)
    .map((s): SttRow | null => {
      const model = str(s.model);
      const language = str(s.language);
      if (!model || !language) return null;
      return {
        model,
        language,
        model_revision: str(s.model_revision),
        dataset: str(s.dataset),
        dataset_revision: str(s.dataset_revision),
        split: str(s.split),
        utterances: num(s.utterances),
        excluded: num(s.excluded),
        subset: str(s.subset),
        wer: num(s.wer),
        cer: num(s.cer),
        real_time_factor: num(s.real_time_factor),
      };
    })
    .filter(keep);

  const tts = rows(r.tts, "tts", warnings)
    .map((t): TtsRow | null => {
      const model = str(t.model);
      const language = str(t.language);
      if (!model || !language) return null;
      const ttfa = obj(t.time_to_first_audio_ms);
      return {
        model,
        language,
        model_revision: str(t.model_revision),
        voice: str(t.voice),
        utterances: num(t.utterances),
        text_source: str(t.text_source),
        time_to_first_audio_ms:
          t.time_to_first_audio_ms === undefined ? undefined : { p50: num(ttfa.p50), p95: num(ttfa.p95) },
        real_time_factor: num(t.real_time_factor),
        round_trip_model: str(t.round_trip_model),
        round_trip_wer: num(t.round_trip_wer),
        round_trip_cer: num(t.round_trip_cer),
      };
    })
    .filter(keep);

  const memory = rows(r.memory, "memory", warnings)
    .map((m): MemoryRow | null => {
      const model = str(m.model);
      if (!model) return null;
      return { model, idle_mb: num(m.idle_mb), loaded_mb: num(m.loaded_mb), peak_mb: num(m.peak_mb) };
    })
    .filter(keep);

  if (dropped > 0) {
    warnings.push(`${dropped} row${dropped === 1 ? "" : "s"} without a model or language ${dropped === 1 ? "was" : "were"} left out.`);
  }

  const hardware = obj(r.hardware);
  const voxbridge = obj(r.voxbridge);
  const normalization: Record<string, string> = {};
  for (const [language, rule] of Object.entries(obj(r.normalization))) {
    if (typeof rule === "string") normalization[language] = rule;
  }

  return {
    warnings,
    report: {
      schema,
      created: str(r.created),
      hardware: {
        machine: str(hardware.machine),
        chip: str(hardware.chip),
        memory_gb: num(hardware.memory_gb),
        os: str(hardware.os),
      },
      voxbridge: {
        commit: str(voxbridge.commit),
        features: Array.isArray(voxbridge.features) ? voxbridge.features.filter((f): f is string => typeof f === "string") : [],
      },
      normalization,
      stt,
      tts,
      memory,
    },
  };
}

/** Whether a row has enough utterances to stand beside another in a comparison. */
export function largeEnough(utterances: number | undefined): boolean {
  return utterances !== undefined && utterances >= MIN_UTTERANCES;
}

export interface LanguageGroup<T> {
  language: string;
  rows: T[];
  /** Rows measured on different data (dataset, revision, split or subset), so not like for like. */
  mixedData: boolean;
}

/**
 * Rows grouped by language, languages in first-seen order and models alphabetical within each:
 * never ordered by score, so the table does not rank.
 */
export function byLanguage<T extends { language: string; model: string }>(
  list: T[],
  dataKey: (row: T) => string = () => "",
): LanguageGroup<T>[] {
  const groups = new Map<string, T[]>();
  for (const row of list) {
    const group = groups.get(row.language) ?? [];
    group.push(row);
    groups.set(row.language, group);
  }
  return [...groups].map(([language, rows]) => ({
    language,
    rows: [...rows].sort((a, b) => a.model.localeCompare(b.model)),
    mixedData: new Set(rows.map(dataKey)).size > 1,
  }));
}

export function sttDataKey(row: SttRow): string {
  return [row.dataset, row.dataset_revision, row.split, row.subset].join("|");
}

export function ttsDataKey(row: TtsRow): string {
  return [row.text_source, row.round_trip_model].join("|");
}

/**
 * Whether a report was marked by its writer as illustrative rather than measured. The benchmark
 * tool marks its sample with a non-empty `sample` string saying so.
 */
export function markedAsSample(raw: unknown): boolean {
  const r = obj(raw);
  return r.sample === true || (typeof r.sample === "string" && r.sample.trim() !== "") || r.illustrative === true;
}
