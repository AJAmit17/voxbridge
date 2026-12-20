// Comparing a transcript with the text that was spoken, for one round-trip clip. Not a benchmark:
// the benchmark tool applies its own per-language normalisation over hundreds of utterances.

/**
 * Lower case, Unicode NFC, punctuation and symbols (including the danda) turned into spaces.
 * Combining marks are kept: in Indic scripts they are part of the letters.
 */
export function normalize(text: string): string {
  return text
    .normalize("NFC")
    .toLowerCase()
    .replace(/[\p{P}\p{S}]/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

export function words(text: string): string[] {
  const n = normalize(text);
  return n === "" ? [] : n.split(" ");
}

export type Op =
  | { kind: "equal"; ref: string; hyp: string }
  | { kind: "substitute"; ref: string; hyp: string }
  | { kind: "delete"; ref: string }
  | { kind: "insert"; hyp: string };

/** A minimal alignment of `hyp` against `ref` (Levenshtein, substitutions preferred on ties). */
export function align(ref: string[], hyp: string[]): Op[] {
  const rows = ref.length + 1;
  const cols = hyp.length + 1;
  const d = new Uint32Array(rows * cols);
  for (let i = 0; i < rows; i++) d[i * cols] = i;
  for (let j = 0; j < cols; j++) d[j] = j;
  for (let i = 1; i < rows; i++) {
    for (let j = 1; j < cols; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      d[i * cols + j] = Math.min(d[(i - 1) * cols + j - 1] + cost, d[(i - 1) * cols + j] + 1, d[i * cols + j - 1] + 1);
    }
  }
  const ops: Op[] = [];
  let i = ref.length;
  let j = hyp.length;
  while (i > 0 || j > 0) {
    const here = d[i * cols + j];
    if (i > 0 && j > 0 && here === d[(i - 1) * cols + j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
      ops.push({ kind: ref[i - 1] === hyp[j - 1] ? "equal" : "substitute", ref: ref[i - 1], hyp: hyp[j - 1] });
      i--;
      j--;
    } else if (i > 0 && here === d[(i - 1) * cols + j] + 1) {
      ops.push({ kind: "delete", ref: ref[i - 1] });
      i--;
    } else {
      ops.push({ kind: "insert", hyp: hyp[j - 1] });
      j--;
    }
  }
  return ops.reverse();
}

function errorRate(ref: string[], hyp: string[]): number | null {
  if (ref.length === 0) return null;
  return align(ref, hyp).filter((op) => op.kind !== "equal").length / ref.length;
}

/** Word error rate of `hypothesis` against `reference`, or null for an empty reference. */
export function wordErrorRate(reference: string, hypothesis: string): number | null {
  return errorRate(words(reference), words(hypothesis));
}

/** Character error rate over code points of the normalised texts, spaces dropped. */
export function charErrorRate(reference: string, hypothesis: string): number | null {
  const chars = (t: string) => [...normalize(t).replace(/ /g, "")];
  return errorRate(chars(reference), chars(hypothesis));
}
