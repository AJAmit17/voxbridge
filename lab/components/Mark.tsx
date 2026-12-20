import type { Mark as MarkKind } from "@/lib/models";

export const MARK_WORDS: Record<MarkKind | "none", string> = {
  native: "Native",
  runtime: "Runtime",
  experimental: "Experimental",
  none: "Not claimed",
};

export const MARK_MEANINGS: Record<MarkKind, string> = {
  native: "the model itself does it",
  runtime: "VoxBridge does it around the model",
  experimental: "works, but not yet trusted",
};

export function Mark({ mark }: { mark: MarkKind | undefined }) {
  const kind = mark ?? "none";
  return (
    <span className="mark" data-mark={kind} title={mark ? MARK_MEANINGS[mark] : "The registry does not list it"}>
      {MARK_WORDS[kind]}
    </span>
  );
}
