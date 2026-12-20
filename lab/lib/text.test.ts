import { describe, expect, it } from "vitest";

import { align, charErrorRate, normalize, wordErrorRate } from "./text";

describe("normalize", () => {
  it("drops case and punctuation, keeps Indic combining marks", () => {
    expect(normalize("Hello, World!")).toBe("hello world");
    expect(normalize("आज मौसम अच्छा है।")).toBe("आज मौसम अच्छा है");
    expect(normalize("ಕೊಡೆ ತೆಗೆದುಕೊಂಡು ಹೋಗಿ.")).toBe("ಕೊಡೆ ತೆಗೆದುಕೊಂಡು ಹೋಗಿ");
  });
});

describe("error rates", () => {
  it("is zero for the same words", () => {
    expect(wordErrorRate("Ask not, what", "ask not what")).toBe(0);
  });

  it("counts substitutions, deletions and insertions", () => {
    expect(wordErrorRate("a b c d", "a x c")).toBe(0.5);
    expect(wordErrorRate("a b", "a b c")).toBe(0.5);
    expect(wordErrorRate("", "a")).toBeNull();
  });

  it("aligns words for display", () => {
    expect(align(["a", "b", "c"], ["a", "x", "c", "d"]).map((o) => o.kind)).toEqual(["equal", "substitute", "equal", "insert"]);
    expect(align(["a", "b"], ["b"]).map((o) => o.kind)).toEqual(["delete", "equal"]);
  });

  it("measures characters without spaces", () => {
    expect(charErrorRate("ab cd", "abcd")).toBe(0);
    expect(charErrorRate("abcd", "abed")).toBe(0.25);
  });
});
