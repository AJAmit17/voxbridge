"""One text normalisation per language, applied identically to reference and hypothesis.

The rules are written out in `RULES` so the report carries them in words beside the numbers.
"""

import unicodedata

# Characters with no visible form that only change how text is shaped or wrapped: zero-width
# space, non-joiner and joiner, word joiner, byte-order mark, soft hyphen.
INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
# Deleted rather than turned into a space, so "don't" and "dont" agree.
APOSTROPHES = frozenset("'\u2019\u02bc")
# Malayalam writes a chillu either as one atomic letter (Unicode 5.1 on) or as consonant + virama
# + ZWJ. Both are the same letter; the atomic form is kept.
MALAYALAM_CHILLU = {
    "\u0d23\u0d4d\u200d": "\u0d7a",  # ണ് + ZWJ -> ൺ
    "\u0d28\u0d4d\u200d": "\u0d7b",  # ന് + ZWJ -> ൻ
    "\u0d30\u0d4d\u200d": "\u0d7c",  # ര് + ZWJ -> ർ
    "\u0d32\u0d4d\u200d": "\u0d7d",  # ല് + ZWJ -> ൽ
    "\u0d33\u0d4d\u200d": "\u0d7e",  # ള് + ZWJ -> ൾ
    "\u0d15\u0d4d\u200d": "\u0d7f",  # ക് + ZWJ -> ൿ
}
NUKTA, CANDRABINDU, ANUSVARA = "\u093c", "\u0901", "\u0902"
# Each language's own script, as code-point ranges, for the foreign-script rate.
LATIN = ((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F))
SCRIPTS = {
    "hi": ((0x900, 0x97F), (0xA8E0, 0xA8FF)),  # Devanagari and its extension
    "kn": ((0xC80, 0xCFF),),
    "ta": ((0xB80, 0xBFF),),
    "te": ((0xC00, 0xC7F),),
    "ml": ((0xD00, 0xD7F),),
    "en": LATIN,
}

COMMON = (
    "Unicode NFC; delete zero-width space, zero-width non-joiner, zero-width joiner, word "
    "joiner, byte-order mark and soft hyphen; delete apostrophes (' and U+2019, U+02BC); every "
    "other punctuation, symbol and non-decimal number character (Unicode categories P*, S*, "
    "No; this includes the danda and double danda) becomes a space; decimal digits of any "
    "numeral system become ASCII 0-9; letters are lower-cased (only Latin letters have case "
    "here); whitespace runs collapse to one space; NFC again. Combining marks (vowel signs, "
    "virama, nukta, anusvara) are kept as written unless a language's own rule says "
    "otherwise. Utterances whose reference contains a "
    "digit are left out of the pool before selection, for every model alike."
)
RULES = {
    "hi": COMMON
    + " Hindi: the nukta is removed (ज़ and ज, फ़ and फ agree) and candrabindu becomes "
    "anusvara (हालाँकि and हालांकि agree): both pairs are accepted spellings of the same "
    "word, FLEURS' references use the first form and recognisers often write the second.",
    "kn": COMMON,
    "ta": COMMON,
    "te": COMMON,
    "ml": COMMON
    + " Malayalam: a chillu written as consonant + virama + ZWJ becomes the "
    "atomic chillu letter (U+0D7A-U+0D7F) before zero-width characters are deleted.",
    "en": COMMON
    + " English: no spelling standardisation (British and American spellings "
    "differ), no contraction expansion.",
}


# ponytail: no Whisper-style English normaliser (British/American spellings, contractions,
# spelled-out numbers); English error rates keep that spelling-variant noise.
def normalize(text: str, language: str) -> str:
    text = unicodedata.normalize("NFC", text)
    if language == "ml":
        for joined, atomic in MALAYALAM_CHILLU.items():
            text = text.replace(joined, atomic)
    if language == "hi":
        # NFD first: NFC keeps some nukta letters (ऩ ऱ ऴ) precomposed.
        text = unicodedata.normalize("NFD", text).replace(NUKTA, "")
        text = text.replace(CANDRABINDU, ANUSVARA)
    text = text.translate(INVISIBLE)
    out = []
    for ch in text:
        category = unicodedata.category(ch)
        if ch in APOSTROPHES:
            continue
        if category == "Nd":
            out.append(str(unicodedata.decimal(ch)))
        elif category[0] in "PSZ" or category in ("No", "Cc"):
            out.append(" ")
        else:
            out.append(ch.lower())
    return unicodedata.normalize("NFC", " ".join("".join(out).split()))


def raw(text: str) -> str:
    """The unnormalised form scored as `*_raw`: NFC and collapsed whitespace only."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def foreign_script_rate(text: str, language: str) -> float | None:
    """Share of letters and marks outside the language's own script; None with none at all."""
    ranges = SCRIPTS.get(language)
    if ranges is None:
        return None
    letters = [ord(c) for c in text if unicodedata.category(c)[0] in "LM"]
    if not letters:
        return None
    foreign = sum(not any(lo <= c <= hi for lo, hi in ranges) for c in letters)
    return foreign / len(letters)
