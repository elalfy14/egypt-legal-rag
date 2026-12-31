"""Arabic text helpers shared by the pipeline.

Standard library only. Every other module imports from here so that
ingest / index / answer / evaluate normalise text the same way.

Two levels of normalisation are provided on purpose:

* ``normalize_arabic``  -- light. Used for indexing and tokenising. Keeps the
  words readable so BM25 statistics still make sense.
* ``normalize_for_match`` -- heavy. Used by the citation checker to decide
  whether a quoted sentence really appears in an article. It throws away
  diacritics, tatweel, punctuation, hamza/alef variants, ta-marbuta and digit
  forms, so an OCR quirk cannot make a genuine quote look invented.

Nothing here rewrites the stored article text: quotes must stay verbatim, so
the heavy normaliser is only ever applied to *copies* used for comparison.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

TATWEEL = "\u0640"

# Harakat, Quranic marks, superscript alef and the like.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u08D3-\u08FF]")

# Arabic-Indic (٠-٩) and Eastern Arabic-Indic (۰-۹) digits -> ASCII.
_DIGIT_FOLD = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

# Letter variants that OCR and keyboards mix freely in Arabic legal text.
_LETTER_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
        "ﻻ": "لا",
        "ﻷ": "لا",
        "ﻹ": "لا",
        "ﻵ": "لا",
    }
)

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)
# Arabic punctuation lives inside the Arabic Unicode block, so it has to be
# removed explicitly: otherwise "عامل؟" is a different token from "عامل".
_ARABIC_PUNCT = re.compile(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4]")
_TOKEN_SPLIT = re.compile(r"[^\w\u0621-\u063A\u0641-\u064A\u0660-\u0669]+", re.UNICODE)

# Words that carry no retrieval signal in Arabic legal text.
STOPWORDS = frozenset(
    """
    في من على الى إلى عن مع او أو و ثم قد كان كانت يكون تكون هذا هذه ذلك تلك
    التى التي الذي الذين ما لا لم لن ان أن إن اذا إذا كل بعض بين بعد قبل عند
    هو هي هم نحن انت أنت كما حتى اما أما الا إلا غير حيث وقد فان فإن
    """.split()
)


def normalize_unicode(text: str) -> str:
    """NFKC only: map Arabic presentation forms back to normal letters."""
    return unicodedata.normalize("NFKC", text or "")


def fold_digits(text: str) -> str:
    """Convert Arabic-Indic digits to ASCII digits."""
    return text.translate(_DIGIT_FOLD)


def strip_diacritics(text: str) -> str:
    """Remove harakat and tatweel (kashida) used for justification."""
    return _DIACRITICS.sub("", text.replace(TATWEEL, ""))


def collapse_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def normalize_arabic(text: str) -> str:
    """Light normalisation: digits, diacritics, letter variants, whitespace.

    NFKC first: PDF extraction often leaves Arabic presentation forms
    ("ﻣﺎﺩﺓ" instead of "مادة"), which NFKC maps back to the normal letters.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = fold_digits(text)
    text = strip_diacritics(text)
    text = text.translate(_LETTER_FOLD)
    return collapse_ws(text)


def normalize_for_match(text: str) -> str:
    """Heavy normalisation used only for quote containment checks."""
    if not text:
        return ""
    text = normalize_arabic(text)
    text = _PUNCT.sub(" ", text)
    return collapse_ws(text)


_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ل", "ك")


def light_stem(token: str) -> str:
    """Very light Arabic stemming: strip the article and a few prefixes.

    "الاجازة" and "اجازة" must land on the same term, otherwise BM25 treats a
    question phrased with the definite article as a different word. No suffix
    stripping: over-stemming Arabic legal terms loses more than it gains.
    """
    for prefix in _PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix):]
    return token


def tokenize(text: str, drop_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenise Arabic text for BM25."""
    norm = _ARABIC_PUNCT.sub(" ", normalize_arabic(text))
    tokens = [t for t in _TOKEN_SPLIT.split(norm) if t]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [light_stem(t) for t in tokens]
    # Single letters carry no signal; keep everything else.
    return [t for t in tokens if len(t) > 1]


def short_hash(text: str, length: int = 8) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def clean_law_name(name: str) -> str:
    """Turn the corpus' filename-derived ``law_name`` into something readable.

    The upstream corpus builds this field from PDF filenames, so it contains
    underscores, doubled spaces and leftover duplicate markers such as a
    trailing " 1". This only cleans the *display* name; it does not try to
    canonicalise two spellings of the same law (see data/README.md).
    """
    if not name:
        return "غير_مسمى"
    name = str(name).replace("_", " ")
    name = collapse_ws(name)
    # Trailing duplicate counter added by the corpus export ("... المصرى 1").
    name = re.sub(r"\s+\d{1,2}$", "", name)
    return name or "غير_مسمى"


def law_slug(name: str, max_len: int = 60) -> str:
    """Readable, filesystem-safe identifier derived from a law name."""
    cleaned = clean_law_name(name).replace(" ", "_")
    cleaned = _PUNCT.sub("", cleaned)
    return cleaned[:max_len] or "law"


def law_id(name: str) -> str:
    """Stable short id for a law, independent of display formatting."""
    return "law-" + short_hash(normalize_arabic(clean_law_name(name)))
