#!/usr/bin/env python3
"""Turn document-level Egyptian legal texts into article-level JSONL.

The upstream corpora give you one row per *document* (a whole law, a whole
volume, sometimes a whole book). A legal RAG system needs one row per
*article* ("مادة"), because that is the unit a lawyer cites.

What this script does
---------------------
1. Loads documents from a local parquet / jsonl / json file, from the
   Hugging Face Hub, or from the bundled demo corpus.
2. Finds article headers with layered regular expressions: "المادة (12)",
   "مادة 12-", "مادة (206) :", "[ مادة 216 ]", "مادة 6 مكرر", plus the
   spelled-out ordinals "المادة الاولى" ... "المادة العاشرة" used in the
   enacting decree.
3. Drops in-text cross references ("... المشار اليها فى المادة (139)").
4. Picks the article sequence with a longest-increasing-subsequence pass, so
   a stray forward reference cannot derail the numbering. A document that
   restarts at article 1 (annex, second law) keeps the longer series.
5. Flags articles the text itself marks as repealed ("ملغاة بالقانون رقم ..").
6. Falls back to fixed-size document chunks for documents with no article
   headers at all (court digests, books, encyclopaedias), so the whole corpus
   stays searchable. Those records are marked ``is_document_level: true``.
7. Writes one JSONL record per article plus a stats JSON, so you can judge
   the split quality before trusting it.

Field names live in the CONFIG block below: change them if the upstream
dataset is updated. The defaults are the names observed in
``dataflare/egypt-legal-corpus`` and ``tarekys5/egyptian_legal_v2`` in
December 2026.

Examples
--------
    python src/ingest.py --demo
    python src/ingest.py --input data/raw/corpus.parquet --limit 50
    python src/ingest.py --hf dataflare/egypt-legal-corpus --out data/processed/articles.jsonl
    python src/ingest.py --hf tarekys5/egyptian_legal_v2 --mode qa --out data/processed/qa.jsonl
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from legal_text import (  # noqa: E402
    clean_law_name,
    collapse_ws,
    normalize_unicode,
    law_id,
    law_slug,
    normalize_arabic,
    short_hash,
)

# ---------------------------------------------------------------------------
# CONFIG -- upstream column names. Verify these against the file you actually
# downloaded before trusting a run (see data/README.md).
# ---------------------------------------------------------------------------

# dataflare/egypt-legal-corpus (document level, MIT licence)
LAW_TEXT_FIELD = "text"
LAW_NAME_FIELD = "law_name"
CATEGORIES_FIELD = "categories"
TOKENS_FIELD = "tokens"

# tarekys5/egyptian_legal_v2 (question/answer level, apache-2.0)
QA_QUESTION_FIELD = "instruction"
QA_ANSWER_FIELD = "output"
QA_LEGAL_BASIS_FIELD = "legal_basis"
QA_ARTICLE_LABEL_FIELD = "article"
QA_QUESTION_TYPE_FIELD = "question_type"
QA_CHAPTER_FIELD = "chapter"
QA_IS_HYBRID_FIELD = "is_hybrid"

# Splitter tuning
MIN_ARTICLE_CHARS = 40      # drop header stubs shorter than this ...
REPEAL_WINDOW_CHARS = 220   # how far into an article to look for a repeal note
MAX_ARTICLE_NUMBER = 2000   # guard against page numbers being read as articles
DOC_CHUNK_CHARS = 1800      # fallback chunk size for documents with no headers
DOC_CHUNK_OVERLAP = 200
MIN_ARTICLES_FOR_SPLIT = 3  # fewer headers than this -> treat as a non-law document
MAX_ARTICLE_CHARS = 6000    # an article longer than this is split into parts

# ---------------------------------------------------------------------------
# Article header detection
# ---------------------------------------------------------------------------

_DIGITS = "0-9\u0660-\u0669\u06F0-\u06F9"

# Spelled-out ordinals appear in the enacting decree ("( المادة الثالثة )").
ORDINALS = {
    "الاولى": 1, "الاول": 1, "اولى": 1, "اول": 1,
    "الثانية": 2, "الثانى": 2, "الثانيه": 2, "الثاني": 2,
    "الثالثة": 3, "الثالث": 3, "الثالثه": 3,
    "الرابعة": 4, "الرابع": 4, "الرابعه": 4,
    "الخامسة": 5, "الخامس": 5, "الخامسه": 5,
    "السادسة": 6, "السادس": 6, "السادسه": 6,
    "السابعة": 7, "السابع": 7, "السابعه": 7,
    "الثامنة": 8, "الثامن": 8, "الثامنه": 8,
    "التاسعة": 9, "التاسع": 9, "التاسعه": 9,
    "العاشرة": 10, "العاشر": 10, "العاشره": 10,
}

# Lookup that survives the letter folding done by normalize_arabic
# ("الاولى" -> "الاولي", "الثانية" -> "الثانيه").
ORDINAL_LOOKUP: dict[str, int] = {}
for _word, _value in ORDINALS.items():
    ORDINAL_LOOKUP[_word] = _value
    ORDINAL_LOOKUP[normalize_arabic(_word)] = _value

_NUM = "(?:[%s]{1,4}|%s)" % (_DIGITS, "|".join(ORDINALS))
# "مادة" / "المادة", allowing the tatweel padding used for justification.
_HEAD = "(?:ال)?م[\u0640]{0,3}ادة"
_BOUNDARY_BEFORE = r"(?:^|(?<=[\s0.,؛:\)\]]))"

# (name, regex, strength). Strength 3 = unmistakable header, 2 = strong,
# 1 = weak (a bare "مادة 12" that could also be a cross reference).
ARTICLE_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    (
        "paren_ordinal",
        re.compile(r"\(\s*" + _HEAD + r"\s+(?P<num>" + _NUM + r")\s*\)"),
        3,
    ),
    (
        "dash",
        re.compile(
            _BOUNDARY_BEFORE
            + _HEAD
            + r"\s*[\(\[]?\s*(?P<num>"
            + _NUM
            + r")\s*[\)\]]?\s*[\-\u2013\u2014]"
        ),
        3,
    ),
    (
        "bracket",
        re.compile(r"\[\s*" + _HEAD + r"\s*[\(\[]?\s*(?P<num>" + _NUM + r")\s*[\)\]]?\s*\]"),
        2,
    ),
    (
        "paren_num",
        re.compile(_HEAD + r"\s*[\(\[]\s*(?P<num>" + _NUM + r")\s*[\)\]]"),
        2,
    ),
    (
        "bare",
        re.compile(
            _BOUNDARY_BEFORE
            + _HEAD
            + r"\s+(?P<num>"
            + _NUM
            + r")(?![\d\u0660-\u0669\u06F0-\u06F9])"
        ),
        1,
    ),
]

# Words that introduce a *cross reference*, not a new article.
REFERENCE_CUES = (
    "احكام", "المشار", "حكم", "طبقا", "وفقا", "بشان", "نص", "مقتضى",
    "المواد", "بموجب", "سابقة", "اليها", "اليه", "المنصوص", "المبين",
)

# Repeated articles: "مادة 5 مكرر" (5 bis).
SUFFIX_RE = re.compile(r"\s*(مكرر[ا]?|مكرره)")

REPEAL_PATTERNS = [
    re.compile(r"ملغا[ةه](?:\s+بالقانون\s+رقم\s+[\d\u0660-\u0669]+[^.]{0,40})?"),
    re.compile(r"ملغ[ىي]"),
    re.compile(r"(?:أ|ا)لغيت(?:\s+بالقانون\s+رقم\s+[\d\u0660-\u0669]+)?"),
    re.compile(r"منسوخ[ةه]?"),
    re.compile(r"قضى\s+بعدم\s+دستورية"),
]

HEADING_RE = re.compile(
    r"(?:^|\s)(الكتاب|الباب|الفصل|الفرع|القسم)\s+"
    r"(?:الاول|الاولى|الثانى|الثانية|الثالث|الثالثة|الرابع|الرابعة|الخامس|الخامسة|"
    r"السادس|السادسة|السابع|السابعة|الثامن|الثامنة|التاسع|التاسعة|العاشر|العاشرة|"
    r"[%s]{1,2})" % _DIGITS
)


@dataclass
class Header:
    start: int
    end: int
    number: int
    raw_number: str
    suffix: str | None
    strength: int
    pattern: str


@dataclass
class SplitStats:
    doc_index: int
    law_name: str
    chars: int
    candidates: int = 0
    accepted: int = 0
    rejected_reference: int = 0
    rejected_sequence: int = 0
    rejected_short: int = 0
    numbering_start: int | None = None
    numbering_end: int | None = None
    gaps: int = 0
    repealed: int = 0
    document_level_chunks: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "doc_index": self.doc_index,
            "law_name": self.law_name,
            "chars": self.chars,
            "candidates": self.candidates,
            "accepted": self.accepted,
            "rejected_reference": self.rejected_reference,
            "rejected_sequence": self.rejected_sequence,
            "rejected_short": self.rejected_short,
            "numbering_start": self.numbering_start,
            "numbering_end": self.numbering_end,
            "gaps": self.gaps,
            "repealed": self.repealed,
            "document_level_chunks": self.document_level_chunks,
            "notes": self.notes,
        }


def _to_int(raw: str) -> int | None:
    raw = normalize_arabic(raw)
    if raw.isdigit():
        return int(raw)
    return ORDINAL_LOOKUP.get(raw)


def find_headers(text: str) -> list[Header]:
    """All header candidates, overlaps resolved in favour of stronger patterns."""
    raw: list[Header] = []
    for name, pattern, strength in ARTICLE_PATTERNS:
        for m in pattern.finditer(text):
            number = _to_int(m.group("num"))
            if number is None or number > MAX_ARTICLE_NUMBER:
                continue
            suffix_match = SUFFIX_RE.match(text, m.end())
            raw.append(
                Header(
                    start=m.start(),
                    end=suffix_match.end() if suffix_match else m.end(),
                    number=number,
                    raw_number=m.group("num"),
                    suffix=collapse_ws(suffix_match.group(1)) if suffix_match else None,
                    strength=strength,
                    pattern=name,
                )
            )

    # Strongest first, then earliest, then widest; drop anything overlapping
    # an already accepted span.
    raw.sort(key=lambda h: (-h.strength, h.start, -(h.end - h.start)))
    taken: list[Header] = []
    for cand in raw:
        if any(not (cand.end <= t.start or cand.start >= t.end) for t in taken):
            continue
        taken.append(cand)
    taken.sort(key=lambda h: h.start)
    return taken


def _is_reference(text: str, header: Header, lookback: int = 45) -> bool:
    before = normalize_arabic(text[max(0, header.start - lookback): header.start])
    window = " ".join(before.split()[-4:])
    return any(cue in window for cue in REFERENCE_CUES)


def _longest_increasing(headers: Sequence[Header]) -> list[Header]:
    """Longest strictly increasing run of article numbers, in text order.

    This is what makes the splitter robust: real headers form a long, dense
    increasing run, while a cross reference to article 139 sitting inside
    article 13 breaks the run and loses. Ties are broken in favour of the
    longer run, so an annex that restarts at article 1 cannot win.
    """
    if not headers:
        return []
    tails: list[int] = []       # tails[k] = index into headers of the smallest tail of a run of length k+1
    tail_values: list[int] = []  # parallel: the article number at that tail
    previous = [-1] * len(headers)
    for index, header in enumerate(headers):
        slot = bisect.bisect_left(tail_values, header.number)
        if slot > 0:
            previous[index] = tails[slot - 1]
        if slot == len(tails):
            tails.append(index)
            tail_values.append(header.number)
        else:
            tails[slot] = index
            tail_values[slot] = header.number
    # Reconstruct.
    result: list[Header] = []
    cursor = tails[-1]
    while cursor != -1:
        result.append(headers[cursor])
        cursor = previous[cursor]
    result.reverse()
    return result


def select_headers(
    text: str, headers: Sequence[Header], stats: SplitStats
) -> list[Header]:
    """Pick the article headers that form the document's numbering sequence."""
    stats.candidates = len(headers)

    plain: list[Header] = []
    repeated: list[Header] = []
    for header in headers:
        if header.suffix:
            repeated.append(header)
            continue
        if _is_reference(text, header) and header.strength < 3:
            stats.rejected_reference += 1
            continue
        plain.append(header)

    # One header per article number: keep the strongest, then the earliest.
    best: dict[int, Header] = {}
    for header in plain:
        current = best.get(header.number)
        if current is None or (header.strength, -header.start) > (current.strength, -current.start):
            best[header.number] = header

    ordered = sorted(best.values(), key=lambda h: h.start)
    sequence = _longest_increasing(ordered)
    stats.rejected_sequence += len(ordered) - len(sequence)

    accepted_numbers = {h.number for h in sequence}
    # "مكرر" articles belong to an accepted article number and sit after it.
    for header in repeated:
        if header.number in accepted_numbers:
            sequence.append(header)

    sequence.sort(key=lambda h: h.start)

    if sequence:
        numbers = sorted({h.number for h in sequence})
        stats.numbering_start = numbers[0]
        stats.numbering_end = numbers[-1]
        stats.gaps = (numbers[-1] - numbers[0] + 1) - len(numbers)
    return sequence


def find_headings(text: str) -> list[tuple[int, str]]:
    return [(m.start(), collapse_ws(m.group(0))) for m in HEADING_RE.finditer(text)]


def detect_repeal(article_text: str) -> tuple[bool, str | None]:
    """Look for an explicit repeal note near the start of the article.

    Only the opening window is searched: an article may legitimately talk
    about "إلغاء" a contract in its body without being repealed itself.
    """
    window = article_text[:REPEAL_WINDOW_CHARS]
    for pattern in REPEAL_PATTERNS:
        m = pattern.search(window)
        if m:
            start = max(0, m.start() - 40)
            return True, collapse_ws(window[start: m.end() + 60])
    return False, None


def _base_record(law_name: str, doc_index: int) -> dict:
    return {
        "law_id": law_id(law_name),
        "law_name": clean_law_name(law_name),
        "law_slug": law_slug(law_name),
        "law_name_raw": law_name,
        "source_doc_index": doc_index,
    }


def split_law_into_articles(
    text: str, doc_index: int, law_name: str, stats: SplitStats | None = None
) -> list[dict]:
    """Split one document into article records (pure function, no I/O)."""
    stats = stats or SplitStats(doc_index=doc_index, law_name=law_name, chars=len(text))
    headers = select_headers(text, find_headers(text), stats)
    headings = find_headings(text)

    articles: list[dict] = []
    for position, header in enumerate(headers):
        end = headers[position + 1].start if position + 1 < len(headers) else len(text)
        body = collapse_ws(text[header.end:end].lstrip(" -\u2013\u2014:.\u061b"))
        repealed, evidence = detect_repeal(body)
        # A repealed article is often just "ملغاة بالقانون رقم ..." -- keep it,
        # the citation checker needs to know the article exists and is dead.
        if len(body) < MIN_ARTICLE_CHARS and not repealed:
            stats.rejected_short += 1
            continue

        chapter = None
        for offset, heading in headings:
            if offset > header.start:
                break
            chapter = heading

        if repealed:
            stats.repealed += 1
        stats.accepted += 1

        # OCR sometimes swallows several articles into one huge block; split it
        # so a single citation never carries 50k characters of text.
        parts = _split_long_body(body, MAX_ARTICLE_CHARS)
        for part_index, part in enumerate(parts):
            record = _base_record(law_name, doc_index)
            suffix = "-bis" if header.suffix else ""
            if len(parts) > 1:
                suffix += "-p%d" % (part_index + 1)
            record.update(
                {
                    "article_id": "%s/art-%d%s" % (record["law_slug"], header.number, suffix),
                    "article_number": header.number,
                    "article_number_raw": header.raw_number,
                    "article_suffix": header.suffix,
                    "chapter": chapter,
                    "text": part,
                    "text_chars": len(part),
                    "is_repealed": repealed,
                    "repeal_evidence": evidence,
                    "is_document_level": False,
                    "source": {
                        "header_pattern": header.pattern,
                        "header_strength": header.strength,
                        "char_start": header.start,
                        "char_end": end,
                        "part": part_index + 1 if len(parts) > 1 else None,
                        "parts": len(parts),
                    },
                }
            )
            articles.append(record)
    return articles


def _split_long_body(body: str, limit: int) -> list[str]:
    """Break an over-long article body into sentence-ish parts under ``limit``."""
    if len(body) <= limit:
        return [body]
    parts: list[str] = []
    start = 0
    while start < len(body):
        end = min(len(body), start + limit)
        if end < len(body):
            cut = max(body.rfind(" 0 ", start + limit // 2, end), body.rfind(". ", start + limit // 2, end))
            if cut != -1:
                end = cut + 2
        piece = collapse_ws(body[start:end])
        if piece:
            parts.append(piece)
        start = end
    return parts


def chunk_document(
    text: str, doc_index: int, law_name: str, stats: SplitStats
) -> list[dict]:
    """Fallback: fixed-size chunks for documents with no article headers."""
    chunks: list[dict] = []
    step = max(1, DOC_CHUNK_CHARS - DOC_CHUNK_OVERLAP)
    start = 0
    index = 0
    while start < len(text):
        end = min(len(text), start + DOC_CHUNK_CHARS)
        if end < len(text):
            # Prefer to break on whitespace, not mid-word.
            space = text.rfind(" ", start + int(DOC_CHUNK_CHARS * 0.6), end)
            if space != -1:
                end = space
        body = collapse_ws(text[start:end])
        if len(body) >= MIN_ARTICLE_CHARS:
            record = _base_record(law_name, doc_index)
            record.update(
                {
                    "article_id": "%s/doc-%03d" % (record["law_slug"], index),
                    "article_number": None,
                    "article_number_raw": None,
                    "article_suffix": None,
                    "chapter": None,
                    "text": body,
                    "text_chars": len(body),
                    "is_repealed": False,
                    "repeal_evidence": None,
                    "is_document_level": True,
                    "source": {"header_pattern": None, "header_strength": 0, "char_start": start, "char_end": end},
                }
            )
            chunks.append(record)
            index += 1
        start = end
    stats.document_level_chunks = len(chunks)
    if chunks:
        stats.notes.append("no article headers found: chunked at document level")
    return chunks


# ---------------------------------------------------------------------------
# QA dataset -> eval seeds
# ---------------------------------------------------------------------------

# "القانون المدني ... 2025.مادة (٦٧٥):" / "قانون العقوبات ... 2024.مادة (١٠٢ مكرر)"
# / "قانون التأمينات ... مادة(257): الجزء الثانى:" -- accept a suffix inside the
# brackets and free text after the colon.
QA_LABEL_RE = re.compile(
    r"^(?P<law>.+?)\s*[.:]?\s*"
    + _HEAD
    + r"\s*[\(\[]?\s*(?P<num>"
    + _NUM
    + r")\s*(?:مكرر[ا]?)?\s*[\)\]]?\s*:?\s*(?P<rest>.*)$"
)


def parse_article_label(label: str) -> tuple[str | None, int | None]:
    """Split a QA ``article`` label into (law name, article number).

    The label looks like ``"القانون المدني المصري ... حتى 2025.مادة (٦٧٥):"``.
    """
    if not label:
        return None, None
    # The QA labels sometimes arrive in Arabic presentation forms
    # ("ﻣﺎﺩﺓ(150):"), so NFKC them before matching.
    m = QA_LABEL_RE.match(collapse_ws(normalize_unicode(str(label))))
    if not m:
        return None, None
    law = clean_law_name(m.group("law").rstrip(" .:،"))
    return law, _to_int(m.group("num"))


def qa_record(row: dict, index: int) -> dict:
    law, number = parse_article_label(row.get(QA_ARTICLE_LABEL_FIELD))
    return {
        "qa_id": "qa-%05d" % index,
        "question": collapse_ws(str(row.get(QA_QUESTION_FIELD) or "")),
        "answer": str(row.get(QA_ANSWER_FIELD) or ""),
        "legal_basis": str(row.get(QA_LEGAL_BASIS_FIELD) or ""),
        "article_label": row.get(QA_ARTICLE_LABEL_FIELD),
        "law_name": law,
        "article_number": number,
        "question_type": row.get(QA_QUESTION_TYPE_FIELD),
        "chapter": row.get(QA_CHAPTER_FIELD),
        "is_hybrid": bool(row.get(QA_IS_HYBRID_FIELD)),
    }


# ---------------------------------------------------------------------------
# Loading / writing
# ---------------------------------------------------------------------------

def load_rows(path: str, limit: int | None = None) -> list[dict]:
    """Read parquet / jsonl / json into a list of dicts."""
    if not os.path.exists(path):
        raise SystemExit("input file not found: %s" % path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet":
        import pandas as pd  # local import: only needed for parquet

        frame = pd.read_parquet(path)
        if limit:
            frame = frame.head(limit)
        rows = frame.to_dict(orient="records")
    elif ext in (".jsonl", ".ndjson"):
        rows = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
                    if limit and len(rows) >= limit:
                        break
    elif ext == ".json":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        rows = data if isinstance(data, list) else [data]
        if limit:
            rows = rows[:limit]
    else:
        raise SystemExit("unsupported input format: %s (use .parquet, .jsonl or .json)" % ext)
    return rows


def load_hf(dataset: str, split: str = "train", limit: int | None = None) -> list[dict]:
    """Load a Hugging Face dataset (needs ``datasets`` and network access)."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "the 'datasets' package is required for --hf. Install it "
            "(pip install datasets) or download the parquet file yourself and "
            "use --input. See data/README.md."
        )
    ds = load_dataset(dataset, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [dict(row) for row in ds]


def iter_article_records(
    rows: Iterable[dict],
    stats_out: list[dict] | None = None,
    doc_fallback: bool = True,
) -> Iterator[dict]:
    seen_hashes: set[str] = set()
    # The same law can appear twice in the corpus (two OCR editions). Article
    # ids must stay unique because the citation checker looks them up, so a
    # repeated id gets a "-v2", "-v3" suffix in input order.
    id_counts: dict[str, int] = {}
    for index, row in enumerate(rows):
        law_name = row.get(LAW_NAME_FIELD) or row.get("law") or "غير_مسمى"
        text = row.get(LAW_TEXT_FIELD) or ""
        if not isinstance(text, str) or len(text) < MIN_ARTICLE_CHARS:
            continue

        digest = short_hash(normalize_arabic(text), 16)
        if digest in seen_hashes:
            if stats_out is not None:
                stats_out.append(
                    SplitStats(
                        doc_index=index,
                        law_name=str(law_name),
                        chars=len(text),
                        notes=["duplicate document skipped"],
                    ).as_dict()
                )
            continue
        seen_hashes.add(digest)

        stats = SplitStats(doc_index=index, law_name=str(law_name), chars=len(text))
        articles = split_law_into_articles(text, index, str(law_name), stats)
        if doc_fallback and len(articles) < MIN_ARTICLES_FOR_SPLIT:
            # Too few headers to call this a law document (a digest, a book, a
            # volume of rulings): keep the text as document-level chunks.
            if articles:
                stats.notes.append(
                    "only %d article header(s): fell back to document chunks" % len(articles)
                )
                stats.accepted = 0
                stats.repealed = 0
                stats.numbering_start = stats.numbering_end = None
                stats.gaps = 0
            articles = chunk_document(text, index, str(law_name), stats)

        categories = row.get(CATEGORIES_FIELD)
        if isinstance(categories, (list, tuple)):
            category_list = [str(c) for c in categories]
        elif categories is not None:
            category_list = [str(categories)]
        else:
            category_list = []

        for article in articles:
            article["categories"] = category_list
            base_id = article["article_id"]
            id_counts[base_id] = id_counts.get(base_id, 0) + 1
            if id_counts[base_id] > 1:
                article["article_id"] = "%s-v%d" % (base_id, id_counts[base_id])
            yield article

        if stats_out is not None:
            stats_out.append(stats.as_dict())


def write_jsonl(path: str, records: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use the bundled synthetic demo corpus (no download)")
    source.add_argument("--input", help="local .parquet / .jsonl / .json file")
    source.add_argument("--hf", help="Hugging Face dataset id, e.g. dataflare/egypt-legal-corpus")
    parser.add_argument("--split", default="train", help="split for --hf (default: train)")
    parser.add_argument(
        "--mode",
        choices=["articles", "qa"],
        default="articles",
        help="articles = law texts -> article chunks; qa = question/answer rows",
    )
    parser.add_argument("--out", default=None, help="output JSONL path")
    parser.add_argument("--stats", default=None, help="optional split-stats JSON path")
    parser.add_argument("--limit", type=int, default=None, help="only read the first N documents")
    parser.add_argument(
        "--no-doc-fallback",
        action="store_true",
        help="drop documents that have no article headers instead of chunking them",
    )
    args = parser.parse_args(argv)

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.demo:
        rows = load_rows(os.path.join(base, "data", "demo", "demo_corpus.jsonl"))
        default_out = os.path.join(base, "data", "processed", "demo_articles.jsonl")
    elif args.input:
        rows = load_rows(args.input, args.limit)
        default_out = os.path.join(base, "data", "processed", "articles.jsonl")
    else:
        rows = load_hf(args.hf, args.split, args.limit)
        default_out = os.path.join(base, "data", "processed", "articles.jsonl")

    out_path = args.out or default_out

    if args.mode == "qa":
        records = [qa_record(row, index) for index, row in enumerate(rows)]
        count = write_jsonl(out_path, records)
        parsed = sum(1 for r in records if r["article_number"] is not None)
        print("wrote %d QA rows to %s (%d with a parsed article label)" % (count, out_path, parsed))
        return 0

    stats_out: list[dict] = []
    count = write_jsonl(
        out_path, iter_article_records(rows, stats_out, doc_fallback=not args.no_doc_fallback)
    )

    docs = len(stats_out)
    split_docs = sum(1 for s in stats_out if s["accepted"] > 0)
    duplicates = sum(1 for s in stats_out if "duplicate document skipped" in s["notes"])
    doc_level = sum(1 for s in stats_out if s["document_level_chunks"] > 0)
    repealed = sum(s["repealed"] for s in stats_out)
    print("documents read        : %d" % docs)
    print("documents with articles: %d" % split_docs)
    print("documents chunked      : %d (no article headers)" % doc_level)
    print("duplicate docs skipped : %d" % duplicates)
    print("records written        : %d" % count)
    print("articles flagged repealed: %d" % repealed)
    print("output: %s" % out_path)

    if args.stats:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats)) or ".", exist_ok=True)
        with open(args.stats, "w", encoding="utf-8") as handle:
            json.dump(
                {"documents": stats_out, "records": count, "generated_by": "src/ingest.py"},
                handle,
                ensure_ascii=False,
                indent=2,
            )
        print("stats: %s" % args.stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
