#!/usr/bin/env python3
"""Answer an Arabic legal question with mandatory, verified citations.

Pipeline: retrieve (hybrid search) -> build a prompt that forces the model to
answer *only* from the retrieved articles and to return a JSON block with one
citation per claim -> verify every citation -> refuse if anything fails.

The citation checker is the point of this file. A citation is accepted only if:

1. the ``article_id`` exists in the index;
2. the article is not flagged as repealed;
3. the ``quote`` appears **verbatim** in that article (compared after heavy
   Arabic normalisation, so OCR noise in diacritics/digits does not create a
   false negative, but invented wording still fails);
4. the quote is long enough to mean something (``MIN_QUOTE_CHARS``);
5. the cited article was actually in the retrieved context (optional, on by
   default: it catches an article number that exists in the corpus but was
   never retrieved, i.e. a hallucinated-but-plausible citation).

If any citation fails, the answer is rejected and no legal text is returned.

LLM backends (``--backend`` or ``LEGAL_RAG_LLM``):

* ``offline`` -- no LLM at all. Extractive answer built from the top retrieved
  article, with a verbatim quote. This is the demo/default mode and it is what
  makes the whole pipeline runnable without an API key.
* ``openai`` -- any OpenAI-compatible chat endpoint: set ``OPENAI_API_KEY``,
  optionally ``OPENAI_BASE_URL`` (works for vLLM, LM Studio, Groq, Together,
  OpenRouter ...) and ``LEGAL_RAG_MODEL``.

Examples
--------
    python src/answer.py --index index/demo --question "كام شهر فترة الاختبار؟"
    python src/answer.py --index index/demo --question "..." --backend openai
    python src/answer.py --index index/demo --question "..." --print-prompt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from index import HybridIndex  # noqa: E402
from legal_text import normalize_for_match, tokenize  # noqa: E402

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

DEFAULT_K = 5
MAX_CITATIONS = 3
MIN_QUOTE_CHARS = 30          # a shorter quote cannot support a legal claim
REFUSAL_MESSAGE = "لا يمكن الإجابة بثقة من النصوص المتاحة: لم يجتز الاستشهاد فحص التحقق."

PROMPT_TEMPLATE = """أنت مساعد قانوني مصري. أجب عن السؤال اعتماداً حصراً على النصوص المسترجعة أدناه.

قواعد إلزامية:
1. لا تستخدم أي معلومة من خارج النصوص المسترجعة.
2. كل حكم تذكره يجب أن يُسند إلى مادة، مع اقتباس حرفي من نص المادة.
3. الاقتباس يجب أن يكون نسخة حرفية من النص كما هو، بدون تلخيص أو تعديل.
4. لا تستشهد بمادة ملغاة.
5. إن لم تكف النصوص للإجابة، أعد "answer": null وسبب الرفض.
6. أعد JSON فقط بالصيغة التالية وبدون أي نص إضافي:

{{
  "answer": "نص الإجابة بالعربية",
  "citations": [
    {{"article_id": "...", "law_name": "...", "quote": "اقتباس حرفي من المادة"}}
  ]
}}

السؤال:
{question}

النصوص المسترجعة:
{context}
"""


def format_context(hits: Sequence[dict]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(
            "[article_id: %s]\n[law_name: %s]\n[article_number: %s]\n[is_repealed: %s]\n[text]\n%s"
            % (
                hit["article_id"],
                hit["law_name"],
                hit["article_number"],
                "نعم" if hit["is_repealed"] else "لا",
                hit["text"],
            )
        )
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, hits: Sequence[dict]) -> str:
    return PROMPT_TEMPLATE.format(question=question, context=format_context(hits))


# ---------------------------------------------------------------------------
# Citation verification
# ---------------------------------------------------------------------------

def verify_citations(
    payload: dict,
    article_lookup: dict[str, dict],
    retrieved_ids: set[str] | None = None,
    require_retrieved: bool = True,
) -> dict:
    """Check every citation in ``payload`` against the corpus."""
    citations = payload.get("citations") or []
    results: list[dict] = []
    failures: list[str] = []

    for citation in citations:
        article_id = citation.get("article_id")
        quote = citation.get("quote") or ""
        article = article_lookup.get(article_id)
        entry = {
            "article_id": article_id,
            "law_name": citation.get("law_name"),
            "quote": quote,
            "status": "ok",
        }

        if article is None:
            entry["status"] = "unknown_article"
            failures.append("unknown_article: %s" % article_id)
        elif article.get("is_repealed"):
            entry["status"] = "repealed"
            failures.append("repealed: %s" % article_id)
        elif len(normalize_for_match(quote)) < MIN_QUOTE_CHARS:
            entry["status"] = "quote_too_short"
            failures.append("quote_too_short: %s" % article_id)
        elif normalize_for_match(quote) not in normalize_for_match(article.get("text", "")):
            entry["status"] = "quote_not_found"
            failures.append("quote_not_found: %s" % article_id)
        elif require_retrieved and retrieved_ids is not None and article_id not in retrieved_ids:
            entry["status"] = "not_in_retrieved_context"
            failures.append("not_in_retrieved_context: %s" % article_id)

        if entry["status"] == "ok":
            # Report the law name from the corpus, not from the model.
            entry["law_name"] = article.get("law_name")
        results.append(entry)

    if not results:
        failures.append("no_citations")

    return {
        "verified": not failures,
        "checked": len(results),
        "failures": failures,
        "citations": results,
    }


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

# The OCR behind this corpus renders the Arabic full stop as a standalone
# "0", so a bare "0" token is treated as a sentence break.
_SENTENCE_SPLIT = re.compile(r"\s+0\s+|\s*[.?!؟]\s+|\n+")


def _sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Split article text into sentence spans without altering the text."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_SPLIT.finditer(text):
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def extractive_answer(question: str, hits: Sequence[dict]) -> dict:
    """Offline mode: quote the best-matching sentence of the top article.

    No generation happens here. The quote is a slice of the stored article, so
    it is verbatim by construction; the checker still runs on it.
    """
    question_tokens = set(tokenize(question))
    best: tuple[float, dict, str] | None = None

    for hit in hits:
        if hit["is_repealed"]:
            continue
        text = hit["text"]
        for start, end in _sentences_with_spans(text):
            sentence = text[start:end].strip()
            if len(sentence) < 20:
                continue
            overlap = len(question_tokens & set(tokenize(sentence)))
            if not question_tokens:
                score = 0.0
            else:
                score = overlap / (len(question_tokens) ** 0.5)
            if best is None or score > best[0]:
                best = (score, hit, sentence)

    if best is None:
        return {"answer": None, "citations": [], "mode": "offline", "note": "no usable retrieved article"}

    score, hit, sentence = best
    return {
        "answer": sentence,
        "citations": [
            {
                "article_id": hit["article_id"],
                "law_name": hit["law_name"],
                "quote": sentence,
            }
        ],
        "mode": "offline",
        "note": "extractive answer: the quoted sentence is the retrieved text itself, no LLM was called",
        "match_score": round(score, 3),
    }


def openai_answer(prompt: str) -> dict:
    """Call an OpenAI-compatible chat completion and parse the JSON block."""
    try:
        import requests
    except ImportError:
        raise SystemExit("the 'requests' package is required for --backend openai")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set (needed for --backend openai)")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LEGAL_RAG_MODEL", "gpt-4o-mini")

    response = requests.post(
        base_url + "/chat/completions",
        headers={"Authorization": "Bearer %s" % api_key, "Content-Type": "application/json"},
        json={
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=120,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    payload = extract_json_block(content)
    payload["mode"] = "openai"
    payload["model"] = model
    payload["raw"] = content
    return payload


def extract_json_block(text: str) -> dict:
    """Pull the first JSON object out of a model response."""
    if not text:
        return {"answer": None, "citations": [], "parse_error": "empty response"}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start: end + 1]
    if candidate is None:
        return {"answer": None, "citations": [], "parse_error": "no JSON object found"}
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        return {"answer": None, "citations": [], "parse_error": "invalid JSON: %s" % exc}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    index: HybridIndex,
    backend: str = "offline",
    k: int = DEFAULT_K,
    mode: str = "hybrid",
    require_retrieved: bool = True,
    print_prompt: bool = False,
) -> dict:
    hits = index.search(question, k=k, mode=mode)
    prompt = build_prompt(question, hits)
    if print_prompt:
        print(prompt)
        print("=" * 70)

    if backend == "offline":
        payload = extractive_answer(question, hits)
    elif backend == "openai":
        payload = openai_answer(prompt)
    else:
        raise SystemExit("unknown backend: %s (use offline or openai)" % backend)

    retrieved_ids = {hit["article_id"] for hit in hits}
    verification = verify_citations(
        payload, index.by_id(), retrieved_ids, require_retrieved=require_retrieved
    )

    status = "ok" if verification["verified"] else "rejected"
    result = {
        "question": question,
        "status": status,
        "backend": payload.get("mode", backend),
        "answer": payload.get("answer") if verification["verified"] else None,
        "citations": payload.get("citations") or [],
        "verification": verification,
        "retrieved": [
            {
                "article_id": hit["article_id"],
                "law_name": hit["law_name"],
                "article_number": hit["article_number"],
                "is_repealed": hit["is_repealed"],
                "score": hit["score"],
            }
            for hit in hits
        ],
    }
    if not verification["verified"]:
        result["refusal"] = REFUSAL_MESSAGE
        if payload.get("note"):
            result["note"] = payload["note"]
        if payload.get("parse_error"):
            result["parse_error"] = payload["parse_error"]
    elif payload.get("note"):
        result["note"] = payload["note"]
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index", required=True, help="index directory from src/index.py build")
    parser.add_argument("--question", help="question in Arabic")
    parser.add_argument("--questions-file", help="JSONL with a 'question' field, answered in order")
    parser.add_argument("--backend", default=os.environ.get("LEGAL_RAG_LLM", "offline"),
                        choices=["offline", "openai"])
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    parser.add_argument("--allow-unretrieved", action="store_true",
                        help="do not require citations to come from the retrieved context")
    parser.add_argument("--print-prompt", action="store_true", help="print the prompt before answering")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)

    if not args.question and not args.questions_file:
        raise SystemExit("pass --question or --questions-file")

    index = HybridIndex(args.index)

    if args.question:
        questions = [args.question]
    else:
        questions = []
        with open(args.questions_file, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    questions.append(json.loads(line)["question"])

    for question in questions:
        result = answer_question(
            question,
            index,
            backend=args.backend,
            k=args.k,
            mode=args.mode,
            require_retrieved=not args.allow_unretrieved,
            print_prompt=args.print_prompt,
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            continue
        print("س: %s" % question)
        print("الحالة: %s" % result["status"])
        if result["status"] == "ok":
            print("ج: %s" % result["answer"])
            for citation in result["citations"]:
                print("   [%s] %s" % (citation["article_id"], citation["law_name"]))
                print("   \"%s\"" % citation["quote"])
        else:
            print("مرفوض: %s" % ", ".join(result["verification"]["failures"]))
        print("-" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
