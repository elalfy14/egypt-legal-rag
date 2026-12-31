#!/usr/bin/env python3
"""Small retrieval + citation evaluation harness.

It answers a fixed list of questions and reports:

* **hit@k** -- did the gold article appear in the top k?
* **MRR**  -- mean reciprocal rank of the first correct article (0 if absent).
* **citation accuracy** -- the share of questions where the final answer's
  verified citations include the gold article *and* every citation passed the
  checker. This is stricter than hit@k: retrieving the right article but
  quoting it badly still counts as a miss.
* **verified rate** -- the share of answers the citation checker accepted at
  all (a system that refuses everything scores 0 here, so read it next to
  citation accuracy).

The question file is JSONL, one object per line:

    {"question": "...", "law_name": "...", "article_number": 12, "note": "..."}
    {"question": "...", "article_id": "قانون_العمل/art-12"}

Gold articles are matched by ``article_id`` when given, otherwise by
``law_name`` + ``article_number`` (the law name is compared after Arabic
normalisation, exact first, then substring). Questions whose gold article
cannot be found in the index are reported as ``unresolved`` and left out of the
metrics, so a stale eval set cannot quietly depress the score.

Examples
--------
    python src/evaluate.py --index index/demo --questions eval/demo_questions.jsonl
    python src/evaluate.py --index index/full --questions eval/sample_questions.jsonl --k 5
    python src/evaluate.py --index index/demo --questions eval/demo_questions.jsonl --modes bm25,hybrid --out eval/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from answer import answer_question  # noqa: E402
from index import HybridIndex  # noqa: E402
from legal_text import normalize_for_match  # noqa: E402

DEFAULT_K = 5


def load_questions(path: str) -> list[dict]:
    questions: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def resolve_gold(question: dict, index: HybridIndex) -> list[str]:
    """Map a question's gold label to article ids present in the index."""
    if question.get("article_id"):
        article_id = question["article_id"]
        return [article_id] if index.get(article_id) else []

    law = question.get("law_name")
    number = question.get("article_number")
    if law is None or number is None:
        return []

    target_law = normalize_for_match(str(law))
    matches: list[str] = []
    for article in index.articles:
        if article.get("article_number") != int(number):
            continue
        candidate = normalize_for_match(str(article.get("law_name", "")))
        if candidate == target_law or target_law in candidate or candidate in target_law:
            matches.append(article["article_id"])
    return matches


def evaluate(
    index: HybridIndex,
    questions: list[dict],
    modes: Sequence[str] = ("bm25", "hybrid"),
    k: int = DEFAULT_K,
    backend: str = "offline",
) -> dict:
    rows: list[dict] = []
    summary: dict[str, dict] = {
        mode: {"hit@1": 0, "hit@3": 0, "hit@k": 0, "mrr_sum": 0.0, "n": 0,
               "citation_correct": 0, "verified": 0}
        for mode in modes
    }
    unresolved: list[dict] = []

    for question in questions:
        gold_ids = resolve_gold(question, index)
        if not gold_ids:
            unresolved.append(
                {
                    "question": question.get("question"),
                    "law_name": question.get("law_name"),
                    "article_number": question.get("article_number"),
                }
            )
            continue

        row = {
            "question": question.get("question"),
            "gold": gold_ids,
            "note": question.get("note"),
            "per_mode": {},
        }

        for mode in modes:
            hits = index.search(question["question"], k=max(k, 5), mode=mode)
            ranked_ids = [hit["article_id"] for hit in hits]
            rank = next((i + 1 for i, aid in enumerate(ranked_ids) if aid in gold_ids), None)

            stats = summary[mode]
            stats["n"] += 1
            if rank == 1:
                stats["hit@1"] += 1
            if rank and rank <= 3:
                stats["hit@3"] += 1
            if rank and rank <= k:
                stats["hit@k"] += 1
            stats["mrr_sum"] += (1.0 / rank) if rank else 0.0

            answer = answer_question(question["question"], index, backend=backend, k=k, mode=mode)
            cited = [c["article_id"] for c in answer["verification"]["citations"] if c["status"] == "ok"]
            verified = bool(answer["verification"]["verified"])
            citation_correct = verified and any(aid in gold_ids for aid in cited)
            if verified:
                stats["verified"] += 1
            if citation_correct:
                stats["citation_correct"] += 1

            row["per_mode"][mode] = {
                "rank": rank,
                "hit_at_k": bool(rank and rank <= k),
                "answer_status": answer["status"],
                "cited": cited,
                "citation_correct": citation_correct,
                "failures": answer["verification"]["failures"],
                "top_hit": ranked_ids[0] if ranked_ids else None,
            }
        rows.append(row)

    for mode, stats in summary.items():
        n = stats["n"] or 1
        stats["hit@1"] = round(stats["hit@1"] / n, 3)
        stats["hit@3"] = round(stats["hit@3"] / n, 3)
        stats["hit@k"] = round(stats["hit@k"] / n, 3)
        stats["mrr"] = round(stats["mrr_sum"] / n, 3)
        stats["citation_accuracy"] = round(stats["citation_correct"] / n, 3)
        stats["verified_rate"] = round(stats["verified"] / n, 3)
        del stats["mrr_sum"]

    return {
        "k": k,
        "questions": len(questions),
        "resolved": len(rows),
        "unresolved": unresolved,
        "summary": summary,
        "rows": rows,
    }


def print_report(result: dict) -> None:
    print("questions: %d   resolved: %d   k=%d" % (result["questions"], result["resolved"], result["k"]))
    if result["unresolved"]:
        print("unresolved (gold article not in index): %d" % len(result["unresolved"]))
        for item in result["unresolved"][:5]:
            print("   - %s ... (%s art.%s)" % (str(item["question"])[:50], item["law_name"], item["article_number"]))
    print()

    modes = list(result["summary"].keys())
    header = "mode     " + "".join(
        "%-12s" % key for key in ("hit@1", "hit@3", "hit@%d" % result["k"], "MRR", "citation", "verified")
    )
    print(header)
    print("-" * len(header))
    for mode in modes:
        stats = result["summary"][mode]
        print(
            "%-9s%-12.3f%-12.3f%-12.3f%-12.3f%-12.3f%-12.3f"
            % (
                mode,
                stats["hit@1"],
                stats["hit@3"],
                stats["hit@k"],
                stats["mrr"],
                stats["citation_accuracy"],
                stats["verified_rate"],
            )
        )
    print()

    print("per-question rank (lower is better, '-' = not retrieved):")
    for index, row in enumerate(result["rows"], start=1):
        ranks = "  ".join(
            "%s=%s" % (mode, row["per_mode"][mode]["rank"] or "-") for mode in modes
        )
        first_mode = modes[0]
        mark = "OK " if row["per_mode"][first_mode]["citation_correct"] else "MISS"
        print("  %2d. %s  %-28s %s" % (index, mark, ranks, str(row["question"])[:60]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index", required=True)
    parser.add_argument("--questions", required=True, help="JSONL question file")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--modes", default="bm25,hybrid", help="comma-separated: bm25,dense,hybrid")
    parser.add_argument("--backend", default="offline", choices=["offline", "openai"])
    parser.add_argument("--out", help="write full results as JSON here")
    args = parser.parse_args(argv)

    index = HybridIndex(args.index)
    questions = load_questions(args.questions)
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]

    result = evaluate(index, questions, modes=modes, k=args.k, backend=args.backend)
    result["index_meta"] = {
        "count": index.meta.get("count"),
        "embed_backend": index.meta.get("embed_backend"),
        "model_name": index.meta.get("model_name"),
        "bm25_backend": index.meta.get("bm25_backend"),
    }
    print_report(result)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print("\nfull results: %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
