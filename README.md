# Egyptian Legal Advisor — Arabic Legal RAG with Article-Level Citations

An agentic-ready retrieval system for Egyptian legislation. It reads public
Egyptian legal corpora, cuts every document into **articles** (the unit a
lawyer actually cites), builds a hybrid index over them, and answers Arabic
legal questions with citations that are checked against the source text before
they are shown.

The rule the whole design hangs on: **no answer without a verifiable quote.**
If the quote is not found verbatim in the cited article, or the article is
repealed, the answer is refused.

It runs end to end today, on the demo corpus and on the real datasets: ingest,
index, answer with checked citations, evaluate. The roadmap at the bottom lists
what is still open.

---

## What is in the box

```
egypt-legal-rag/
├── README.md                     this file
├── requirements.txt
├── data/
│   ├── README.md                 dataset fields, download steps, gotchas
│   ├── demo/demo_corpus.jsonl    tiny synthetic corpus (no download needed)
│   └── processed/                ingest output (generated)
├── eval/
│   ├── demo_questions.jsonl      5 questions on the demo corpus
│   └── sample_questions.jsonl    10 illustrative questions on Labour Law 12/2003
├── notebooks/
│   └── legal_rag_demo.ipynb      the whole pipeline, cell by cell
└── src/
    ├── legal_text.py             Arabic normalisation, tokenising, law ids
    ├── ingest.py                 documents -> article JSONL
    ├── index.py                  BM25 + dense index, RRF hybrid search
    ├── answer.py                 prompt, LLM backends, citation checker
    └── evaluate.py               hit@k, MRR, citation accuracy
```

## Pipeline

```
parquet / HF hub
      │  src/ingest.py
      ▼
articles.jsonl        one record per مادة: article_id, law_name, article_number,
      │               chapter, text, is_repealed, repeal_evidence
      │  src/index.py
      ▼
index/                articles.jsonl + embeddings.npy + meta.json
      │               BM25 (rank_bm25) + dense (sentence-transformers) + RRF
      │  src/answer.py
      ▼
answer + citations    {"article_id", "law_name", "quote"} -> verified or refused
      │  src/evaluate.py
      ▼
hit@k · MRR · citation accuracy
```

### 1. Article-level ingestion (`src/ingest.py`)

The corpus is document level: one row is a whole law, sometimes a whole volume.
Ingestion finds article headers with layered regexes and keeps the ones that
form the document's numbering:

* `مادة 12-` and `مادة (12) :` and `[ مادة 216 ]`
* `مادة 6 مكرر` (article 6 bis, kept as its own record)
* `( المادة الاولى )` ... `( المادة العاشرة )`, the spelled-out ordinals in the
  enacting decree
* Arabic-Indic digits (`١٢`) and Eastern Arabic-Indic digits (`۱۲`) are folded
  to ASCII before numbering

Three details matter more than the regexes:

* **Cross references are rejected.** `... المشار اليها فى المادة (139) من هذا
  القانون` is a reference, not a new article. Candidates preceded by cues such
  as `احكام`, `المشار`, `طبقا`, `بموجب` are dropped.
* **The numbering sequence wins.** After filtering, a longest-increasing-
  subsequence pass keeps the run of article numbers that actually climbs. A
  stray forward reference cannot derail the split, and a document that restarts
  at article 1 (an annex, a second law in the same file) keeps the longer run.
* **Nothing is thrown away.** Documents with no article headers (court digests,
  books, encyclopaedias) become fixed-size chunks flagged
  `is_document_level: true`, so the whole corpus stays searchable.

Repeal detection looks for an explicit note near the start of the article
(`ملغاة بالقانون رقم 23 لسنة 1992`, `الغيت`, `منسوخ`, `قضى بعدم دستورية`) and
stores the evidence snippet next to the flag. Only the opening window is
searched: an article may discuss cancelling a contract without being repealed.

### 2. Hybrid index (`src/index.py`)

* **BM25** over lightly normalised tokens (alef/ya/ta-marbuta folding, digit
  folding, definite-article stripping so `الاجازة` and `اجازة` match).
  `rank_bm25` when installed, a built-in BM25 with the same formula otherwise.
* **Dense** with `sentence-transformers` and `intfloat/multilingual-e5-small`,
  using the `query:` / `passage:` prefixes the model expects. If
  `sentence-transformers` is not installed, a deterministic hashing vector
  keeps the pipeline runnable, and `meta.json` records
  `"embed_backend": "hash"` so a lexical-only index is never mistaken for a
  semantic one.
* **Fusion** with Reciprocal Rank Fusion (`k = 60`), which needs no score
  calibration between the two retrievers.

BM25 is rebuilt in memory when an index is loaded (seconds for tens of
thousands of articles) instead of being pickled. Embeddings are cached in
`embeddings.npy`.

### 3. Answering with verified citations (`src/answer.py`)

The prompt forces JSON only:

```json
{"answer": "...", "citations": [{"article_id": "...", "law_name": "...", "quote": "..."}]}
```

Then the checker runs. A citation passes only if all of these hold:

1. `article_id` exists in the index;
2. the article is not flagged as repealed;
3. the quote appears **verbatim** in that article (compared after heavy Arabic
   normalisation, so OCR noise in diacritics or digit forms does not create a
   false negative, while invented wording still fails);
4. the quote is at least `MIN_QUOTE_CHARS` (30) characters after normalisation;
5. the cited article was in the retrieved context (on by default, so an article
   number that exists in the corpus but was never retrieved, the classic
   plausible hallucination, is rejected).

Any failure and the answer is refused with the reasons attached. The law name
in the result always comes from the corpus record, never from the model.

**Backends.** `offline` (default) calls no LLM: it quotes the best-matching
sentence of the top retrieved article, which is verbatim by construction, and
is what makes the whole pipeline testable without an API key. `openai` works
with any OpenAI-compatible endpoint (`OPENAI_API_KEY`, `OPENAI_BASE_URL`,
`LEGAL_RAG_MODEL`), so vLLM, LM Studio, Groq or OpenRouter all fit. Adding
another provider means adding one function next to `openai_answer`.

### 4. Evaluation (`src/evaluate.py`)

* `hit@1`, `hit@3`, `hit@5`, `MRR` for retrieval;
* `citation accuracy`: the final answer cites the gold article **and** every
  citation passed the checker (stricter than hit@5, because retrieving the
  right article and quoting it badly still counts as a miss);
* `verified rate`: how often the checker accepted the answer at all.

Gold articles are given as `article_id`, or as `law_name` + `article_number`
and resolved against the index. Questions whose gold article is missing are
reported as `unresolved` and excluded from the metrics.

---

## Quickstart (demo, no downloads, no API key)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # sentence-transformers is optional for the demo

python src/ingest.py --demo              # -> data/processed/demo_articles.jsonl
python src/index.py build --articles data/processed/demo_articles.jsonl --out index/demo
python src/answer.py --index index/demo --question "كام شهر فترة الاختبار؟"
python src/evaluate.py --index index/demo --questions eval/demo_questions.jsonl
```

Or open `notebooks/legal_rag_demo.ipynb`, which runs the same steps one cell at
a time with a short comment before each one.

## Running on the real corpora

```bash
# 1. download (see data/README.md for both options)
huggingface-cli download dataflare/egypt-legal-corpus \
    --repo-type dataset --local-dir data/raw/egypt-legal-corpus

# 2. cut it into articles
python src/ingest.py \
    --input data/raw/egypt-legal-corpus/data/train-00000-of-00001.parquet \
    --out data/processed/articles.jsonl --stats data/processed/ingest_stats.json

# 3. index (this is the slow step: the first run downloads the embedding model)
pip install sentence-transformers
python src/index.py build --articles data/processed/articles.jsonl --out index/full --embed-backend st

# 4. ask and evaluate
python src/answer.py --index index/full --question "كام يوم الإجازة السنوية للعامل؟"
python src/evaluate.py --index index/full --questions eval/sample_questions.jsonl --out eval/results.json
```

Optional: turn the QA dataset into eval seeds with
`python src/ingest.py --hf tarekys5/egyptian_legal_v2 --mode qa --out data/processed/qa.jsonl`.

---

## Design notes

**Why article level.** Document-level chunks cannot be cited: a 100k character
law produces a citation that supports nothing in particular. Article level
makes every citation a specific, quotable unit, and it is what makes the repeal
check possible.

**Why LIS for the numbering.** Greedy left-to-right acceptance breaks the
moment a law cites a future article (`... المشار اليها فى المادة (139)` inside
article 13): everything after the jump is rejected. Longest increasing
subsequence keeps the real sequence and drops the outlier.

**Why RRF.** BM25 scores and cosine similarities live on different scales and
drift with corpus size. Rank fusion needs no tuning and no normalisation.

**Why offline mode exists.** A retrieval plus citation pipeline that can only
be tested with an API key does not get tested. Offline mode exercises the whole
path, including the checker, deterministically.

## Known limitations

* **No real Arabic stemming.** Only prefixes are stripped, so `ساعات` does not
  match `ساعة`. Adding ISRI or a light stemmer is the cheapest recall win.
* **Repeal detection is a heuristic** over the opening 220 characters of an
  article. It catches the explicit notes the corpus contains (188 `ملغى`, 213
  `ملغاة`, 188 `الغيت` occurrences) but it is not a legal status source. Treat
  the flag as a warning, not an authority.
* **Law names are filenames.** 1,997 distinct `law_name` values for 2,434
  documents, with typos and placeholders. Joining the QA dataset's law names to
  corpus laws needs an alias map that does not exist yet.
* **Duplicate laws across documents** are kept (a second copy gets a `-v2`
  suffix on its article ids) instead of being merged.
* **No reranker.** A cross-encoder over the top 50 would likely lift hit@1.
* **No API, no UI, no Docker yet.** This pack is the library and the pipeline.

## Roadmap

1. **Retrieval quality:** Arabic stemmer, cross-encoder reranker, and an
   evaluation set of 60-100 questions built from the QA dataset with a law
   alias map. Publish hit@5 and citation accuracy before and after each change.
2. **Coverage:** raise the share of documents that split into articles (535 of
   2,434 today) by handling multi-column OCR and table-heavy texts; audit a
   sample by hand.
3. **Agentic loop:** retrieve, answer, verify, and on failure re-query with the
   missing concept (the checker already returns machine-readable reasons to
   drive it). Cap the loop and log every hop.
4. **Serving:** FastAPI endpoint (`/ask` returning answer, citations,
   verification), Docker image, and CI that runs the demo eval on every push.
5. **Legal status:** a maintained repeal/amendment table, since article text
   alone cannot tell you whether it is still in force.

## Data and licensing

* `dataflare/egypt-legal-corpus`: MIT. Cite the dataset card if you publish.
* `tarekys5/egyptian_legal_v2`: apache-2.0.
* The demo corpus in `data/demo/` is synthetic, written for this repo, and is
  not law. Do not cite it as legal text.

Nothing here is legal advice. The system quotes statutes; it does not
interpret them.
