# Data: where it comes from and how to load it

Two public Hugging Face datasets feed this project. Everything below was
checked against the actual files on **2026-12-22**; dataset cards change, so
re-check the column names before you trust a long run.

| Dataset | What it is | Rows | Licence |
| --- | --- | --- | --- |
| [`dataflare/egypt-legal-corpus`](https://huggingface.co/datasets/dataflare/egypt-legal-corpus) | Egyptian legal texts, **one row per document** (whole law / whole volume) | 2,434 | MIT |
| [`tarekys5/egyptian_legal_v2`](https://huggingface.co/datasets/tarekys5/egyptian_legal_v2) | Arabic legal **question / answer** pairs with the article they rely on | 9,793 train (+516 validation) | apache-2.0 |

---

## 1. `dataflare/egypt-legal-corpus` (the corpus you retrieve from)

Files: `data/train-00000-of-00001.parquet` (~24.9 MB), single `train` split.

Columns, exactly as they appear in the parquet:

| Column | Type | Notes |
| --- | --- | --- |
| `law_name` | string | Derived from the **source filename**, not a canonical law name. 1,997 distinct values. |
| `categories` | list\<string\> | Hierarchical path, e.g. `["الاكواد الجزء الاول", "القانون المدني"]`. |
| `text` | string | The document text. 168 chars to ~341k chars. |
| `tokens` | int64 | Pre-computed `cl100k_base` count; the card reports 25,054,372 tokens in total. |

These four names are the `LAW_TEXT_FIELD`, `LAW_NAME_FIELD`, `CATEGORIES_FIELD`
and `TOKENS_FIELD` constants at the top of `src/ingest.py`.

### Download

```bash
# option A: huggingface-cli
pip install -U huggingface_hub
huggingface-cli download dataflare/egypt-legal-corpus \
    --repo-type dataset --local-dir data/raw/egypt-legal-corpus

# option B: plain HTTP (no auth needed for this dataset)
mkdir -p data/raw/egypt-legal-corpus/data
curl -L -o data/raw/egypt-legal-corpus/data/train-00000-of-00001.parquet \
  https://huggingface.co/datasets/dataflare/egypt-legal-corpus/resolve/main/data/train-00000-of-00001.parquet
```

Then:

```bash
python src/ingest.py --input data/raw/egypt-legal-corpus/data/train-00000-of-00001.parquet \
    --out data/processed/articles.jsonl --stats data/processed/ingest_stats.json
```

Or let the script fetch it: `python src/ingest.py --hf dataflare/egypt-legal-corpus`
(needs `datasets` and network).

### Things you will hit (measured on the real file)

* **It is document-level.** `text` holds a whole law, so you *must* split on
  "المادة" before you can cite anything. That is what `src/ingest.py` does.
* **`law_name` is a filename, not a law name.** Expect typos, underscores,
  duplicate counters (`... قانون العمل المصرى 1`), and placeholders like
  `New Microsoft Word Document`. `clean_law_name()` in `src/legal_text.py`
  tidies the display name only; canonical aliasing is a roadmap item.
* **There are exact duplicate documents.** 349 of the 2,434 rows are byte-equal
  repeats of an earlier row (the same law under two names). `ingest.py`
  de-duplicates on a hash of the normalised text.
* **OCR noise.** The Arabic full stop comes through as a standalone `0`
  (`... المرافق 0 ( المادة الثانية )`), and tatweel padding is common inside
  headers (`مادة` / `مــادة`). The splitter and the sentence splitter both
  account for this.
* **Not everything is a law.** About a third of the rows are court digests,
  books and encyclopaedias with no article headers at all. Those are chunked
  at document level and flagged `is_document_level: true`.
* **Text is undiacritised**, so you can index it as-is; normalisation still
  folds alef/ya/ta-marbuta variants and Arabic-Indic digits.

---

## 2. `tarekys5/egyptian_legal_v2` (question / answer pairs)

Files: `data/train-00000-of-00001.parquet` (9,793 rows) and
`data/validation-00000-of-00001.parquet` (516 rows).

| Column | Type | Notes |
| --- | --- | --- |
| `instruction` | string | The question (24–1,790 chars). |
| `input` | string | Always empty in the train split. |
| `legal_basis` | string | The statutory text the answer rests on. |
| `output` | string | The model-style answer, often with `[الموضوع]` / `[الحكم القانوني]` sections. |
| `question_type` | string | 8 values: Scenario 3,293 · ArticleText 1,991 · DirectQuestion 1,966 · Hypothetical 787 · Explanation 773 · Rights 747 · Duties 157 · Comparison 79. |
| `article` | string | Citation label, e.g. `القانون المدني المصري ... حتى 2025.مادة (٦٧٥):` |
| `chapter` | string | Section path; empty in 2,736 rows. |
| `is_hybrid` | bool | True in only 13 rows. |

```bash
python src/ingest.py --input data/raw/egyptian_legal_v2/data/train-00000-of-00001.parquet \
    --mode qa --out data/processed/qa.jsonl
```

`--mode qa` parses `article` into `law_name` + `article_number` and keeps
`legal_basis` as the reference text. On the train split it parses **9,748 of
9,793** labels; the 45 it cannot parse have no article at all (`الديباجة`,
decisions of the election commission) or use an odd form (`مادة تابع (154)`). Use it to grow the eval set beyond the
10 illustrative questions in `eval/sample_questions.jsonl`.

**Warning before you use it as gold:** the law names in `article` do not match
the `law_name` values in the corpus (`القانون المدني المصري وفقاً لأحدث
التعديلات حتى 2025` vs `القانون المدني`), and the article numbers may follow a
different edition than the text you indexed. Build an alias map and spot-check
before reporting any number from it.

---

## 3. Column names are variables

Every script starts with a CONFIG block holding the field names it reads:

* `src/ingest.py` -- `LAW_TEXT_FIELD`, `LAW_NAME_FIELD`, `CATEGORIES_FIELD`,
  `QA_*_FIELD`
* `src/index.py` -- `ID_FIELD`, `TEXT_FIELD`, `LAW_FIELD`, `NUMBER_FIELD`,
  `REPEALED_FIELD`
* `src/answer.py` -- `MIN_QUOTE_CHARS`, `DEFAULT_K`, `MAX_CITATIONS`
* `src/evaluate.py` -- `DEFAULT_K`

If the upstream schema changes, edit those constants instead of hunting through
the code.

## 4. What is not in this repo

No data files are committed apart from the tiny synthetic demo corpus in
`data/demo/`. Everything else is downloaded or generated:

```
data/raw/         # your downloads (git-ignored)
data/processed/   # ingest output (git-ignored)
index/            # built indexes (git-ignored)
```
