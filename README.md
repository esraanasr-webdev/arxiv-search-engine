# Mini Academic Information Retrieval Engine

A small search engine for AI research papers, built for the *Intelligent
Information Retrieval* course (M.Sc. in Artificial Intelligence). It indexes 1,488
arXiv titles and abstracts and offers two search modes, in the terminal and in the
browser:

| Mode | Finds | Example |
|---|---|---|
| Boolean | Papers that satisfy AND, OR and NOT | `medical AND image` |
| Phrase | Words next to each other, in order | `deep learning` |

The inverted index, postings intersection, skip pointers, positional index and
phrase matching are implemented in this project, not taken from a ready-made
search engine.

> **Status:** Boolean and phrase search and both required evaluations are complete.
> The optional Semantic mode and its separate evaluation are also complete.

**Public demo:** <https://arxiv-search-engine.vercel.app> offers Boolean, Phrase and Semantic
search. Nothing needs to be installed. See [Demo](#demo).

**Students:** Esraa Nasr, Sama Ahmed<br>
**Instructor:** Assoc. Prof. Ahmed Mohamed Mansour El-Shaer.


## Contents

- [Demo](#demo)
- [Quick start](#quick-start)
- [Project layout](#project-layout)
- [Dataset](#dataset)
- [How it works](#how-it-works)
- [Using the search](#using-the-search)
- [Reproducing the results](#reproducing-the-results)
- [Results and limitations](#results-and-limitations)
- [Semantic search (optional bonus)](#semantic-search-optional-bonus)
- [Deployment on Vercel](#deployment-on-vercel)
- [Tests](#tests)
- [Acknowledgements](#acknowledgements)

## Demo

Open <https://arxiv-search-engine.vercel.app>, choose a mode, type the query and press **Search**.

| Mode | Query | What to expect |
|---|---|---|
| Boolean | `medical AND image` | 127 papers |
| Phrase | `side effects` | Only document 1. Click its title to see the full abstract with "side-effects" highlighted |
| Semantic | `AI methods for detecting diseases from images` | Document 367 first, cosine similarity 0.4900 |

These results were checked on the public website on 29 December 2026. The first Semantic search after
a quiet period can take several seconds, because the model is loaded then.

## Quick start

You need Python 3.11. The web page also needs Node.js 20.9 or later. Run every
command from the project folder. These commands are for Linux.

**1. Install the Python libraries**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**2. Build both indexes** (a few seconds)

```bash
.venv/bin/python src/inverted_index.py
.venv/bin/python src/positional_index.py
```

**3. Search in the terminal**

```bash
.venv/bin/python src/cli.py --mode boolean "medical AND image"
.venv/bin/python src/cli.py --mode phrase "side effects" --snippet
```

The first query finds 127 papers. The second finds 1.

**4. Search in the browser**

Install the web page once:

```bash
(cd web && npm ci && npm run build)
```

Then use two terminals, both starting in the project folder:

```bash
.venv/bin/python src/api.py      # terminal 1
(cd web && npm start)            # terminal 2
```

Open <http://localhost:3000>. Press Ctrl+C in each terminal to stop. Both programs
accept connections from this computer only.

## Project layout

| Path | Contents |
|---|---|
| `src/preprocess.py` | Text rules for both search modes |
| `src/inverted_index.py` | Builds the dictionary and postings lists |
| `src/boolean_query.py` | Query parser, two-pointer AND, OR and NOT |
| `src/skip_pointers.py` | AND with skip pointers |
| `src/positional_index.py` | Builds the index of word positions |
| `src/phrase_query.py` | Exact phrase matching |
| `src/highlight.py` | Marks the matching words in the original title and abstract |
| `src/search_service.py` | Search code shared by the terminal and the web page |
| `src/semantic_search.py` | Optional Semantic mode |
| `src/onnx_model.py` | The Semantic model as used by the public website |
| `semantic_service/`, `app.py`, `vercel.json` | Deployment of the public website |
| `src/cli.py`, `src/api.py` | Command line, and HTTP API for the web page |
| `web/` | Web page (Next.js). It displays results only |
| `experiments/` | Efficiency and relevance experiments |
| `data/` | Frozen corpus and its source records |
| `index/` | Saved indexes, created by the build commands |
| `results/`, `figures/` | CSV results and figures |
| `tests/` | Automated tests |

## Dataset

| Item | Value |
|---|---|
| Domain | AI Research Papers |
| Source | arXiv API |
| Official access link | https://info.arxiv.org/help/api/user-manual.html |
| Terms | arXiv offers descriptive metadata, including titles and abstracts, under CC0 1.0: https://info.arxiv.org/help/api/tou.html |
| Categories | `cs.LG`, `cs.CV`, `cs.RO`, `eess.IV` |
| Target | 31 papers per primary category per month = 1,488 |
| Fields | Document ID, arXiv ID, versioned arXiv ID, title, abstract, primary category, all categories, original submission time |
| Date range searched | 1 January to 31 December 2025 (original submission date, UTC) |
| Retrieval date | 25 December 2026 |
| **Final document count** | **1,488 unique papers** (372 per primary category) |
| Shortfalls | None in any of the 48 category-month batches |

**Files**

| File | Contents |
|---|---|
| `data/corpus.jsonl` | The frozen corpus, one paper per line |
| `data/corpus_metadata.json` | Exact API queries and URLs, retrieval times, sampling rules, shortfalls, corpus SHA-256 |
| `data/collection_counts.csv` | Fetched, examined, accepted and rejected counts for each batch |
| `data/raw/` | Original API replies (XML) and the request log |

**How papers were selected**

1. Each category-month batch was read in order of submission date, oldest first.
2. A paper was accepted if its *primary* category matched the batch, it had a
   title and an abstract, and its base arXiv ID was new.
3. Each batch stopped at 31 accepted papers.
4. Document IDs 1 to 1,488 were assigned after cleaning, by submission time.

In total 4,800 records were fetched and 2,152 examined. Of these, 1,488 were
accepted and 664 were rejected because their primary category was different.

**Limitations**

- **Sampling:** the corpus holds the first 31 eligible papers of each month. It
  is not a random sample. In `cs.LG` and `cs.CV`, all 31 papers in every batch
  were submitted on the first day of the month. The latest paper in the corpus
  was submitted on 10 December 2025. Equal category sizes are a design choice
  and do not reflect the real number of papers in each category.
- **Versioning:** dates refer to the original submission, but titles and
  abstracts come from the version arXiv returned at retrieval time. For 579
  papers this is a later revision. `arxiv_version_id` records the version used.

All experiments use this same frozen corpus. The relevance labels are kept
separately in `results/judgments.csv`.

The corpus was created with `python3 scripts/download_corpus.py`. You do not need to
run it. It will not overwrite the frozen file, and a new download may differ if
papers have been revised.

## How it works

```text
Terminal → cli.py ─────────────────────┐
                                       ├→ search_service.py → Boolean / phrase search
Browser → Next.js (3000) → api.py (5001) ┘
```

**Preprocessing**

| Rule | Boolean mode | Phrase mode |
|---|---|---|
| Lowercase | Yes | Yes |
| Punctuation and hyphens separate words | Yes | Yes |
| Stop words (fixed list of 50) | Removed | Kept |
| Snowball stemming | Yes | No |
| Positions | Not stored | Start at 0, separately for title and abstract |

```text
Original: avoids side-effects on tasks that do not require arithmetic operations.
Boolean:  avoid side effect task requir arithmet oper
Phrase:   avoids side effects on tasks that do not require arithmetic operations
```

**Index statistics**

| Statistic | Inverted index | Positional index |
|---|---|---|
| Documents | 1,488 | 1,488 |
| Vocabulary | 9,699 terms | 14,649 words |
| Indexed tokens | 219,174 | 299,224 |
| File size (compact JSON) | 746,411 bytes | 3,107,154 bytes |

**Boolean search.** The order is parentheses, then AND and NOT from left to right,
then OR. AND moves two pointers through two sorted lists and counts comparisons.

**Skip pointers.** A list of length L has links every √L places, rounded down. Every
check of a link counts as a comparison, including failed checks. The search modes
use the standard AND. Skip pointers are compared with it in the experiment.

**Phrase search.** The words must be at consecutive positions in the same field.
Punctuation is ignored, so a phrase can match across the end of a sentence.

The technical report explains each algorithm, with worked traces.

## Using the search

**Query rules**

- Write AND, OR and NOT in capitals. NOT needs a term before it: `medical NOT MRI`.
- In Boolean mode, `side-effects` means `(side AND effects)`.
- In phrase mode, quotation marks around the phrase are not needed.
- Phrases cannot be combined with AND, OR or NOT.

**Command-line options**

| Option | Meaning |
|---|---|
| `--mode boolean`, `phrase` or `semantic` | Search mode, required with a query |
| `--limit N` | How many papers to list (default 10). The total does not change |
| `--snippet` | Show the normalized words around the first match |

Without a query, `cli.py` asks for a mode and a query. The exit code is 0 when the
query runs, even with no results, 1 when a data file is missing or does not match,
and 2 for an invalid query or option.

**Web page**

![Web page showing the abstract of document 1 with side-effects highlighted](figures/web_interface.png)

**Required test cases.** The terminal and web page return the same totals, document
IDs and titles.

| Case | Mode | Query | Results |
|---|---|---|---|
| Single term | Boolean | `robot` | 277 |
| AND | Boolean | `medical AND image` | 127 |
| OR | Boolean | `robot OR vision` | 467 |
| NOT | Boolean | `medical NOT MRI` | 112 |
| Multi-operator | Boolean | `deep AND learning NOT survey` | 238 |
| Exact phrase | Phrase | `deep learning` | 201 |
| No result | Boolean | `underwater AND ECG` | 0 |

**Paper details:** click a title to open the full title, the full abstract and a link to arXiv in a
window above the results. Escape or **Close** returns to the same place. Each paper also has its own
address, such as `/papers/1`.

The matches are highlighted in the original text, using the engine's own rules: words with the same
stem in Boolean mode (not the NOT words), and the whole phrase in Phrase mode, so `side effects`
marks "side-effects". Semantic mode has no matching words to mark.

**API:** `GET /api/papers/1?mode=phrase&q=side+effects` returns one paper, or 404 if the document
ID is unknown. `GET /api/search?mode=phrase&q=side+effects&limit=10`

```json
{
  "mode": "phrase",
  "query": "side effects",
  "normalized": "side effects",
  "total": 1,
  "shown": 1,
  "order": "doc_id",
  "notes": [],
  "results": [
    {
      "doc_id": 1,
      "title": "IGC: Integrating a Gated Calculator into an LLM to Solve Arithmetic Tasks Reliably and Efficiently",
      "snippet": {
        "field": "abstract",
        "position": 116,
        "before": "... computationally efficient interpretable and avoids",
        "match": "side effects",
        "after": "on tasks that do not ..."
      }
    }
  ]
}
```

`total` counts every matching paper, and `shown` counts the papers listed. The
status is 200 for a valid query, even with no results, 400 for an invalid query,
mode or limit, and 503 if a data file is missing or does not match.

## Reproducing the results

These commands overwrite the files in `results/` and `figures/`. To keep the original
measurements, run them in a copy of the project.

```bash
.venv/bin/python experiments/run_efficiency.py    # about 90 seconds
.venv/bin/python experiments/plot_figures.py      # both figures
.venv/bin/python experiments/score.py             # Precision, Recall and F1
```

| Output | Same on every run? |
|---|---|
| Indexes, comparison counts, relevance scores | Yes |
| Times, and verdicts close to the 5% margin | No, they vary a little |

**Clean-copy check (26 December 2026).** We followed these steps in a new copy without
saved indexes, using ports 5002 and 3002 because the normal ports were in use. Both
rebuilt indexes were identical, all 122 tests passed, and all comparison counts and
relevance scores were the same. The average times were 21.6 µs (standard) and 26.6 µs
(skip pointers), against 22.1 and 27.1 µs in the original run. One of the 50 verdicts
changed from "no clear difference" to "skip slower".

The 50 queries were drawn with `experiments/select_queries.py`, and the judging sheet
with `experiments/build_pool.py`. Both results are already saved.

| Result file | Contents |
|---|---|
| `efficiency_results.csv` | Counts and times for each of the 50 queries |
| `efficiency_runs.csv`, `link_build.csv` | Times from each process, and the cost of building skip links |
| `judgments.csv`, `pool_sources.csv` | Relevance labels, and how each paper was found |
| `effectiveness.csv`, `phrase_examples.csv` | Scores, and every phrase result with its label |
| `semantic/` | The separate bonus comparison: first 10 results, new labels and scores |
| `pointer_trace.csv`, `skip_trace.csv`, `phrase_check.csv` | Worked examples used in the report |

## Results and limitations

### Efficiency: standard AND vs skip pointers

We ran 50 queries: 15 with uneven list lengths, 5 fixed examples, and the rest
with two long, two medium or two short lists. Except for the fixed examples,
terms were drawn at random with seed 7015. Each query was timed in 3 separate
processes with 30 rounds each. Both methods returned the same IDs for all 50.

| Query group | Comparisons, standard | Comparisons, skip | Time, standard (µs) | Time, skip (µs) |
|---|---|---|---|---|
| Long + long | 756 | 784 | 48.5 | 64.3 |
| Medium | 314 | 336 | 16.4 | 22.9 |
| Short | 35 | 42 | 1.8 | 2.6 |
| Uneven lengths | 394 | 277 | 21.1 | 20.2 |
| Fixed examples | 403 | 408 | 23.9 | 31.2 |
| **All 50** | **380** | **356** | **22.1** | **27.1** |

![Average query time](figures/query_time.png)

![Comparisons and postings length](figures/comparisons_vs_length.png)

**Finding:** skip pointers saved comparisons on average but were slower on average.

- **When they helped:** 5 queries were clearly faster. They saved 32-48% of the
  comparisons. In every query with fewer comparisons, one list was at least 10
  times longer than the other.
- **When they did not:** 38 queries were clearly slower and 7 showed no clear
  difference. With lists of similar length, few skips succeed, and each failed
  check is an extra comparison.
- **Why time and comparisons differ:** looking up a skip link takes time but is
  not counted as a comparison. For `medical AND image`, comparisons rose by 3%
  but time rose by about a third.

These times are for our Python code on one laptop (Intel i7-1165G7) with ordinary
desktop programs open. Another language or computer could give other results.

### Effectiveness: Precision, Recall and F1

Each need has a relevance rule, a Boolean query and a phrase query, stored in
`experiments/needs.json`. For each need we judged a **pool**: every paper either
query found, up to 10 papers found only by a broader query, and 5 random papers.

| Measure | Formula | Undefined ("n/a") when |
|---|---|---|
| Precision | relevant retrieved / retrieved | nothing was retrieved |
| Recall within the pool | relevant retrieved / relevant in the pool | the pool has no relevant paper |
| F1 | 2 × relevant retrieved / (retrieved + relevant in the pool) | both of the above |

An undefined value is written as `n/a`, never as 0, and is left out of the
averages. If only one of Precision and Recall is undefined, F1 is 0. No
denominator was zero in our results.

| Need | Method | Retrieved | Relevant retrieved | Relevant in pool | Precision | Recall (pool) | F1 |
|---|---|---|---|---|---|---|---|
| 1. Tumor or lesion segmentation | Boolean | 20 | 17 | 22 | 0.85 | 0.77 | 0.81 |
| | Phrase | 4 | 4 | 22 | 1.00 | 0.18 | 0.31 |
| 2. Hallucinations in language models | Boolean | 6 | 4 | 6 | 0.67 | 0.67 | 0.67 |
| | Phrase | 1 | 1 | 6 | 1.00 | 0.17 | 0.29 |
| 3. Privacy in federated learning | Boolean | 14 | 3 | 3 | 0.21 | 1.00 | 0.35 |
| | Phrase | 18 | 2 | 3 | 0.11 | 0.67 | 0.19 |
| 4. Robots learning from demonstrations | Boolean | 14 | 12 | 16 | 0.86 | 0.75 | 0.80 |
| | Phrase | 22 | 13 | 16 | 0.59 | 0.81 | 0.68 |
| 5. Retrieval-augmented generation | Boolean | 5 | 2 | 3 | 0.40 | 0.67 | 0.50 |
| | Phrase | 2 | 1 | 3 | 0.50 | 0.33 | 0.40 |
| **Mean of 5 needs** | **Boolean** | | | | **0.60** | **0.77** | **0.63** |
| | **Phrase** | | | | **0.64** | **0.43** | **0.37** |

**Worked example, need 1, Boolean:** the query retrieved 20 papers, 17 of them
relevant, and the pool has 22 relevant papers.

```text
Precision = 17/20 = 0.85
Recall    = 17/22 = 0.7727
F1        = 2 × 17 / (20 + 22) = 34/42 = 0.8095
```

**Finding:** Boolean search had the higher F1 for all five needs. Phrase search
was exact for needs 1 and 2 but found few of the relevant papers. The queries were
written separately for each method, so this compares our queries as well as the
two methods.

**Phrase results** for `"federated learning"` (need 3, privacy):

| Paper | Label | Why |
|---|---|---|
| 884, *Privacy-Preserving Driver Drowsiness Detection with Spatial Self-Attention and Federated Learning* | relevant | The phrase is in the title, and the paper is about privacy. |
| 376, *FedPaI: Achieving Extreme Sparsity in Federated Learning via Pruning at Initialization* | not relevant | The phrase is in the title, but the paper is about efficiency. |

Both are correct phrase matches: the words are adjacent. Only one meets the need.
Every phrase result and its label is in `results/phrase_examples.csv`. Documents 1
and 48 from Stage 7 are different: they check adjacency, not relevance.

**Limitations**

- **Recall is only within the pool.** Relevant papers outside the pool are
  unknown, so true recall may be lower. This is a real risk: the sample from the
  broader queries held 7 relevant papers that neither query found. For need 1, 61
  of the 71 extra broader-query papers were not judged. None of the 25 random
  papers was relevant.
- One person made the final judgments from titles and abstracts. They were not
  independent, and agreement with a second judge was not measured.
- Five needs are too few to say which method is better in general. Needs 3 and 5
  have only 3 relevant papers each, so one label changes their scores a lot.

**How the labels were made**

- The phrase of need 1 was changed from `"medical image segmentation"` to
  `"lesion segmentation"` before any of its papers was labeled. The first phrase
  made the two queries retrieve 43 papers, above our limit of 25; now they
  retrieve 23. The change was based on the number of papers, not their relevance.
- The labels were first typed into the wrong column. They were moved to
  `relevant` without changing any value.
- One of the students made every final decision, before any score was calculated.
- For need 1, every paper was first labeled 0. After a review, the student
  confirmed 22 papers as relevant and kept 16 as not relevant.
- The versions before each correction are kept as
  `results/judgments_backup_before_repair.csv` and
  `results/judgments_backup_before_need1_review.csv`.

**Check:** `experiments/score.py` stops if any label is missing, repeated
or not 0 or 1. A separate recount from the CSV files gave the same 10 rows.

## Semantic search (optional bonus)

Semantic mode ranks papers by meaning, so a paper can match without sharing any word
with the query. Boolean and Phrase search do not need this section.

**Setup** (after step 1 of the quick start; PyTorch and its libraries need about 1.5 GB):

```bash
.venv/bin/python -m pip install -r requirements-semantic.txt
.venv/bin/python src/semantic_search.py    # downloads the model and encodes the papers, about 2 minutes
.venv/bin/python src/cli.py --mode semantic "helping underwater robots see clearly"
```

In the web page, choose **Semantic**. The first search takes a few seconds longer because
the model is loaded then. After the download, searching works offline.

| Item | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0) |
| Revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Vector | 384 numbers, scaled to length 1 |
| Saved files | `index/semantic_embeddings.npy` (vectors), `index/semantic_index.json` (document IDs and details) |

**How it works**

1. The title and abstract of each paper become one or more vectors.
2. The same model turns the query into a vector.
3. Cosine similarity compares the query with every paper. The highest score comes first,
   and equal scores are ordered by document ID.

**Long abstracts.** The model reads at most 256 word pieces. A longer paper is split between
sentences, and every part starts with the title. The best part gives the paper its score.
This applied to 934 of the 1,488 papers, giving 2,432 parts. No text is dropped, but a paper
with more parts has slightly more chances to score well.

**There is no "no result" in this mode.** Every paper gets a score, so a high rank does not
prove that a paper is relevant.

**Comparison at 10.** The queries, cutoff and rules were fixed in
`experiments/semantic_config.json` before the model was downloaded.

```bash
.venv/bin/python experiments/semantic_score.py    # checks the labels, then prints the scores
```

The first 10 results and the new papers to judge were saved by `experiments/semantic_pool.py`,
which stops if a judging sheet already exists. The files are in `results/semantic/`.

This comparison is separate from the Stage 9 evaluation above, whose files are only read. All three
modes use one expanded pool of 179 judgments: the 153 from Stage 9 and 26 new ones (11 relevant,
15 not relevant). One of the students made the final decision on every new label before any score
was calculated.

**Boolean and Phrase results are not ranked.** Their first 10 are the papers with the lowest
document IDs, not the best matches. Precision@10 always divides by 10, even when fewer papers were
returned. Recall@10 is within the judged pool.

| Need | Mode | In first 10 | Relevant found | Relevant in pool | P@10 | R@10 (pool) | F1@10 |
|---|---|---|---|---|---|---|---|
| 1. Tumor or lesion segmentation | Boolean | 10 | 8 | 25 | 0.80 | 0.32 | 0.46 |
|  | Phrase | 4 | 4 | 25 | 0.40 | 0.16 | 0.23 |
|  | Semantic | 10 | 9 | 25 | 0.90 | 0.36 | 0.51 |
| 2. Hallucinations in language models | Boolean | 6 | 4 | 10 | 0.40 | 0.40 | 0.40 |
|  | Phrase | 1 | 1 | 10 | 0.10 | 0.10 | 0.10 |
|  | Semantic | 10 | 7 | 10 | 0.70 | 0.70 | 0.70 |
| 3. Privacy in federated learning | Boolean | 10 | 1 | 3 | 0.10 | 0.33 | 0.15 |
|  | Phrase | 10 | 0 | 3 | 0.00 | 0.00 | 0.00 |
|  | Semantic | 10 | 2 | 3 | 0.20 | 0.67 | 0.31 |
| 4. Robots learning manipulation from demonstrations | Boolean | 10 | 8 | 20 | 0.80 | 0.40 | 0.53 |
|  | Phrase | 10 | 4 | 20 | 0.40 | 0.20 | 0.27 |
|  | Semantic | 10 | 8 | 20 | 0.80 | 0.40 | 0.53 |
| 5. Retrieval-augmented generation | Boolean | 5 | 2 | 3 | 0.20 | 0.67 | 0.31 |
|  | Phrase | 2 | 1 | 3 | 0.10 | 0.33 | 0.15 |
|  | Semantic | 10 | 0 | 3 | 0.00 | 0.00 | 0.00 |
| **Mean of 5 needs** | **Boolean** | | | | **0.46** | **0.42** | **0.37** |
|  | **Phrase** | | | | **0.20** | **0.16** | **0.15** |
|  | **Semantic** | | | | **0.52** | **0.43** | **0.41** |

**Worked example, need 1, Semantic:** 9 of the first 10 papers were relevant, and the pool has 25.

```text
Precision@10 = 9/10 = 0.90
Recall@10    = 9/25 = 0.36
F1@10        = 2 × 9 / (10 + 25) = 18/35 = 0.51
```

**Finding:** Semantic search had the highest mean precision and F1. Its mean recall was almost the
same as that of Boolean search (0.425 and 0.424). For need 5, none of its first 10 papers was
relevant. Document-ID order puts Boolean and Phrase at a disadvantage, and five needs are too few
to say that one mode is better in general. These scores cannot be compared directly with Stage 9,
because the cutoff, the precision denominator and the pool are different.

**Example:** `AI methods for detecting diseases from images` ranks paper 367 first, *Diagnosis of
Patients with Viral, Bacterial, and Non-Pneumonia Based on Chest X-Ray Images Using Convolutional
Neural Networks*, with a cosine similarity of 0.4900. The paper has no form of "AI" or "detect", so
a Boolean AND of the five main query words misses it. This query is not one of the five needs, so
the result has no relevance judgment: a similarity score orders the papers, it does not judge them.

## Deployment on Vercel

`vercel.json` describes three services in one Vercel project:

| Service | Files | Access |
|---|---|---|
| `web` | the Next.js page in `web/` | public |
| `api` | `app.py`, which starts the Flask API in `src/` for Boolean and Phrase search | private: only `web` can call it |
| `semantic` | `semantic_service/`, which starts the same API for Semantic search | private: only `web` can call it |

The browser calls `/api/search` on the same site. `web/app/api/search/route.ts` passes the
search to the right Python service. Vercel puts the addresses of the services in `SEARCH_API_URL`
and `SEMANTIC_API_URL`. Without these variables, the page uses `http://127.0.0.1:5001` for all
three modes, so the local commands do not change.

The corpus and the saved indexes are packaged with the services. `.vercelignore` lists what is
left out. `.python-version` selects Python 3.12.

**Semantic mode uses two versions of the same model.** The local libraries need about 1.6 GB, more
than Vercel's standard limit of 500 MB for a Python function. The website therefore uses the ONNX
file that the authors of the model publish in the same revision.

| | Local | Public website |
|---|---|---|
| Model file | PyTorch weights | the authors' ONNX export |
| Runs with | PyTorch and Sentence Transformers | ONNX Runtime |
| Model revision, tokenizer, frozen corpus and saved paper embeddings | the same | the same |

`semantic_service/build.py` downloads the ONNX file and the tokenizer during the build and checks
their SHA-256. On 29 December 2026 we compared 16 queries on the website with the local version.
Every query gave the same first 10 papers in the same order, and the scores agreed to four decimal
places. Other queries were not compared. The evaluation above used the local version.

If the Semantic service does not answer, the page says so. Boolean and Phrase search still work.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

There are 153 tests. They need the saved indexes, so build those first. Without the optional
semantic libraries, the 5 tests that need the local model are skipped. The 3 tests that need the
website's version of the model are also skipped, unless its libraries are installed. To run them,
use a separate environment:

```bash
python3 -m venv .venv-onnx
.venv-onnx/bin/python -m pip install -r semantic_service/requirements.txt
.venv-onnx/bin/python semantic_service/build.py    # downloads the model files, about 91 MB
.venv-onnx/bin/python -m unittest discover -s tests -p "test_onnx_model.py"
```

## Acknowledgements

- Thank you to arXiv for use of its open access interoperability.
- NLTK 3.8.1: English Snowball stemmer.
- Flask 2.2.2 and Werkzeug 2.2.3: the HTTP API.
- Next.js 16.5.3, React 19.3.1, TypeScript 5.9.3 and Tailwind CSS 4.3.5: the web page.
- Matplotlib 3.10.9: the figures.
- Sentence Transformers 6.3.0, PyTorch 2.16.0 and the model `all-MiniLM-L6-v2`: the
  embeddings for the optional Semantic mode.
- ONNX Runtime 1.32.0 and Tokenizers 0.23.3: the Semantic mode of the public website.

None of these libraries performs the indexing or retrieval of Boolean and Phrase search.
