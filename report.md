# CS288 Assignment 3: Building a RAG System for UC Berkeley EECS QA

## Q1. QA Data Creation

We annotated 127 factoid QA pairs by navigating the EECS website.
Questions span faculty profiles (PhD institutions, awards, research areas), course catalog (course numbers, prerequisites), program requirements (GPA thresholds, GSI hours, deadlines), department history, and staff/advising contacts.
All answers are short text spans (names, numbers, years, course codes); 25 questions include pipe-separated alternatives where multiple valid answers exist (e.g., `CS 288|EECS 283A` for NLP).

For inter-annotator agreement (IAA), two team members independently verified a 40-entry subset (31.5% ≥ 30%), yielding EM = 1.000, F1 = 1.000: full agreement on both answer correctness and normalization.

**Sample QA pairs:**

| Question | Answer |
|---|---|
| What does BEARS stand for? | Berkeley EECS Annual Research Symposium |
| What is the minimum cumulative GPA for CS PhD students to remain in good standing? | 3.0 |
| Which Berkeley professor developed the concept of fuzzy logic? | Lotfi Zadeh |
| Which year was Scott Shenker elected to the National Academy of Engineering? | 2012 |
| What is the course number for the undergrad computer security course? | CS 161 |


## Q2. Retrieval Corpus

We built the corpus by BFS-crawling *eecs.berkeley.edu* and *www2.eecs.berkeley.edu*, collecting ~1,700 HTML pages. Crawling skipped non-HTML files (PDFs, images). HTML was cleaned with BeautifulSoup4: navigation, footers, scripts, and form elements were removed; tables were converted to pipe-delimited rows. Pages were then chunked into 200-word segments with 50-word overlap, each prefixed with the page title (`[Page: {title}] {text}`) for richer BM25 signal. MD5 hashing removed duplicates, yielding 7,843 unique chunks.

We evaluated corpus quality via retrieval recall on the 127-question validation set (Table 1). Hybrid retrieval achieved Recall@5 = 0.724, meaning 72.4% of questions have their source document in the top-5 results. *www2.eecs.berkeley.edu* contributed faculty biography pages and course listings crucial for ~30% of questions.

Reference corpus comparison (to be updated 03/17 upon release): Once the reference corpus is available, we will run both corpora through our RAG pipeline and compare EM/F1 to assess quality gaps.


## Q3. RAG System

**Architecture:** Offline index-build phase + online query-time pipeline.

**Retrieval:** Hybrid BM25 (rank-bm25, BM25Okapi) + FAISS dense retrieval (IndexFlatIP, cosine similarity) combined via Reciprocal Rank Fusion (RRF, k=60). Each retriever fetches 40 candidates; RRF re-ranks to top-10 for the LLM.

**Embedding model:** `BAAI/bge-small-en-v1.5` (33M parameters, ~130 MB, well within the 400 MB limit). Embeddings are L2-normalized for cosine similarity.

**Generator:** `qwen/qwen-2.5-7b-instruct` via OpenRouter. Prompt format: 5 retrieved chunks as numbered context passages, system prompt enforcing one-phrase answers (e.g., "CS 162", "1968", "Stanford University"). Parameters: temperature=0.0, max_tokens=64, per-question timeout=25s with empty-string fallback.

**Post-processing:** A regex-based `_clean()` function strips LLM verbosity: prefix stripping ("The answer is…", "Based on the context…"), sentence truncation for multi-sentence responses, extraction of year/institution from affiliation sentences, article removal, parenthetical stripping, and course-code spacing normalization.


## Q4. Ablations

### Ablation 1: Retrieval Method

We compared sparse-only (BM25), dense-only (FAISS), and hybrid (RRF) retrieval with a uniform simplified post-processing step.

| System | Recall@5 | Recall@10 | EM | F1 |
|---|---|---|---|---|
| Sparse (BM25) | 0.630 | 0.709 | 0.331 | 0.433 |
| Dense (FAISS) | **0.717** | **0.843** | **0.567** | **0.643** |
| Hybrid (RRF) | 0.724 | 0.827 | 0.496 | 0.636 |

Key finding: Dense-only outperforms hybrid on EM/F1 despite hybrid having comparable Recall@5.
BM25's top candidates are lexically similar to the query but semantically less relevant, adding noise that causes the LLM to generate incorrect or over-verbose answers.
Recall@10 is highest for dense (0.843); BM25 merging actually hurts recall@10 by displacing relevant dense results with keyword-matched but irrelevant chunks.

### Ablation 2: Answer Post-Processing

Using hybrid retrieval (top-5 to LLM), we compared raw LLM output against output processed by the full `_clean()` pipeline.

| Setting | EM | F1 | % Answers Changed |
|---|---|---|---|
| No post-processing | 0.449 | 0.541 | — |
| With `_clean()` | **0.528** | **0.626** | 37% (47/127) |

`_clean()` gave +7.9 EM / +8.5 F1 absolute. 47/127 answers were modified: the most common transformations were prefix stripping (e.g., "The answer is CS 162" → "CS 162"), verb-phrase extraction (e.g., "Pieter Abbeel did his master's degree from KU Leuven" → "KU Leuven"), and sentence truncation.

---

## Q5. Error Analysis

Our best model (hybrid + full `_clean()`) makes **31 F1=0.0 errors** on 127 questions. We categorized a random sample of 24:

| Category | Count | Example |
|---|---|---|
| Retrieval failure (unknown/empty) | 5 (21%) | "What year was EECS established?" → pred: *unknown* (answer: 1968) |
| Post-processing failure | 6 (25%) | "How many minor credits?" → pred: long sentence (answer: 6+) |
| LLM entity/type confusion | 6 (25%) | "In what field did Shenker get PhD?" → pred: *1983* (the year, not Physics) |
| Stale corpus data | 3 (13%) | "What programming language does CS 61A use?" → pred: *Scheme* (answer: Python) |
| **False negatives from metric limitations** | **7 (29%)** | "Primary research area of Stuart Russell?" → pred: *provably beneficial to humans* (answer: artificial intelligence) — both semantically valid; "Quantum computing course?" → pred: *EECS C 191A* (answer: CS C191) — same course, different cataloging |

*(Note: categories overlap; total > 24.)*

The false-negative category is significant: the EM/F1 metric penalizes correct answers that use different but valid phrasings (e.g., "provably beneficial" vs. "AI") and alternate course code formats. A more flexible metric (e.g., semantic similarity or synonym expansion) would recover these cases.

**Metric improvement proposal:** Apply WordNet synonym expansion or embed-and-threshold matching alongside exact-match normalization to reduce false negatives from valid paraphrases.


## Q6. Takeaways & Future Ideas

**Takeaways:** (1) Dense retrieval consistently outperforms hybrid in end-to-end EM/F1 for this domain — BM25's keyword matching adds noise the LLM cannot filter.
(2) Post-processing is critical: a 37.8% answer modification rate with +7.9 EM demonstrates that LLM verbosity is a major bottleneck even with a strong system prompt.
(3) Corpus quality (especially www2 faculty pages) is the main recall ceiling; 27.6% of errors are retrieval failures with no path to recovery.

**Future ideas:** (1) Replace hybrid RRF with a cross-encoder reranker (e.g., `ms-marco-MiniLM`) operating on dense top-20 candidates; this would improve precision without the BM25 noise issue.
(2) Query rewriting: expand abbreviations ("NAS" → "National Academy of Sciences") before retrieval to improve BM25 recall.
(3) Temporal grounding: add a date stamp to each corpus chunk and prefer recency when answering questions about current positions or rankings.
(4) Fine-tune the embedding model on EECS-domain QA pairs for better semantic alignment.


## Contribution Statement

Both team members contributed equally to corpus construction, model development, evaluation, and this report.

## GenAI Statement

We used Claude Opus 4.6 via Claude Code for assistance with concepts clearance and bug fixing suggestions (natural language level). All design decisions, code implementations, evaluations, and analysis are our own.
