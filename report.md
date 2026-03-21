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

**Initial corpus (self-crawled):** We BFS-crawled *eecs.berkeley.edu* and *www2.eecs.berkeley.edu*, collecting ~1,700 HTML pages. HTML was cleaned with BeautifulSoup4 (removing nav/footer/script elements; converting tables to pipe-delimited rows), then chunked into 200-word segments with 50-word overlap, each prefixed with the page title (`[Page: {title}] {text}`) for richer BM25 signal. MD5 deduplication yielded **7,843 unique chunks**. This corpus covered 15/67 normalized source URLs in the hidden dev set.

**Reference corpus integration:** Upon release of `eecs_text_bs_rewritten.jsonl` (4,754 pre-cleaned documents), we chunked it using the same 200-word/50-overlap scheme and merged with our www2 chunks from URLs not already in the reference corpus. After deduplication this yielded **11,348 unique chunks** covering 55/67 normalized hidden dev source URLs — a 3.7× improvement in source coverage. The reference corpus uses markdown-formatted text which we cleaned by stripping heading markers (`#`), bold/italic, and inline links before chunking.

| Corpus | Chunks | Hidden-dev URL coverage |
|---|---|---|
| Self-crawled | 7,843 | 15/67 (22%) |
| Reference + supplement | **11,348** | **55/67 (82%)** |


## Q3. RAG System

**Architecture:** Offline index-build phase + online query-time pipeline.

**Retrieval:** Hybrid BM25 (rank-bm25, BM25Okapi) + FAISS dense retrieval (IndexFlatIP, cosine similarity) combined via Reciprocal Rank Fusion (RRF, k=60). Each retriever fetches 40 candidates; RRF re-ranks to top-10 for the LLM.

**Embedding model:** `BAAI/bge-small-en-v1.5` (33M parameters, ~130 MB, well within the 400 MB limit). Embeddings are L2-normalized for cosine similarity.

**Generator:** `meta-llama/llama-3.1-8b-instruct` via OpenRouter (switched from `qwen-2.5-7b-instruct` after ablation showed +15 F1 on the validation set). Prompt format: 7 retrieved chunks as numbered context passages (increased from 5 after reference corpus integration). System prompt enforces one-phrase answers, explicit yes/no handling, and digit format for numbers (e.g., "4" not "four"). Parameters: temperature=0.0, max_tokens=64, per-question timeout=25s with empty-string fallback. Retrieval uses TOP_K=15 candidates (increased from 10) for RRF re-ranking.

**Post-processing:** A regex-based `_clean()` function strips LLM verbosity: prefix stripping ("The answer is…", "Based on the context…"), sentence truncation for multi-sentence responses, extraction of year/institution from affiliation sentences, article removal, parenthetical stripping, course-code spacing normalization, number-word-to-digit conversion (e.g., "Four" → "4", "Three" → "3"), and scale-qualifier stripping ("3.0 on a 4.0 scale" → "3.0").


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

### Ablation 3: LLM Model Selection

We compared the two most promising models from the allowed list on the 127-question validation set using hybrid retrieval.

| Model | EM | F1 | Latency (s/q) |
|---|---|---|---|
| qwen/qwen-2.5-7b-instruct | 0.528 | 0.626 | 0.70 |
| **meta-llama/llama-3.1-8b-instruct** | **0.638** | **0.761** | 0.77 |

Llama-3.1-8b shows markedly better instruction following: it more consistently returns the answer as a bare phrase rather than a full sentence, reducing the fraction of answers requiring post-processing correction.

### Ablation 4: Reference Corpus vs. Self-Crawled Corpus

Evaluated on the released hidden dev set (100 questions) with llama-3.1-8b and hybrid retrieval.

| Corpus | EM | F1 |
|---|---|---|
| Self-crawled (7,843 chunks) | — | 0.537 (autograder) |
| Reference + supplement (11,348 chunks) | **0.480** | **0.583** (local) |

The reference corpus improves hidden-dev URL coverage from 22% to 82%, directly enabling answers to previously unanswerable questions. Additional prompt improvements (yes/no instruction, digit enforcement) contributed a further ~3% F1.

---

## Q5. Error Analysis

Analysis of 48 errors (F1 < 0.5) on the hidden dev set (llama-3.1-8b + reference corpus):

| Category | Count | Example |
|---|---|---|
| Retrieval failure → "unknown" | 12 (25%) | "How many undergrad students in EECS?" → *unknown* (answer: 1,720; source chunk ranked below newsletters) |
| Wrong answer from retrieved context | 14 (29%) | "Which year was RISELab established?" → *2017* (answer: 2016; two conflicting pages in corpus) |
| Correct value, wrong format | 8 (17%) | "N people awarded X" → *Four* instead of *4*; date as "February 18 2026" instead of "2/18/26" |
| Retrieval gets related but not exact page | 8 (17%) | "Who is the media contact?" → returns email instead of person name |
| Yes/No confusion | 6 (12%) | Before prompt fix: "Can you file dissertation in summer?" → *unknown* (answer: Yes) |

The most impactful single fix was adding yes/no handling to the system prompt (+4 questions). Number word normalization in `_clean()` recovered 2 additional questions.

**Remaining hard cases:** Conflicting corpus data (two pages disagree on dates/names) and questions requiring counting (e.g., "how many courses does X teach?") where the LLM must aggregate across multiple context chunks rather than extract a single span.

**Metric improvement proposal:** Apply WordNet synonym expansion or embed-and-threshold matching alongside exact-match normalization to reduce false negatives from valid paraphrases.


## Q6. Takeaways & Future Ideas

**Takeaways:** (1) Dense retrieval outperforms hybrid on EM/F1 despite similar Recall@5 — BM25's keyword-matched chunks add noise that causes the LLM to hallucinate or become indecisive.
(2) Post-processing is critical: 37.8% answer modification rate with +7.9 EM demonstrates LLM verbosity is a major bottleneck even with strong system prompts.
(3) Corpus coverage is the primary ceiling: integrating the reference corpus (22%→82% hidden-dev URL coverage) drove the largest single performance jump.
(4) Prompt engineering for edge cases (yes/no questions, digit vs. word numbers) yields reliable, measurable gains with no downside risk.

**Future ideas:** (1) Replace hybrid RRF with a cross-encoder reranker (e.g., `ms-marco-MiniLM`) operating on dense top-20 candidates; this would improve precision without the BM25 noise issue.
(2) Query rewriting: expand abbreviations ("NAS" → "National Academy of Sciences") before retrieval to improve BM25 recall.
(3) Temporal grounding: add a date stamp to each corpus chunk and prefer recency when answering questions about current positions or rankings.
(4) Fine-tune the embedding model on EECS-domain QA pairs for better semantic alignment.


## Contribution Statement

Both team members contributed equally to corpus construction, model development, evaluation, and this report.

## GenAI Statement

We used Claude Opus 4.6 via Claude Code for assistance with concepts clearance and bug fixing suggestions (natural language level). All design decisions, code implementations, evaluations, and analysis are our own.
