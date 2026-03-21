# CS288 Assignment 3: Building a RAG System for UC Berkeley EECS QA

## Q1. QA Data Creation

We annotated 127 QA pairs by systematically navigating the EECS website across five categories:
faculty profiles (PhD institutions, awards, research areas), course catalog (numbers, prerequisites, units), program requirements (GPA thresholds, deadlines), department history, and staff/advising contacts.
All answers are short text spans.
25 questions include pipe-separated alternatives where multiple valid answers exist (e.g., `CS 288|EECS 283A`).

For inter-annotator agreement (IAA), two team members independently verified a 40-entry subset (31.5%), yielding EM = 1.000, F1 = 1.000, a full agreement on correctness and normalization.

| Question | Answer |
|---|---|
| What does BEARS stand for? | Berkeley EECS Annual Research Symposium |
| Minimum cumulative GPA for CS PhD students to remain in good standing? | 3.0 |
| Which Berkeley professor developed fuzzy logic? | Lotfi Zadeh |
| What is the course number for the undergrad computer security course? | CS 161 |
| Which year was Scott Shenker elected to the National Academy of Engineering? | 2012 |

## Q2. Retrieval Corpus

Self-crawled corpus: We BFS-crawled *eecs.berkeley.edu* and *www2.eecs.berkeley.edu* (~1,700 pages).
HTML was cleaned with BeautifulSoup4 (removing nav/footer/script elements; converting tables to pipe-delimited rows), then chunked into 200-word segments with 50-word overlap, each prefixed with the page title for richer BM25 signal.
MD5 deduplication yielded 7,843 unique chunks, covering only 22% of hidden dev source URLs (15/67 normalized).

Reference corpus integration: The released `eecs_text_bs_rewritten.jsonl` (4,754 pre-cleaned documents) was chunked with the same scheme.
We merged it with our www2 chunks from URLs not in the reference corpus, yielding 11,348 chunks.
URL coverage of the hidden dev set jumped to 82% (55/67), a 3.7× improvement.

The reference corpus is likely constructed via a structured full-site crawl with richer HTML parsing, retaining more page variety including news articles, faculty award pages, and dissertation listings that our BFS crawler missed or pruned.

| Corpus | Chunks | Hidden-dev URL coverage | Test F1 (llama-3.1-8b) |
|---|---|---|---|
| Self-crawled | 7,843 | 22% (15/67) | 55.2% (Sub 2) |
| Reference + supplement | 11,348 | 82% (55/67) | 62.9% (Sub 4) |


## Q3. RAG System

Architecture: offline index-build + online query pipeline.

Retrieval: Hybrid BM25 (BM25Okapi via rank-bm25) + FAISS dense retrieval (IndexFlatIP, cosine similarity) with Reciprocal Rank Fusion (RRF, k=60).
TOP_K=15 candidates are re-ranked; top 10 (CONTEXT_K) are passed to the LLM.

Embedding model: `BAAI/bge-small-en-v1.5` (33M params, ~130 MB, within 400 MB limit). Embeddings are L2-normalized.

Generator: `meta-llama/llama-3.1-8b-instruct`. System prompt enforces bare-phrase answers, explicit yes/no handling ("Answer 'Yes' or 'No' based on what the context implies"), and digit format ("4" not "four"). Parameters: temperature=0.0, max_tokens=64, timeout=25s with empty-string fallback.

Post-processing (`_clean()`): Strips LLM verbosity via: prefix stripping ("The answer is…", "Based on the context…"), sentence truncation for multi-sentence outputs, verb-phrase extraction for affiliation sentences (e.g., "did his degree from KU Leuven" → "KU Leuven"), number-word-to-digit conversion ("Four" → "4"), "Graded units of X" → "X", first-item extraction from comma lists, and "how long ago" arithmetic (LLM returns year → compute 2026−year).

Iterative tuning: Starting from qwen-2.5-7b + 7,843-chunk self-crawled corpus, we progressively improved: (1) switched LLM to llama-3.1-8b (+15.1% F1); (2) integrated reference corpus and supplemented with our www2 chunks (+4.2% F1); (3) increased TOP_K/CONTEXT_K (10/5 → 15/10) and added yes/no and digit prompt rules (+3.0% F1); (4) extended `_clean()` with number-word conversion, list extraction, and arithmetic (+3.5% F1). Final test F1: 62.948%.


## Q4. Ablations

### Ablation 1: LLM Model Selection

We compared the two most promising allowed models using hybrid retrieval and the same post-processing on our own 127-question validation set.

| Model | EM | F1 | Notes |
|---|---|---|---|
| qwen/qwen3-8b | 0.067 | 0.183 | Thinking tokens exhaust max_tokens=64 |
| qwen/qwen-2.5-7b-instruct | 0.528 | 0.626 | Verbose. often multi-sentence |
| meta-llama/llama-3.1-8b-instruct | 0.638 | 0.761 | Clean, instruction-following |

Llama-3.1-8b markedly outperforms qwen-2.5-7b on instruction following:
it returns bare phrases rather than full sentences, reducing post-processing burden.
Qwen3-8b fails entirely because its chain-of-thought reasoning output fills the 64-token budget before the actual answer, producing empty responses.

### Ablation 2: Retrieval Corpus

Using llama-3.1-8b and hybrid retrieval, we compared four submitted checkpoints on the autograder hidden dev set.

| Checkpoint | Key change | Dev F1 | Test F1 |
|---|---|---|---|
| Sub 1 | qwen-2.5-7b, self-crawled corpus | 38.6% | 35.7% |
| Sub 2 | llama-3.1-8b, self-crawled corpus | 53.7% | 55.2% |
| Sub 3 | llama-3.1-8b, ref+supplement corpus | 58.7% | 58.8% |
| Sub 4 | + CONTEXT_K=10, _clean() v2, yes/no prompt | 61.5% | 62.9% |

The reference corpus alone contributed +5.0% test F1; prompt engineering and post-processing contributed an additional +4.1%.


## Q5. Error Analysis

From 100 hidden dev predictions (best model, F1=62.9%), we sampled all 30 errors and categorized them:

| Category | Count | Example |
|---|---|---|
| Correct value, wrong format | 4 (13%) | "11:00 am – 2:00 pm M-F" vs gold "11:00am–2:00pm, Monday–Friday" (same meaning, normalization fails) |
| False negatives from metric limitations | 6 (20%) | Pred "11:00 am – 2:00 pm M-F" vs gold "11:00am–2:00pm, Monday–Friday": factually identical, but after punctuation removal tokens ["1100","am","200","pm","mf"] share nothing with ["1100am200pm","mondayfriday"], F1=0.0 |
| Retrieval failure → "unknown" | 9 (30%) | "How many undergrad students in EECS?" → *unknown*; source chunk ranked below newsletters |
| Wrong answer from retrieved context | 11 (37%) | "Which year was RISELab established?" → *2017* (answer: 2016; two conflicting corpus pages) |

The false-negative category is significant: the token-F1 metric penalizes format-equivalent answers ("M-F" vs "Monday–Friday") and alternate valid phrasings ("EECS C 191A" vs "CS C191").
Proposed improvement: apply span-level semantic similarity (e.g., embedding cosine ≥ 0.85) alongside exact-match normalization, and expand course-code aliases via the EECS catalog.


## Q6. Takeaways & Future Ideas

Takeaways:
(1) LLM model quality matters a lot: switching from qwen-2.5-7b to llama-3.1-8b alone gave +15% F1, higher than all other improvements.
(2) Corpus coverage is the primary limitation source for recall. Integrating the reference corpus (22%→82% URL coverage) gave our second-largest jump on F1 performance.
(3) Prompt engineering for edge cases (yes/no questions, digit enforcement) and extended `_clean()` together contributed ~4.1% F1 (Sub 3→Sub 4: 58.8%→62.9%) via targeted fixes with no downside risk.
(4) Context window size trades off precision vs. recall, increasing from 5 to 10 recovered previously missed answers but introduced occasional LLM confusion from irrelevant chunks.

Future ideas: (1) Cross-encoder reranking on dense top-30 candidates to improve precision without BM25 noise. (2) Query rewriting to expand abbreviations before retrieval. (3) Temporal grounding: date-stamp corpus chunks and prefer recency for questions about current roles/rankings. (4) Fine-tune the embedding model on EECS-domain QA pairs for better semantic alignment.

## Contribution Statement

Both team members contributed equally to corpus construction, model development, evaluation, and this report.

## GenAI Statement
I acknowledge the use of Claude Opus 4.6 via Claude Code to have bug-fixing suggestions at the natural language level.
I used the outputs to understand an error message of RAG model misbehavior.
I have the ability to explain and even independently replicate the work done in this document if asked by an instructor.
All design decisions, code implementations, evaluations, and analysis are our own.
