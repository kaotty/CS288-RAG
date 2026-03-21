# CS288 Assignment 3 — EECS RAG System

A retrieval-augmented generation (RAG) system for answering factoid questions about UC Berkeley EECS.

## Code Structure

```
CS288-RAG/
├── llm.py                    # OpenRouter API wrapper
├── requirements.txt          # autograder dependencies
├── run.sh                    # autograder entry point
├── rag.py                    # RAGModel class (loaded by autograder)
├── evaluate_rag_model.py     # evaluation entry point
├── corpus/
│   ├── crawler.py            # BFS web crawler (eecs.berkeley.edu + www2.eecs.berkeley.edu)
│   └── cleaner.py            # HTML → clean text, ~200-word overlapping chunks
├── retrieval/
│   ├── dense.py              # FAISS IndexFlatIP with BAAI/bge-small-en-v1.5
│   ├── sparse.py             # BM25Okapi (rank-bm25)
│   └── hybrid.py             # Reciprocal Rank Fusion (RRF, k=60)
├── evaluation/
│   └── metrics.py            # Exact Match and token-F1 scoring
├── scripts/
│   ├── build_corpus.py       # Orchestration: crawl → clean → chunk → data/eecs_corpus.json
│   └── build_index.py        # build FAISS + BM25 indices → index/
├── data/
│   ├── eecs_corpus.json      # 7,843 text chunks
│   ├── reference.jsonl       # 10 provided examples
│   ├── validation_qa.jsonl   # 127 annotated QA pairs
│   └── iaa_subset.jsonl      # 40-entry IAA subset
└── index/                    # pre-built indices
    ├── faiss.index
    └── bm25.pkl
```

## Reproducing Checkpoints 1–3

### Prerequisites

```bash
conda create -n cs288-rag python=3.10.12 -y
conda activate cs288-rag
pip install -r requirements.txt
pip install beautifulsoup4 resiliparse   # corpus-building tools only
```

Set your OpenRouter API key:
```bash
echo "OPENROUTER_API_KEY=sk-or-..." > .env
```

### Checkpoint 1 — QA Annotation

The annotated QA pairs are in `data/validation_qa.jsonl` (127 questions).
Answers are pipe-separated where multiple valid answers exist (e.g., `CS 288|EECS 283A`).
The 40-entry IAA subset is in `data/iaa_subset.jsonl` (EM=1.00, F1=1.00).

### Checkpoint 2 — Build the Corpus

Crawl ~1,700 pages from `eecs.berkeley.edu` and `www2.eecs.berkeley.edu`, then clean and chunk into the retrieval corpus:

```bash
python scripts/build_corpus.py
# Output: data/eecs_corpus.json (~7,800 chunks, takes ~30 min)
```

Modified the original data/eecs_corpus.json that Kaiwen provided to add page titles :)

### Checkpoint 3 — Build Indices and Run RAG

Build the FAISS dense index and BM25 sparse index from the corpus:

```bash
python scripts/build_index.py
# Output: index/faiss.index, index/bm25.pkl, index/corpus_meta.json (~5 min)
```

Run the autograder entry point:
```bash
bash run.sh <questions.txt> <predictions.txt>
```

Evaluate against the local validation set:
```bash
python evaluate_rag_model.py data/validation_qa.jsonl /tmp/val_preds.txt
python evaluation/metrics.py data/validation_qa.jsonl /tmp/val_preds.txt
```
