"""
Ablation study: compare sparse-only, dense-only, and hybrid retrieval.
Computes retrieval recall@k and (optionally) full-pipeline EM/F1.

Usage:
    conda activate cs288-rag
    python scripts/ablation_study.py                      # recall + full pipeline
    python scripts/ablation_study.py --recall-only        # fast: recall only
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.dense import DenseRetriever
from retrieval.sparse import SparseRetriever
from retrieval.hybrid import HybridRetriever
from evaluation.metrics import evaluate

CORPUS_PATH = Path('data/eecs_corpus.json')
INDEX_DIR = Path('index')
QA_PATH = Path('data/validation_qa.jsonl')
TOP_K = 10
CONTEXT_K = 5


def retrieval_recall(results: list[dict], gold_urls: list[str], k: int = 5) -> float:
    hits = 0
    for chunks, gold_url in zip(results, gold_urls):
        retrieved_urls = [c['url'] for c in chunks[:k]]
        if any(gold_url in r or r in gold_url for r in retrieved_urls):
            hits += 1
    return hits / len(results)


def _to_chunks(corpus, raw_results):
    """Convert retriever output to corpus dicts. Handles both (idx,score) tuples and dicts."""
    if raw_results and isinstance(raw_results[0], dict):
        return raw_results
    return [corpus[idx] for idx, _ in raw_results]


def run_retrieval_ablation(corpus, qa_pairs, retriever_name, retriever):
    print(f'\n--- {retriever_name} ---')
    results = []
    for qa in qa_pairs:
        raw = retriever.search(qa['question'], top_k=TOP_K)
        results.append(_to_chunks(corpus, raw))
    gold_urls = [qa['url'] for qa in qa_pairs]
    r5 = retrieval_recall(results, gold_urls, k=5)
    r10 = retrieval_recall(results, gold_urls, k=10)
    print(f'  Recall@5:  {r5:.3f}')
    print(f'  Recall@10: {r10:.3f}')
    return results, {'recall@5': r5, 'recall@10': r10}


def run_pipeline_ablation(corpus, qa_pairs, retriever_name, retrieval_results, out_dir: Path):
    """Run LLM on top-CONTEXT_K retrieved chunks for each question, compute EM/F1."""
    import re
    from llm import call_llm

    _SYSTEM_PROMPT = (
        'You are an assistant answering factoid questions about UC Berkeley EECS. '
        'Answer using ONLY information in the provided context. '
        'Your ENTIRE response must be ONLY the answer — nothing else. '
        'Correct response examples: "CS 162", "4", "John Wawrzynek", "Stanford University". '
        'NEVER write a sentence. NEVER explain. If not in context, respond: unknown'
    )

    def build_prompt(question, chunks):
        ctx = '\n\n'.join(f'[{i+1}] {c["text"]}' for i, c in enumerate(chunks))
        return f'Context:\n{ctx}\n\nQuestion: {question}\nAnswer:'

    def clean(text):
        text = text.replace('\n', ' ').strip()
        text = re.sub(r'^(?:the answer is|answer:|answer is)\s+', '', text, flags=re.IGNORECASE)
        text = re.sub(r'^(?:a|an|the)\s+', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*\([^)]+\)', '', text).strip()
        return text.strip()

    print(f'\n--- {retriever_name} (full pipeline) ---')
    predictions = []
    for i, (qa, chunks) in enumerate(zip(qa_pairs, retrieval_results)):
        prompt = build_prompt(qa['question'], chunks[:CONTEXT_K])
        try:
            ans = call_llm(query=prompt, system_prompt=_SYSTEM_PROMPT,
                           model='qwen/qwen-2.5-7b-instruct',
                           max_tokens=64, temperature=0.0, timeout=25)
            ans = clean(ans)
        except Exception as e:
            ans = ''
        predictions.append(ans)
        if (i + 1) % 20 == 0:
            print(f'  {i+1}/{len(qa_pairs)} done...')

    out_path = out_dir / f'preds_{retriever_name.lower().replace(" ", "_")}.txt'
    out_path.write_text('\n'.join(predictions))
    metrics = evaluate(qa_pairs, predictions)
    print(f'  EM={metrics["em"]:.3f}  F1={metrics["f1"]:.3f}')
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recall-only', action='store_true')
    parser.add_argument('--out-dir', default='ablation_results')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    print('Loading corpus...')
    corpus = json.loads(CORPUS_PATH.read_text())
    qa_pairs = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    print(f'Corpus: {len(corpus)} chunks, QA: {len(qa_pairs)} pairs')

    print('Loading retrievers...')
    sparse = SparseRetriever(corpus, INDEX_DIR)
    dense = DenseRetriever(corpus, INDEX_DIR)
    hybrid = HybridRetriever(corpus, INDEX_DIR)

    retrievers = [
        ('Sparse (BM25)', sparse),
        ('Dense (FAISS)', dense),
        ('Hybrid (RRF)', hybrid),
    ]

    all_results = {}
    retrieval_data = {}

    print('\n=== Retrieval Recall Ablation ===')
    for name, retriever in retrievers:
        results, recall_metrics = run_retrieval_ablation(corpus, qa_pairs, name, retriever)
        all_results[name] = {'recall': recall_metrics}
        retrieval_data[name] = results

    if not args.recall_only:
        print('\n=== Full Pipeline EM/F1 Ablation ===')
        for name, _ in retrievers:
            metrics = run_pipeline_ablation(corpus, qa_pairs, name, retrieval_data[name], out_dir)
            all_results[name]['pipeline'] = metrics

    print('\n=== Summary ===')
    print(f'{"System":<20} {"Recall@5":>10} {"Recall@10":>10}', end='')
    if not args.recall_only:
        print(f' {"EM":>8} {"F1":>8}', end='')
    print()
    for name, metrics in all_results.items():
        r = metrics['recall']
        print(f'{name:<20} {r["recall@5"]:>10.3f} {r["recall@10"]:>10.3f}', end='')
        if 'pipeline' in metrics:
            p = metrics['pipeline']
            print(f' {p["em"]:>8.3f} {p["f1"]:>8.3f}', end='')
        print()

    (out_dir / 'results.json').write_text(json.dumps(all_results, indent=2))
    print(f'\nResults saved to {out_dir}/results.json')


if __name__ == '__main__':
    main()
