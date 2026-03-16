"""
Compare all allowed LLM models on the validation set.
Run each model on N questions and compute F1.

Usage:
    conda activate cs288-rag
    python scripts/model_comparison.py [--n 30] [--full]
"""
import argparse, json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm import call_llm
from retrieval.hybrid import HybridRetriever
from retrieval.dense import DenseRetriever
from evaluation.metrics import evaluate

CORPUS_PATH = Path('data/eecs_corpus.json')
INDEX_DIR = Path('index')
QA_PATH = Path('data/validation_qa.jsonl')

MODELS = [
    'qwen/qwen-2.5-7b-instruct',   # current
    'qwen/qwen3-8b',
    'meta-llama/llama-3.1-8b-instruct',
    'meta-llama/llama-3-8b-instruct',
    'mistralai/mistral-7b-instruct',
]

# System prompts to test
PROMPTS = {
    'concise': (
        'You answer factoid questions about UC Berkeley EECS. '
        'Given context passages, output ONLY the answer — a name, number, year, or short phrase. '
        'No sentences. No explanation. Examples: "CS 162", "1968", "Stuart Russell", "Stanford University". '
        'If the answer is not in the context, output: unknown'
    ),
    'strict': (
        'You are a factoid QA system. Output ONLY the answer string. Nothing else.\n'
        'Rules:\n'
        '- Answer must come directly from the context\n'
        '- Maximum 5 words\n'
        '- No punctuation at the end\n'
        '- No "The answer is", no explanation\n'
        '- If not found: unknown\n'
        'Examples of correct output: "CS 162" | "1968" | "Dan Klein" | "Stanford University" | "3.0"'
    ),
    'current': (
        'You are an assistant answering factoid questions about UC Berkeley EECS. '
        'Answer using ONLY information in the provided context. '
        'Your ENTIRE response must be ONLY the answer — nothing else. '
        'Correct response examples: "CS 162", "4", "John Wawrzynek", "Stanford University", "12%", "1968", "EE 120". '
        'Always include spaces in course codes (e.g. "CS 162" not "CS162"). '
        'NEVER write a sentence. NEVER explain. NEVER include the question. '
        'If the answer is not in the context, respond with exactly: unknown'
    ),
}

def _clean(text: str) -> str:
    text = text.replace('\n', ' ').replace('**', '').strip()
    low = text.lower()
    for prefix in ('the answer is ', 'answer: ', 'answer is ', 'based on the context, ',
                   'based on the information provided, ', 'based on the provided context, ',
                   'according to the context, ', 'according to the provided context, ',
                   'according to the information provided, '):
        if low.startswith(prefix):
            text = text[len(prefix):].strip()
            low = text.lower()
    if '. ' in text and len(text.split()) > 8:
        first = text.split('. ')[0]
        if len(first.split()) > 3:
            text = first
    text = text.rstrip('.')
    text = re.sub(r'^(?:a|an|the)\s+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*\([^)]+\)', '', text).strip()
    text = re.sub(r'\b([A-Z]{1,5})(\d)', r'\1 \2', text)
    return text.strip()

def build_prompt(question, chunks, n=5):
    ctx = '\n\n'.join(f'[{i+1}] {c["text"]}' for i, c in enumerate(chunks[:n]))
    return f'Context:\n{ctx}\n\nQuestion: {question}\nAnswer:'

def run_eval(retriever, corpus, qa_pairs, model, system_prompt, context_k=5, label=''):
    preds = []
    for qa in qa_pairs:
        raw = retriever.search(qa['question'], top_k=10)
        chunks = [corpus[i] for i, _ in raw] if raw and isinstance(raw[0], tuple) else raw
        prompt = build_prompt(qa['question'], chunks, context_k)
        try:
            ans = call_llm(query=prompt, system_prompt=system_prompt,
                           model=model, max_tokens=64, temperature=0.0, timeout=25)
            ans = _clean(ans)
        except Exception:
            ans = ''
        preds.append(ans)
    metrics = evaluate(qa_pairs, preds)
    print(f'  {label:<55} EM={metrics["em"]:.3f}  F1={metrics["f1"]:.3f}')
    return metrics, preds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=30, help='questions to use for quick test')
    parser.add_argument('--full', action='store_true', help='use all 127 questions')
    parser.add_argument('--models', nargs='+', default=None, help='specific models to test')
    parser.add_argument('--prompt', default='current', choices=list(PROMPTS.keys()))
    parser.add_argument('--retriever', default='hybrid', choices=['hybrid', 'dense'])
    args = parser.parse_args()

    print('Loading corpus...')
    corpus = json.loads(CORPUS_PATH.read_text())
    all_qa = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    qa_pairs = all_qa if args.full else all_qa[:args.n]
    print(f'Using {len(qa_pairs)} questions')

    print(f'Loading {args.retriever} retriever...')
    if args.retriever == 'dense':
        retriever = DenseRetriever(corpus, INDEX_DIR)
    else:
        retriever = HybridRetriever(corpus, INDEX_DIR)

    models_to_test = args.models or MODELS
    system_prompt = PROMPTS[args.prompt]

    print(f'\n=== Model comparison (retriever={args.retriever}, prompt={args.prompt}, n={len(qa_pairs)}) ===')
    results = {}
    for model in models_to_test:
        short = model.split('/')[-1]
        t0 = time.time()
        metrics, preds = run_eval(retriever, corpus, qa_pairs, model, system_prompt, label=short)
        elapsed = time.time() - t0
        results[model] = {'em': metrics['em'], 'f1': metrics['f1'], 'time': elapsed}
        print(f'    ({elapsed:.0f}s, {elapsed/len(qa_pairs):.1f}s/q)')

    print('\n=== Ranking by F1 ===')
    for model, m in sorted(results.items(), key=lambda x: -x[1]['f1']):
        print(f'  {m["f1"]:.3f} F1 | {m["em"]:.3f} EM | {model}')

    out = Path('ablation_results/model_comparison.json')
    out.write_text(json.dumps(results, indent=2))
    print(f'\nSaved to {out}')

if __name__ == '__main__':
    main()
