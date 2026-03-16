"""
Post-processing ablation: compare no-clean vs. full _clean() on hybrid retrieval.
Uses 127 validation questions.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import _clean, RAGModel
from retrieval.hybrid import HybridRetriever
from llm import call_llm
from evaluation.metrics import evaluate

CORPUS_PATH = Path('data/eecs_corpus.json')
INDEX_DIR = Path('index')
QA_PATH = Path('data/validation_qa.jsonl')
MODEL = 'qwen/qwen-2.5-7b-instruct'
CONTEXT_K = 5
TOP_K = 10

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

def main():
    print('Loading corpus and retriever...')
    corpus = json.loads(CORPUS_PATH.read_text())
    qa_pairs = [json.loads(l) for l in QA_PATH.read_text().splitlines() if l.strip()]
    retriever = HybridRetriever(corpus, INDEX_DIR)

    raw_answers = []
    print(f'Running {len(qa_pairs)} questions through LLM...')
    for i, qa in enumerate(qa_pairs):
        chunks = retriever.search(qa['question'], top_k=TOP_K)
        prompt = build_prompt(qa['question'], chunks[:CONTEXT_K])
        try:
            ans = call_llm(query=prompt, system_prompt=_SYSTEM_PROMPT,
                           model=MODEL, max_tokens=64, temperature=0.0, timeout=25)
        except Exception:
            ans = ''
        raw_answers.append(ans)
        if (i+1) % 25 == 0:
            print(f'  {i+1}/{len(qa_pairs)}...')

    cleaned_answers = [_clean(a) for a in raw_answers]

    # Show examples where clean() changed the answer
    changed = [(qa['question'], raw, cl, qa['answer'])
               for qa, raw, cl in zip(qa_pairs, raw_answers, cleaned_answers)
               if raw.strip() != cl.strip()]
    print(f'\nClean() changed {len(changed)}/{len(qa_pairs)} answers')
    print('\nExamples:')
    for q, raw, cl, gold in changed[:8]:
        print(f'  Q: {q[:60]}')
        print(f'  Raw: {raw[:80]}')
        print(f'  Clean: {cl}  (gold: {gold})')
        print()

    r_raw = evaluate(qa_pairs, [a.strip() for a in raw_answers])
    r_clean = evaluate(qa_pairs, cleaned_answers)
    print(f'Without clean:  EM={r_raw["em"]:.3f}  F1={r_raw["f1"]:.3f}')
    print(f'With _clean():  EM={r_clean["em"]:.3f}  F1={r_clean["f1"]:.3f}')

    out = Path('ablation_results')
    out.mkdir(exist_ok=True)
    (out / 'preds_hybrid_noClean.txt').write_text('\n'.join(a.strip() for a in raw_answers))
    (out / 'preds_hybrid_fullClean.txt').write_text('\n'.join(cleaned_answers))
    print('Saved to ablation_results/')

if __name__ == '__main__':
    main()
