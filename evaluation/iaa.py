"""
inter-annotator agreement (iaa) computation.

usage:
    python evaluation/iaa.py --qa data/iaa_subset.jsonl --a2 data/annotator2_answers.txt
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.metrics import score_pair, normalize


def compute_iaa(qa_pairs: list, a2_answers: list) -> dict:
    """
    compare annotator 2's answers against annotator 1's answers (in qa_pairs).
    returns per-question results and aggregate statistics.
    """
    assert len(qa_pairs) == len(a2_answers), (
        f"length mismatch: {len(qa_pairs)} qa pairs vs {len(a2_answers)} a2 answers"
    )
    results = []
    for pair, a2 in zip(qa_pairs, a2_answers):
        refs = [r.strip() for r in pair['answer'].split('|')]
        em, f1 = score_pair(a2, refs)
        results.append({
            'question': pair['question'],
            'a1': pair['answer'],
            'a2': a2,
            'em': em,
            'f1': f1,
        })

    n = len(results)
    em_mean = sum(r['em'] for r in results) / n
    f1_mean = sum(r['f1'] for r in results) / n
    return {'em': em_mean, 'f1': f1_mean, 'n': n, 'details': results}


def main():
    parser = argparse.ArgumentParser(description='Compute inter-annotator agreement.')
    parser.add_argument('--qa', default='data/iaa_subset.jsonl',
                        help='jsonl file with questions and annotator 1 answers')
    parser.add_argument('--a2', default='data/annotator2_answers.txt',
                        help='text file with annotator 2 answers (one per line)')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    qa_pairs = [json.loads(l) for l in Path(args.qa).read_text().splitlines() if l.strip()]
    a2_answers = [l.strip() for l in Path(args.a2).read_text().splitlines() if l.strip()]

    report = compute_iaa(qa_pairs, a2_answers)

    print(f'inter-annotator agreement (n={report["n"]})')
    print(f'  exact match (em): {report["em"]:.3f}')
    print(f'  token f1:         {report["f1"]:.3f}')

    if args.verbose:
        print('\ndisagreements (f1 < 1.0):')
        for r in report['details']:
            if r['f1'] < 1.0:
                print(f'  q:  {r["question"][:70]}')
                print(f'  a1: {r["a1"]}')
                print(f'  a2: {r["a2"]}')
                print(f'  em={r["em"]:.2f} f1={r["f1"]:.2f}')
                print()


if __name__ == '__main__':
    main()
