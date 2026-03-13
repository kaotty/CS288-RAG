"""
evaluation entry point called by run.sh.

usage:
    python3 evaluate_rag_model.py <questions_txt> <predictions_out>
"""
import argparse
import time
from pathlib import Path

from rag import RAGModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_path', help='path to questions txt (one per line)')
    parser.add_argument('output_path', help='path to write predictions txt')
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)

    with input_path.open(encoding='utf-8') as f:
        questions = [line.strip() for line in f if line.strip()]

    model = RAGModel()

    start = time.perf_counter()
    answers = model.predict(questions)
    elapsed = time.perf_counter() - start
    print(f'predicted {len(answers)} answers in {elapsed:.1f}s ({elapsed/max(len(answers),1):.2f}s/q)')

    if len(answers) != len(questions):
        raise RuntimeError(
            f'answer count {len(answers)} != question count {len(questions)}'
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as f:
        for ans in answers:
            f.write((ans or '').replace('\n', ' ').strip() + '\n')

    print(f'saved to {output_path}')


if __name__ == '__main__':
    main()
