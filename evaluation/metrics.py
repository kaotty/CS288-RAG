"""
evaluation metrics: exact match (em), token-level f1, retrieval recall.

usage (local evaluation against validation set):
    python evaluation/metrics.py data/validation_qa.jsonl data/answers.txt
"""
import json
import re
import string
import sys
from pathlib import Path


def normalize(text: str) -> str:
    """lowercase and remove punctuation, matching the autograder's normalization."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(text.split())


def _token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score_pair(pred: str, references: list[str]) -> tuple[float, float]:
    """return (em, f1) against the best matching reference."""
    pred_norm = normalize(pred)
    em = max(float(pred_norm == normalize(r)) for r in references)
    f1 = max(_token_f1(pred, r) for r in references)
    return em, f1


def evaluate(qa_pairs: list[dict], predictions: list[str]) -> dict:
    """
    qa_pairs: list of {"question", "answer", ...} where answer may be pipe-separated.
    predictions: list of predicted strings, aligned with qa_pairs.
    returns {"em": float, "f1": float, "n": int}.
    """
    em_total, f1_total = 0.0, 0.0
    for pair, pred in zip(qa_pairs, predictions):
        refs = [r.strip() for r in pair['answer'].split('|')]
        em, f1 = score_pair(pred, refs)
        em_total += em
        f1_total += f1
    n = len(qa_pairs)
    return {'em': em_total / n if n else 0.0, 'f1': f1_total / n if n else 0.0, 'n': n}


def main():
    if len(sys.argv) < 3:
        print('usage: python evaluation/metrics.py <qa_jsonl> <predictions_txt>')
        sys.exit(1)

    qa_path = Path(sys.argv[1])
    pred_path = Path(sys.argv[2])

    qa_pairs = [json.loads(l) for l in qa_path.read_text().splitlines() if l.strip()]
    predictions = [l.strip() for l in pred_path.read_text().splitlines() if l.strip()]

    if len(predictions) < len(qa_pairs):
        print(f'warning: {len(predictions)} predictions for {len(qa_pairs)} questions')

    predictions = predictions[:len(qa_pairs)]
    results = evaluate(qa_pairs, predictions)
    print(f'n={results["n"]}  EM={results["em"]:.3f}  F1={results["f1"]:.3f}')


if __name__ == '__main__':
    main()
