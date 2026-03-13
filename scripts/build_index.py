"""
offline script: load corpus and pre-build faiss + bm25 indices -> index/.

must be run after build_corpus.py.

usage:
    python scripts/build_index.py [--corpus PATH] [--index-dir PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.dense import DenseRetriever
from retrieval.sparse import SparseRetriever


def main():
    parser = argparse.ArgumentParser(description='Pre-build FAISS and BM25 indices.')
    parser.add_argument('--corpus', type=str, default='data/eecs_corpus.json')
    parser.add_argument('--index-dir', type=str, default='index')
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    index_dir = Path(args.index_dir)

    with open(corpus_path, encoding='utf-8') as f:
        corpus = json.load(f)
    print(f'loaded {len(corpus)} chunks from {corpus_path}')

    print('building dense (faiss) index...')
    dense = DenseRetriever(corpus, index_dir=None)
    dense.save_index(index_dir)
    print(f'faiss index saved to {index_dir}/faiss.index')

    print('building sparse (bm25) index...')
    sparse = SparseRetriever(corpus, index_dir=None)
    sparse.save_index(index_dir)
    print(f'bm25 index saved to {index_dir}/bm25.pkl')


if __name__ == '__main__':
    main()
