"""
offline script: crawl eecs.berkeley.edu -> clean -> chunk -> save corpus json.

usage:
    python scripts/build_corpus.py [--max-pages N] [--output PATH]
"""
import argparse
import json
import sys
from pathlib import Path

# allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from corpus.crawler import crawl
from corpus.cleaner import clean, chunk, deduplicate

START_URLS = [
    'https://eecs.berkeley.edu',
    'https://www2.eecs.berkeley.edu',
]


def main():
    parser = argparse.ArgumentParser(description='Build EECS retrieval corpus.')
    parser.add_argument('--max-pages', type=int, default=2000,
                        help='max pages to crawl per start url (default: 2000)')
    parser.add_argument('--output', type=str, default='data/eecs_corpus.json',
                        help='output corpus json path')
    parser.add_argument('--chunk-size', type=int, default=200)
    parser.add_argument('--overlap', type=int, default=50)
    parser.add_argument('--delay', type=float, default=0.3,
                        help='seconds between requests (default: 0.3)')
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'crawling up to {args.max_pages} pages from {START_URLS}...')
    crawled = crawl(START_URLS, max_pages=args.max_pages, delay=args.delay)
    print(f'collected {len(crawled)} pages. cleaning and chunking...')

    all_chunks = []
    for url, html in crawled.items():
        title, text = clean(html)
        if not text or len(text.split()) < 30:
            continue
        chunks = chunk(text, url, title, args.chunk_size, args.overlap)
        all_chunks.extend(chunks)

    all_chunks = deduplicate(all_chunks)
    print(f'total chunks after dedup: {len(all_chunks)}')

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f'saved to {output_path}')


if __name__ == '__main__':
    main()
