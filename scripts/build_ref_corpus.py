"""
Build corpus from the released reference corpus (eecs_text_bs_rewritten.jsonl).
Supplements with our www2 chunks for URLs not covered by the reference corpus.

Usage:
    python scripts/build_ref_corpus.py
"""
import json
import re
import sys
import hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from corpus.cleaner import chunk, deduplicate


def extract_title_from_markdown(text: str) -> str:
    """Extract page title from first # heading in markdown text."""
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r'^#{1,3}\s+(.+)', line)
        if m:
            return m.group(1).strip()
    return ''


def clean_markdown(text: str) -> str:
    """Strip markdown syntax to plain text for chunking."""
    # Remove heading markers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', text)
    # Remove inline links [text](url) -> text
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    # Remove bare URLs
    text = re.sub(r'https?://\S+', '', text)
    # Remove horizontal rules
    text = re.sub(r'^[-*]{3,}\s*$', '', text, flags=re.MULTILINE)
    # Collapse whitespace
    lines = [' '.join(line.split()) for line in text.splitlines()]
    lines = [l for l in lines if l]
    return ' '.join(lines)


def main():
    ref_path = Path('data/eecs_text_bs_rewritten.jsonl')
    our_corpus_path = Path('data/eecs_corpus.json')
    output_path = Path('data/eecs_corpus.json')  # overwrite in place

    # Load reference corpus
    print(f'Loading reference corpus from {ref_path}...')
    with open(ref_path, encoding='utf-8') as f:
        ref_docs = [json.loads(l) for l in f]
    print(f'  {len(ref_docs)} reference documents')

    # Chunk reference corpus
    ref_chunks = []
    ref_urls_norm = set()
    skipped = 0
    for doc in ref_docs:
        url = doc['url']
        text = doc.get('text', '')
        if not text or len(text.split()) < 20:
            skipped += 1
            continue

        title = extract_title_from_markdown(text)
        clean_text = clean_markdown(text)

        if len(clean_text.split()) < 20:
            skipped += 1
            continue

        chunks = chunk(clean_text, url, title, chunk_size=200, overlap=50)
        ref_chunks.extend(chunks)

        # track normalized URL
        ref_urls_norm.add(url.split('?')[0].rstrip('/').lower())

    print(f'  {len(ref_chunks)} chunks from reference corpus ({skipped} docs skipped)')

    # Load our existing corpus, keep www2 chunks from URLs not in reference corpus
    print(f'Loading our corpus from {our_corpus_path}...')
    with open(our_corpus_path, encoding='utf-8') as f:
        our_chunks = json.load(f)
    print(f'  {len(our_chunks)} existing chunks')

    supplement_chunks = []
    for c in our_chunks:
        url_norm = c['url'].split('?')[0].rstrip('/').lower()
        # Add chunks from URLs not covered by reference corpus
        if url_norm not in ref_urls_norm:
            supplement_chunks.append(c)

    print(f'  {len(supplement_chunks)} supplement chunks from uncovered URLs')

    # Merge and deduplicate
    all_chunks = ref_chunks + supplement_chunks
    all_chunks = deduplicate(all_chunks)
    print(f'Total after dedup: {len(all_chunks)} chunks')

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f'Saved to {output_path}')


if __name__ == '__main__':
    main()
