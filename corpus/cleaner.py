"""
html cleaning and chunking for the eecs corpus.
preserves page titles as chunk prefixes, handles tables, deduplicates.
"""
import re
import hashlib
from bs4 import BeautifulSoup


def _extract_title(soup: BeautifulSoup) -> str:
    tag = soup.find('title')
    if tag:
        return tag.get_text(strip=True)
    h1 = soup.find('h1')
    if h1:
        return h1.get_text(strip=True)
    return ''


def _table_to_text(table) -> str:
    """convert an html table to plain text rows."""
    rows = []
    for tr in table.find_all('tr'):
        cells = [td.get_text(separator=' ', strip=True) for td in tr.find_all(['td', 'th'])]
        if cells:
            rows.append(' | '.join(cells))
    return '\n'.join(rows)


def clean(html: str) -> tuple[str, str]:
    """
    extract (title, clean_text) from raw html.
    tables are converted to pipe-separated rows.
    returns (title, clean_text).
    """
    soup = BeautifulSoup(html, 'html.parser')
    title = _extract_title(soup)

    # remove noise tags
    for tag in soup(['script', 'style', 'nav', 'footer', 'head',
                     'noscript', 'iframe', 'form', 'button', 'aside']):
        tag.decompose()

    # replace tables with structured text before extracting body text
    for table in soup.find_all('table'):
        table_text = _table_to_text(table)
        table.replace_with(table_text)

    # extract text preserving newlines from block elements
    text = soup.get_text(separator='\n')
    # collapse blank lines and normalize whitespace within lines
    lines = [' '.join(line.split()) for line in text.splitlines()]
    lines = [l for l in lines if l]
    clean_text = ' '.join(lines)
    # collapse multiple spaces
    clean_text = re.sub(r' {2,}', ' ', clean_text).strip()
    return title, clean_text


def chunk(text: str, url: str, title: str, chunk_size: int = 200, overlap: int = 50) -> list:
    """
    split text into overlapping word-based chunks.
    each chunk is prefixed with the page title for context.
    returns list of {"url": ..., "title": ..., "text": ...}.
    """
    words = text.split()
    if not words:
        return []

    prefix = f'[Page: {title}] ' if title else ''
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk_words = words[i: i + chunk_size]
        if len(chunk_words) < 20:  # skip very short trailing chunks
            break
        chunk_text = prefix + ' '.join(chunk_words)
        chunks.append({'url': url, 'title': title, 'text': chunk_text})

    # if text is shorter than chunk_size, still include it
    if not chunks and words:
        chunks.append({'url': url, 'title': title, 'text': prefix + ' '.join(words)})

    return chunks


def deduplicate(chunks: list) -> list:
    """remove exact-duplicate chunks by text hash."""
    seen = set()
    result = []
    for c in chunks:
        h = hashlib.md5(c['text'].encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            result.append(c)
    return result
