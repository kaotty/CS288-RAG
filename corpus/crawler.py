"""
bfs web crawler for eecs.berkeley.edu.
produces a dict of {url: html_content}.
"""
import time
import re
from collections import deque
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# file extensions to skip
_SKIP_EXTENSIONS = re.compile(
    r'\.(pdf|jpg|jpeg|png|gif|svg|mp4|mp3|zip|tar|gz|bz2|exe|dmg|iso|doc|docx|ppt|pptx|xls|xlsx)$',
    re.IGNORECASE,
)
_EECS_DOMAIN = re.compile(r'(^|\.)(eecs|www2\.eecs)\.berkeley\.edu$')


def _is_valid_url(url: str, visited: set) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https'):
        return False
    if not _EECS_DOMAIN.search(parsed.netloc):
        return False
    if _SKIP_EXTENSIONS.search(parsed.path):
        return False
    # normalize and check visited
    normalized = parsed._replace(fragment='', query='').geturl().rstrip('/')
    return normalized not in visited


def crawl(start_urls: list, max_pages: int, delay: float = 0.3) -> dict:
    """
    bfs crawl from start_urls, collecting up to max_pages html pages.
    returns {url: html_string}.
    """
    visited = set()
    queue = deque()
    for u in start_urls:
        norm = urlparse(u)._replace(fragment='', query='').geturl().rstrip('/')
        visited.add(norm)
        queue.append(norm)

    crawled = {}
    session = requests.Session()
    session.headers['User-Agent'] = 'Mozilla/5.0 (compatible; CS288-RAG-Crawler/1.0)'

    while queue and len(crawled) < max_pages:
        url = queue.popleft()
        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                continue
            ct = resp.headers.get('Content-Type', '')
            if 'text/html' not in ct:
                continue
            crawled[url] = resp.text
            if len(crawled) % 100 == 0:
                print(f'crawled {len(crawled)} pages...')

            soup = BeautifulSoup(resp.text, 'html.parser')
            for tag in soup.find_all('a', href=True):
                next_url = urljoin(url, tag['href'])
                norm = urlparse(next_url)._replace(fragment='', query='').geturl().rstrip('/')
                if _is_valid_url(norm, visited):
                    visited.add(norm)
                    queue.append(norm)
        except Exception:
            continue
        time.sleep(delay)

    print(f'done: {len(crawled)} pages crawled.')
    return crawled
