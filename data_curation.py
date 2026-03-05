import requests
from bs4 import BeautifulSoup
import json
import time
from tqdm import tqdm
from urllib.parse import urljoin, urlparse
from collections import deque
from resiliparse.extract.html2text import extract_plain_text

def crawl(start_url: str, max_pages: int) -> dict:
    """
    Crawl the Berkeley EECS pages with BFS.
    start_url: a url prefix, could be "https://eecs.berkeley.edu" or "https://www2.eecs.berkeley.edu"
    max_pages: an upper bound of the number of pages we store
    Output a dictionary with the form (url, html content).
    """
    
    visited = set()
    queue = deque([start_url])
    crawled_data = {}
    ignore_extensions = ('.pdf', '.jpg', '.jpeg', '.png', '.mp4', '.zip', '.tar', '.gz')

    while queue and len(crawled_data) < max_pages:
        current_url = queue.popleft()

        response = requests.get(current_url, timeout=5)
        if response.status_code == 200 and 'text/html' in response.headers.get('Content-Type', ''):
            crawled_data[current_url] = response.text
            print(f'Successfully crawled {len(crawled_data)} pages!')

            soup = BeautifulSoup(response.text, 'html.parser')
            links = soup.find_all('a', href=True)
            for link in links:
                next_url = urljoin(current_url, link['href'])
                parsed_next_url = urlparse(next_url)
                netloc, path = parsed_next_url.netloc, parsed_next_url.path
                valid = not path.lower().endswith(ignore_extensions)
                parsed_next_url = parsed_next_url._replace(fragment="").geturl().rstrip('/') # delete '#' and '/'
                if 'eecs.berkeley.edu' in netloc and valid and parsed_next_url not in visited:
                    visited.add(parsed_next_url)
                    queue.append(parsed_next_url)
            time.sleep(1)
    
    return crawled_data

def clean(html_content: str) -> str:
    """
    Use resiliparse to clean the html content.
    html_content: the crawled data in html form.
    Output plain text.
    """

    clean_text = extract_plain_text(html_content, main_content=True, alt_texts=False)
    clean_text = ' '.join(clean_text.split())
    
    return clean_text

def chunk(text: str, url: str, chunk_size: int, overlap: int) -> list:
    """
    Divide the clean text into chunks.
    text: the clean text after applying resiliparse.
    url: the source of the text.
    chunk_size: the size of each chunk.
    overlap: the overlapping size of adjacent chunks.
    Output a list of dictionary [{"url": url_placeholder, "text":text_placeholder}].
    """
    words = text.split()
    word_num = len(words)
    chunks = []
    
    if word_num <= chunk_size:
        chunks.append({"url": url, "text": " ".join(words)})
        return chunks

    for i in range(0, word_num, chunk_size - overlap):
        chunk_words = words[i : i + chunk_size]
        current_chunk = " ".join(chunk_words)
        chunks.append({"url": url, "text": current_chunk})
            
    return chunks

if __name__ == "__main__":
    start_urls = ["https://eecs.berkeley.edu/", "https://www2.eecs.berkeley.edu"]
    max_pages_per_start_url = 50 
    chunk_size = 200
    overlap = 30
    output_path = "data/eecs_corpus.json"
    all_chunks = []

    for start_url in start_urls:
        crawled_data = crawl(start_url, max_pages_per_start_url)
        for url, html in crawled_data.items():
            clean_data = clean(html)
            chunk_data = chunk(clean_data, url, chunk_size, overlap)
            all_chunks.extend(chunk_data)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=4)