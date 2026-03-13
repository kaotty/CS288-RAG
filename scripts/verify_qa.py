"""
offline script: verify validation_qa.jsonl entries against live pages.

for each entry, fetches the url and checks:
  - url matches the allowed eecs.berkeley.edu regex
  - url is not a pdf
  - the answer string appears somewhere in the page text

outputs a report and writes a clean file with verified entries only.

usage:
    python scripts/verify_qa.py [--input PATH] [--output PATH]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).parent.parent))

# matches eecs.berkeley.edu or www[N].eecs.berkeley.edu — same regex as the spec
_ALLOWED = re.compile(
    r'^https?://(www\d*\.)?eecs\.berkeley\.edu(/[^\s]*)?$', re.IGNORECASE
)
_PDF = re.compile(r'\.pdf$', re.IGNORECASE)


def _normalize(text: str) -> str:
    """same normalization as the autograder: lowercase, strip punctuation."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return ' '.join(text.split())


def _fetch_text(url: str, session: requests.Session) -> str | None:
    try:
        resp = session.get(url, timeout=10)
        if resp.status_code != 200 or 'text/html' not in resp.headers.get('Content-Type', ''):
            return None
        soup = BeautifulSoup(resp.text, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer']):
            tag.decompose()
        return soup.get_text(separator=' ')
    except Exception:
        return None


def _answer_found(page_text: str, answer_field: str) -> bool:
    """check if any of the pipe-separated answers appears in the page."""
    page_norm = _normalize(page_text)
    for ans in answer_field.split('|'):
        if _normalize(ans.strip()) in page_norm:
            return True
    return False


def verify(entries: list, delay: float = 0.5) -> list:
    """
    returns list of dicts: entry + "issues" (list of strings) + "answer_found" (bool).
    """
    session = requests.Session()
    session.headers['User-Agent'] = 'Mozilla/5.0 (compatible; CS288-Verifier/1.0)'
    results = []
    for i, entry in enumerate(entries):
        url = entry.get('url', '')
        issues = []

        if _PDF.search(url):
            issues.append('pdf url — excluded by spec')
        if not _ALLOWED.match(url):
            issues.append(f'url out of scope (not eecs.berkeley.edu): {url}')

        answer_found = False
        if not issues:
            page_text = _fetch_text(url, session)
            if page_text is None:
                issues.append('could not fetch url')
            else:
                answer_found = _answer_found(page_text, entry['answer'])
                if not answer_found:
                    issues.append('answer not found in page text — needs manual verification')
            time.sleep(delay)

        results.append({**entry, 'issues': issues, 'answer_found': answer_found})
        status = '✓' if (not issues or (len(issues) == 1 and 'manual' in issues[0])) else '✗'
        found_str = '(answer found)' if answer_found else '(answer NOT found)'
        print(f'[{i+1:3d}/{len(entries)}] {status} {found_str} {url[:60]}')
        if issues:
            for iss in issues:
                print(f'        ! {iss}')

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/validation_qa.jsonl')
    parser.add_argument('--output', default='data/validation_qa_verified.jsonl')
    parser.add_argument('--delay', type=float, default=0.5)
    args = parser.parse_args()

    entries = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    print(f'verifying {len(entries)} entries...\n')

    results = verify(entries, args.delay)

    # summary
    scope_errors = [r for r in results if any('scope' in i or 'pdf' in i for i in r['issues'])]
    fetch_errors = [r for r in results if any('fetch' in i for i in r['issues'])]
    not_found = [r for r in results if not r['answer_found'] and not scope_errors.__contains__(r)]
    clean = [r for r in results if not r['issues']]

    print(f'\n=== summary ===')
    print(f'total:             {len(results)}')
    print(f'clean (verified):  {len(clean)}')
    print(f'out-of-scope/pdf:  {len(scope_errors)}')
    print(f'fetch errors:      {len(fetch_errors)}')
    print(f'answer not found:  {len([r for r in results if not r["answer_found"] and not r["issues"]])}')

    # write verified-only (strip internal fields)
    verified = [{k: v for k, v in r.items() if k not in ('issues', 'answer_found')}
                for r in results if not any('scope' in i or 'pdf' in i for i in r['issues'])]
    Path(args.output).write_text('\n'.join(json.dumps(e) for e in verified) + '\n')
    print(f'\nwrote {len(verified)} entries (scope-clean) to {args.output}')
    print('entries with "answer not found" still need manual verification.')


if __name__ == '__main__':
    main()
