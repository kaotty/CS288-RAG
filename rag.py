"""
main rag model: loads pre-built indices and answers questions via hybrid retrieval + llm.
"""
import json
import re
from pathlib import Path

from llm import call_llm
from retrieval.hybrid import HybridRetriever

CORPUS_PATH = Path('data/eecs_corpus.json')
INDEX_DIR = Path('index')
TOP_K = 15       # candidates from retrieval
CONTEXT_K = 10   # top chunks passed to the llm
MODEL = 'meta-llama/llama-3.1-8b-instruct'

_SYSTEM_PROMPT = (
    'You are an assistant answering factoid questions about UC Berkeley EECS. '
    'Answer using ONLY information in the provided context. '
    'Your ENTIRE response must be ONLY the answer — nothing else. '
    'Correct response examples: "CS 162", "4", "John Wawrzynek", "Stanford University", "12%", "1968", "EE 120", "Yes", "No". '
    'Always include spaces in course codes (e.g. "CS 162" not "CS162"). '
    'For yes/no questions, answer "Yes" or "No" based on what the context implies. '
    'Use digits for numbers (e.g. "4" not "four", "2" not "two"). '
    'NEVER write a sentence. NEVER explain. NEVER include the question. '
    'If the answer cannot be determined from the context, respond with exactly: unknown'
)

_STRIP_PREFIXES = (
    'the answer is ',
    'answer: ',
    'answer is ',
    'based on the context, ',
    'based on the information provided, ',
    'based on the provided context, ',
    'according to the context, ',
    'according to the provided context, ',
    'according to the information provided, ',
    #'according to the information provided in the sources, ',
    #'based on the information in the context, ',
)

_IS_PATTERN = re.compile(r'\b(?:is|was|are|were)\s+(.{1,80})$', re.IGNORECASE)

_WORD_TO_NUM = {
    'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
    'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
    'ten': '10', 'eleven': '11', 'twelve': '12', 'thirteen': '13',
    'fourteen': '14', 'fifteen': '15', 'sixteen': '16', 'seventeen': '17',
    'eighteen': '18', 'nineteen': '19', 'twenty': '20', 'thirty': '30',
    'forty': '40', 'fifty': '50', 'sixty': '60', 'seventy': '70',
    'eighty': '80', 'ninety': '90', 'hundred': '100',
}
_MONTH_TO_NUM = {
    'january': '1', 'february': '2', 'march': '3', 'april': '4',
    'may': '5', 'june': '6', 'july': '7', 'august': '8',
    'september': '9', 'october': '10', 'november': '11', 'december': '12',
}
# "received/did/earned X from INSTITUTION" – avoid matching "at Berkeley"
_FROM_VERB = re.compile(
    r'\b(?:received|earned|did|got|completed|obtained|studied|trained|holds?|worked|graduated)\b'
    r'.{0,60}?\b(?:from|at)\s+([A-Z][A-Za-z &,\.\']+?)(?:\s+in\s+[A-Z][a-z]|\s*[,;.]|$)',
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    """strip common llm verbosity artifacts from a predicted answer."""
    text = text.replace('\n', ' ').replace('**', '').strip()
    low = text.lower()
    for prefix in _STRIP_PREFIXES:
        if low.startswith(prefix):
            text = text[len(prefix):].strip()
            low = text.lower()
    # "ACRONYM stands for EXPANSION" -> EXPANSION
    m_stands = re.match(r'^[A-Z]{2,10}\s+stands\s+for\s+', text)
    if m_stands:
        text = text[m_stands.end():].strip()
    # strip trailing "at Berkeley EECS" / "at UC Berkeley" qualifiers
    text = re.sub(
        r'\s+at\s+(?:Berkeley\s+EECS|UC\s+Berkeley|the\s+University\s+of\s+California\b[^,]*)\s*$',
        '', text, flags=re.IGNORECASE,
    ).strip()
    # "at least N" / "over N" / "more than N" -> N
    m_quant = re.match(
        r'^(?:at least|over|more than|approximately|about|roughly)\s+(\d+(?:\.\d+)?(?:\+)?)',
        text, re.IGNORECASE,
    )
    if m_quant:
        text = m_quant.group(1)
    # For long sentences: extract "from/at INSTITUTION" when preceded by affiliation verb
    if len(text.split()) > 6:
        extracted = False
        m_from = _FROM_VERB.search(text)
        if m_from:
            candidate = m_from.group(1).strip().rstrip(',;.')
            if 1 <= len(candidate.split()) <= 5 and 'berkeley' not in candidate.lower():
                text = candidate
                extracted = True
        if not extracted and re.search(r'\b(?:received|earned|got|completed|obtained|graduated)\b', text, re.IGNORECASE):
            # "received PhD in 2015 from …" -> "2015"
            m_year = re.search(r'\bin\s+(\d{4})\b', text)
            if m_year:
                text = m_year.group(1)
    # take only first sentence if multi-sentence response (guard against abbrev. splits)
    if '. ' in text and len(text.split()) > 8:
        first_sent = text.split('. ')[0]
        if len(first_sent.split()) > 3:
            text = first_sent
    text = text.rstrip('.')
    # if still a long sentence with "is/was <answer>" pattern, extract the answer
    if len(text.split()) > 5:
        m = _IS_PATTERN.search(text)
        if m:
            candidate = m.group(1).strip().rstrip('.')
            if len(candidate.split()) <= 8:
                text = candidate
    # "established in 1968" / "founded in 1968" -> "1968"
    m2 = re.search(r'\bin\s+(\d{4})\s*$', text)
    if m2:
        text = m2.group(1)
    # strip leading article: "a 3.0" -> "3.0", "an X" -> "X"
    text = re.sub(r'^(?:a|an|the)\s+', '', text, flags=re.IGNORECASE)
    # strip parenthetical clarifications: "3.0 (B average)" -> "3.0"
    text = re.sub(r'\s*\([^)]+\)', '', text).strip()
    # strip scale qualifiers: "3.0 on a 4.0 scale" -> "3.0"
    text = re.sub(r'\s+on\s+a\s+[\d.]+\s+(?:point\s+)?scale', '', text, flags=re.IGNORECASE).strip()
    # single number word -> digit (e.g. "Four" -> "4")
    if text.lower() in _WORD_TO_NUM:
        text = _WORD_TO_NUM[text.lower()]
    # "Graded units of X" / "units of X" -> X (course number extraction)
    m_units = re.match(r'^(?:graded\s+)?units\s+of\s+(.+)', text, re.IGNORECASE)
    if m_units:
        text = m_units.group(1).strip()
    # "A, B, and C" list -> take first item (for single-answer questions)
    m_list = re.match(r'^([^,]+),\s+[A-Z].+\band\b', text)
    if m_list and text.count(',') >= 2:
        text = m_list.group(1).strip()
    # fix missing space in course codes: "CS162" -> "CS 162", "EE120" -> "EE 120"
    text = re.sub(r'\b([A-Z]{1,5})(\d)', r'\1 \2', text)
    # "N ACRONYM ..." (e.g. "6 ACM A.M. Turing Awards") -> "N"
    m_na = re.match(r'^(\d+(?:\.\d+)?)\s+[A-Z]{2,}', text)
    if m_na and len(text.split()) > 2:
        text = m_na.group(1)
    # strip trailing noun after ordinal: "third semester" -> "third"
    text = re.sub(
        r'^(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+\w+$',
        r'\1', text, flags=re.IGNORECASE,
    )
    return text.strip()


class RAGModel:
    def __init__(
        self,
        corpus_path: Path = CORPUS_PATH,
        index_dir: Path = INDEX_DIR,
    ):
        with open(corpus_path, encoding='utf-8') as f:
            corpus = json.load(f)
        self.retriever = HybridRetriever(corpus, index_dir)

    def _build_prompt(self, question: str, chunks: list) -> str:
        context_parts = []
        for i, c in enumerate(chunks):
            context_parts.append(f'[{i+1}] (source: {c["url"]})\n{c["text"]}')
        context = '\n\n'.join(context_parts)
        return f'Context:\n{context}\n\nQuestion: {question}\nAnswer:'

    def predict(self, questions: list[str]) -> list[str]:
        answers = []
        for question in questions:
            chunks = self.retriever.search(question, top_k=TOP_K)
            prompt = self._build_prompt(question, chunks[:CONTEXT_K])
            try:
                answer = call_llm(
                    query=prompt,
                    system_prompt=_SYSTEM_PROMPT,
                    model=MODEL,
                    max_tokens=64,
                    temperature=0.0,
                    timeout=25,
                )
                answer = _clean(answer)
                # "how long ago" question: if answer is a year, compute elapsed years
                if re.search(r'\bhow long ago\b', question, re.IGNORECASE):
                    m_yr = re.fullmatch(r'\d{4}', answer.strip())
                    if m_yr:
                        answer = str(2026 - int(answer.strip()))
            except Exception:
                answer = ''
            answers.append(answer)
        return answers
