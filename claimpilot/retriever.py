"""RAG retrieval: find the policy clauses most relevant to a question.

We use BM25, a classic keyword-ranking formula (the same family search engines
used before neural embeddings). It needs no API calls and no extra packages,
and it is easy to explain in an interview. Each "### CLAUSE-ID Title" heading
in data/policy_docs/*.md becomes one chunk.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "is", "are", "be", "by",
    "we", "will", "it", "its", "this", "that", "as", "at", "up", "any", "if", "not", "with",
    "from", "was", "has", "have", "per", "our", "your", "you", "what", "which",
}

CLAUSE_HEADING = re.compile(r"^###\s+([A-Z]+-\d+\.\d+)\s+(.*)$")


SUFFIXES = ("isation", "ization", "ation", "ional", "al", "ing", "ies", "es", "s", "ed")


def stem(word: str) -> str:
    """Very small stemmer so 'accidental'/'accident' and 'damaged'/'damage' match."""
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[: -len(suffix)]
            break
    return word.rstrip("e") if len(word) > 4 else word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


@dataclass
class Chunk:
    clause_id: str      # e.g. MOTOR-5.2
    product: str        # motor | health | home
    title: str
    text: str

    @property
    def is_exclusion(self) -> bool:
        # By our document convention, section 5 of every wording lists exclusions.
        return self.clause_id.split("-")[1].startswith("5.")


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        product = path.stem
        current: Chunk | None = None
        for line in path.read_text(encoding="utf-8").splitlines():
            match = CLAUSE_HEADING.match(line.strip())
            if match:
                current = Chunk(match.group(1), product, match.group(2), "")
                chunks.append(current)
            elif line.startswith("#"):
                current = None          # a higher-level heading ends the clause
            elif current is not None and line.strip():
                current.text = (current.text + " " + line.strip()).strip()
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.title + " " + c.text) for c in chunks]
        self.avg_len = sum(len(t) for t in self.doc_tokens) / max(len(self.doc_tokens), 1)
        n = len(chunks)
        doc_freq = Counter(term for tokens in self.doc_tokens for term in set(tokens))
        # Rare words get a higher weight (inverse document frequency)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def _score(self, query_tokens: list[str], idx: int) -> float:
        tokens = self.doc_tokens[idx]
        counts = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            if term not in counts:
                continue
            tf = counts[term]
            norm = tf + self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
            score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / norm
        return score

    def search(self, query: str, product: str | None = None, top_k: int = 4) -> list[Chunk]:
        query_tokens = tokenize(query.replace("_", " "))
        scored = [
            (self._score(query_tokens, i), chunk)
            for i, chunk in enumerate(self.chunks)
            if product is None or chunk.product == product
        ]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]

    def get(self, clause_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.clause_id == clause_id), None)
