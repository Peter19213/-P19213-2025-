from pathlib import Path
from typing import List, Tuple
import re
from collections import Counter
import math

def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(flags=re.UNICODE)
    return [t for t in text.split() if len(t) > 2]

def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(a[k] * b.get(k, 0) for k in a)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

def search_docs(docs_folder: Path, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
    """Επιστρέφει λίστα (filename, snippet, score)."""
    q_tokens = _tokenize(query)
    q_vec = Counter(q_tokens)

    results = []
    for p in docs_folder.glob("*.txt"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        tokens = _tokenize(text)
        vec = Counter(tokens)
        score = _cosine(q_vec, vec)

        snippet = text[:600].strip()
        results.append((p.name, snippet, score))

    results.sort(key=lambda x: x[2], reverse=True)
    return results[:top_k]
