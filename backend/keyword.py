import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping
from itertools import pairwise
from math import log1p
from pathlib import Path
from unicodedata import normalize

from .config import BM25Config

_WORDS = re.compile(r"[^\W_]+")


def _terms(text: str) -> Iterator[str]:
    words = _WORDS.findall(normalize("NFC", text.casefold()))
    yield from words
    # Keep adjacent phrases such as "red card" alongside individual words.
    for left, right in pairwise(words):
        yield f"{left} {right}"


def load_captions(path: Path, image_ids: Collection[str]) -> dict[str, str]:
    captions = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            image_id, text = row["image_id"], row["caption_en"].strip()
            if image_id in captions:
                raise ValueError(f"Duplicate caption for {image_id}")
            if not _WORDS.search(text):
                raise ValueError(f"Empty caption for {image_id}")
            captions[image_id] = text
    expected = set(image_ids)
    missing = sorted(expected - captions.keys())
    unknown = sorted(captions.keys() - expected)
    if missing or unknown:
        raise ValueError(f"Caption IDs do not match the corpus: missing={missing}, unknown={unknown}")
    return captions


class BM25Index:
    def __init__(self, captions: Mapping[str, str], config: BM25Config):
        counts = {image_id: Counter(_terms(text)) for image_id, text in captions.items()}
        lengths = {image_id: terms.total() for image_id, terms in counts.items()}
        document_frequency = Counter(term for terms in counts.values() for term in terms)
        size = len(counts)
        average_length = sum(lengths.values()) / size
        idf = {term: log1p((size - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}

        # All document-side BM25 weights are fixed until the corpus changes.
        postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
        k1, b = config.k1, config.b
        for image_id, terms in counts.items():
            length_norm = k1 * (1 - b + b * lengths[image_id] / average_length)
            for term, tf in terms.items():
                weight = idf[term] * (tf * (k1 + 1)) / (tf + length_norm)
                postings[term].append((image_id, weight))
        self._postings = postings

    def rank(self, query: str, top_k: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        # Sum in a fixed order so term order cannot change ties through rounding.
        for term in sorted(set(_terms(query))):
            for image_id, weight in self._postings.get(term, ()):
                scores[image_id] += weight
        return sorted(scores.items(), key=lambda match: (-match[1], match[0]))[:top_k]
