from collections import defaultdict
from collections.abc import Iterable


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[str]], top_k: int, *, rank_offset: int
) -> list[tuple[str, float]]:
    """Combine rankings of unique image IDs with equal weights."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, image_id in enumerate(ranking, start=1):
            scores[image_id] += 1 / (rank_offset + rank)
    return sorted(scores.items(), key=lambda match: (-match[1], match[0]))[:top_k]
