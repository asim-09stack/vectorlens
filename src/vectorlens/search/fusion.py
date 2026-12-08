"""Rank fusion.

Combining a lexical and a vector retriever requires reconciling two score
scales that have nothing in common: BM25 is unbounded and corpus-dependent,
cosine similarity sits in [-1, 1]. Normalising them into comparability is
fragile — the normalisation itself becomes a tuning parameter that drifts with
the corpus.

Reciprocal Rank Fusion sidesteps this by discarding the scores and using only
the ranks, which is why it is the default here. Score-based fusion is also
provided for the case where a caller genuinely wants magnitude to matter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

#: Dampens the influence of top ranks; 60 is the value from the original paper.
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
    limit: int = 10,
) -> list[tuple[str, float, dict[str, int], dict[str, float]]]:
    """Fuse several ranked lists into one.

    Each retriever contributes ``weight / (k + rank)`` for every document it
    returns. A document ranked highly by one retriever and missed entirely by
    another still surfaces, which is the behaviour that makes hybrid search
    better than either half.

    :param rankings: retriever name -> ranked ``(doc_id, score)`` list, best first.
    :param k: rank damping constant. Larger values flatten the curve, making
        agreement across retrievers matter more than any single top hit.
    :returns: ``(doc_id, fused_score, ranks, component_scores)``, best first.
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    fused: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    components: dict[str, dict[str, float]] = {}

    for name, ranked in rankings.items():
        weight = (weights or {}).get(name, 1.0)
        for position, (doc_id, score) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + position)
            ranks.setdefault(doc_id, {})[name] = position
            components.setdefault(doc_id, {})[name] = score

    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return [
        (doc_id, score, ranks.get(doc_id, {}), components.get(doc_id, {}))
        for doc_id, score in ordered[:limit]
    ]


def normalized_score_fusion(
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    *,
    weights: Mapping[str, float] | None = None,
    limit: int = 10,
) -> list[tuple[str, float, dict[str, int], dict[str, float]]]:
    """Fuse by min-max normalising each retriever's scores, then summing.

    Keeps magnitude information that RRF throws away — useful when one
    retriever is far more confident than the other — at the cost of being
    sensitive to outliers and to the shape of each score distribution.
    """
    fused: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    components: dict[str, dict[str, float]] = {}

    for name, ranked in rankings.items():
        if not ranked:
            continue
        weight = (weights or {}).get(name, 1.0)
        scores = [score for _, score in ranked]
        lowest, highest = min(scores), max(scores)
        spread = highest - lowest

        for position, (doc_id, score) in enumerate(ranked, start=1):
            # A degenerate spread means every hit is equally good; give them
            # all full credit rather than dividing by zero.
            normalized = 1.0 if spread == 0 else (score - lowest) / spread
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * normalized
            ranks.setdefault(doc_id, {})[name] = position
            components.setdefault(doc_id, {})[name] = score

    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return [
        (doc_id, score, ranks.get(doc_id, {}), components.get(doc_id, {}))
        for doc_id, score in ordered[:limit]
    ]
