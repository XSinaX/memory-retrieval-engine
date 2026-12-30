from models import RetrievalResult


def reciprocal_rank_fusion(rankings: list[list[str]], rank_constant: int = 60) -> list[str]:

    document_scores = {}
    for ranking in rankings:
        document_ids = set()

        for index, doc_id in enumerate(ranking):
            if doc_id in document_ids:
                continue

            document_ids.add(doc_id)
            contribution = 1 / (rank_constant + len(document_ids))
            document_scores[doc_id] = document_scores.get(doc_id, 0) + contribution

    return sorted(document_scores, key=document_scores.get, reverse=True)


def minmax_normalize(
    scores: dict[str, float],
) -> dict[str, float]:
    if not scores:
        raise ValueError("Cannot normalize an empty dictionary of scores.")
    min_score = min(scores.values())
    max_score = max(scores.values())
    if max_score == min_score:
        return {doc_id: 0.0 for doc_id in scores}
    return {doc_id: (score - min_score) / (max_score - min_score) for doc_id, score in scores.items()}


def weighted_score_fusion(
    bm25_scores: dict[str, float],
    dense_scores: dict[str, float],
    alpha: float = 0.5,
) -> RetrievalResult:
    if bm25_scores.keys() != dense_scores.keys():
        raise ValueError("Document IDs must match.")
    normalized_bm25_scores = minmax_normalize(bm25_scores)
    normalized_dense_scores = minmax_normalize(dense_scores)

    document_ids = set(normalized_bm25_scores.keys())
    fused_scores = {doc_id: 0.0 for doc_id in document_ids}
    for doc_id in document_ids:
        bm25_score = normalized_bm25_scores.get(doc_id, 0.0)
        dense_score = normalized_dense_scores.get(doc_id, 0.0)
        fused_scores[doc_id] = alpha * bm25_score + (1 - alpha) * dense_score
    sorted_doc_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return RetrievalResult(ranking=sorted_doc_ids, scores=fused_scores)
