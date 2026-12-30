import math
from random import Random
import numpy as np

from indexing import InvertedIndex
from models import RetrievalResult


def random_retrieve(document_ids: list[str], rng: Random) -> RetrievalResult:
    return RetrievalResult(ranking=rng.sample(document_ids, len(document_ids)), scores=None)


def bm25_retrieve(query_tokens: list[str], index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> RetrievalResult:
    scores = dict.fromkeys(index.document_lengths, 0.0)
    for token in dict.fromkeys(query_tokens):
        if token not in index.postings:
            continue

        idf = math.log(
            1 + (index.num_documents - len(index.postings[token]) + 0.5) / (len(index.postings[token]) + 0.5)
        )

        for document_id, frequency in index.postings[token].items():
            score = (
                idf
                * (frequency * (k1 + 1))
                / (frequency + k1 * (1 - b + b * (index.document_lengths[document_id] / index.avg_document_length)))
            )
            scores[document_id] += score
    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return RetrievalResult(ranking=ranked_ids, scores=scores)


def dense_retrieve(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray,
    document_ids: list[str],
) -> RetrievalResult:

    similarities = document_embeddings @ query_embedding
    scores = {}

    for doc_id, similarity in zip(document_ids, similarities, strict=True):
        if doc_id not in scores:
            scores[doc_id] = float(similarity)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)

    return RetrievalResult(ranking=ranked_ids, scores=scores)
