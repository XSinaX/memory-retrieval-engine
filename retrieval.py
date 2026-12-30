import math
from random import Random
import numpy as np

from indexing import InvertedIndex


def random_retrieve(document_ids: list[str], rng: Random) -> list[str]:
    return rng.sample(document_ids, len(document_ids))


def bm25_scores(query_tokens: list[str], index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    scores = {}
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
            if document_id not in scores:
                scores[document_id] = score
            else:
                scores[document_id] += score

    return scores


def bm25_retrieve(query_tokens: list[str], index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> list[str]:
    scores = bm25_scores(query_tokens, index, k1, b)
    ranked_ids = sorted(index.document_lengths, key=lambda doc_id: scores.get(doc_id, 0.0), reverse=True)
    return ranked_ids


def dense_retrieve(query_embedding: np.ndarray, document_embeddings: np.ndarray, document_ids: list[str]) -> list[str]:
    scores = document_embeddings @ query_embedding
    zipped_scores = zip(document_ids, scores, strict=True)
    ranked_documents = sorted(zipped_scores, key=lambda pair: pair[1], reverse=True)
    ranked_ids = []
    for doc in ranked_documents:
        ranked_ids.append(doc[0])
    return ranked_ids
