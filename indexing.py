from dataclasses import dataclass
from collections import Counter


@dataclass
class InvertedIndex:
    postings: dict[str, dict[str, int]]
    document_lengths: dict[str, int]
    num_documents: int
    avg_document_length: float


def build_inverted_index(tokenized_documents: dict[str, list[str]]) -> InvertedIndex:
    if len(tokenized_documents) == 0:
        raise ValueError("The tokenized_documents dictionary is empty. Cannot build an inverted index.")
    postings = {}
    document_lengths = {}
    num_documents = len(tokenized_documents)
    for document_id, tokens in tokenized_documents.items():
        frequencies = Counter(tokens)
        document_length = len(tokens)
        for token, frequency in frequencies.items():
            if token not in postings:
                postings[token] = {}
            postings[token][document_id] = frequency
        document_lengths[document_id] = document_length

    avg_document_length = sum(document_lengths.values()) / num_documents

    return InvertedIndex(
        postings=postings,
        document_lengths=document_lengths,
        num_documents=num_documents,
        avg_document_length=avg_document_length,
    )
