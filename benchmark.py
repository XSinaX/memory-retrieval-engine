from random import Random
from statistics import mean

from dataset import load_dataset, sessions_to_documents
from evaluation import evaluate_retrieval
from models import Document
from tokenization import tokenize
from indexing import build_inverted_index
from retrieval import random_retrieve, bm25_retrieve

K_VALUES = [1, 3, 5, 10]


def retrieve(query: str, documents: list[Document], strategy: str, rng: Random) -> list[str]:

    if strategy == "random":
        document_ids = [doc.id for doc in documents]
        return random_retrieve(document_ids, rng)

    elif strategy == "bm25":
        tokenized_documents = {doc.id: tokenize(doc.text) for doc in documents}

        index = build_inverted_index(tokenized_documents)
        query_tokens = tokenize(query)

        return bm25_retrieve(query_tokens, index)

    raise ValueError(f"Unsupported strategy: {strategy}")


def run_benchmark(strategies: list[str]):
    dataset = load_dataset("data/longmemeval_s_cleaned.json")
    rng = Random(42)

    scores = {strategy: {k: [] for k in K_VALUES} for strategy in strategies}

    for question in dataset:

        relevant_ids = question["relevant_ids"]

        if question["abstention_question"] or not relevant_ids:
            continue

        documents = sessions_to_documents(question["sessions"])

        for strategy in strategies:

            ranking = retrieve(question["question"], documents, strategy, rng)

            for k in K_VALUES:

                result = evaluate_retrieval(ranking, relevant_ids, k)

                scores[strategy][k].append(result)

    # Aggregate and print results
    for strategy, k_results in scores.items():

        print(f"\n{strategy.upper()}")

        for k, results in k_results.items():

            if not results:
                print(f"K={k}: No evaluated questions")
                continue

            averages = {metric: mean(result[metric] for result in results) for metric in results[0]}

            print(f"K={k}: " + ", ".join(f"{metric}={value:.4f}" for metric, value in averages.items()))

    return scores


if __name__ == "__main__":
    strategies = ["random", "bm25"]
    run_benchmark(strategies)
