from random import Random
from playsound3 import playsound
from pathlib import Path
from statistics import mean
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch

from dataset import load_dataset, sessions_to_documents
from evaluation import evaluate_retrieval
from tokenization import tokenize
from indexing import build_inverted_index
from retrieval import random_retrieve, bm25_retrieve, dense_retrieve
from embeddings import encode_texts

BASE_DIR = Path(__file__).resolve().parent
K_VALUES = [1, 3, 5, 10]


def retrieve(query, documents, strategy, rng, model: SentenceTransformer | None = None):

    if strategy == "random":
        document_ids = [doc.id for doc in documents]
        return random_retrieve(document_ids, rng)

    elif strategy == "bm25":
        tokenized_documents = {doc.id: tokenize(doc.text) for doc in documents}

        index = build_inverted_index(tokenized_documents)
        query_tokens = tokenize(query)

        return bm25_retrieve(query_tokens, index)
    elif strategy == "dense":
        if model is None:
            raise ValueError("Dense retrieval requires an embedding model.")

        document_texts = [doc.text for doc in documents]
        document_ids = [doc.id for doc in documents]

        document_embeddings = encode_texts(document_texts, model)
        query_embedding = encode_texts([query], model)[0]

        return dense_retrieve(query_embedding, document_embeddings, document_ids)

    raise ValueError(f"Unsupported strategy: {strategy}")


def run_benchmark(strategies: list[str], model_name: str = "all-MiniLM-L6-v2"):
    dataset = load_dataset("data/longmemeval_s_cleaned.json")
    rng = Random(42)
    model = None

    if "dense" in strategies:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        model = SentenceTransformer(model_name, device="cuda")

    scores = {strategy: {k: [] for k in K_VALUES} for strategy in strategies}

    for question in tqdm(dataset, desc="Benchmarking"):

        relevant_ids = question["relevant_ids"]

        if question["abstention_question"] or not relevant_ids:
            continue

        documents = sessions_to_documents(question["sessions"])

        for strategy in strategies:

            ranking = retrieve(question["question"], documents, strategy, rng, model)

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
    strategies = ["random", "bm25", "dense"]

    try:
        run_benchmark(strategies, model_name="Alibaba-NLP/gte-modernbert-base")
    except Exception:
        playsound(str(BASE_DIR / "benchmark_failure.mp3"))
        raise
    else:
        playsound(str(BASE_DIR / "benchmark_success.mp3"))
