from pathlib import Path
from random import Random
from statistics import mean

from playsound3 import playsound
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from dataset import load_dataset, sessions_to_documents
from embedding_cache import EmbeddingCache
from embeddings import encode_texts
from evaluation import evaluate_retrieval
from fusion import reciprocal_rank_fusion, weighted_score_fusion
from indexing import build_inverted_index
from models import Document, RetrievalResult
from retrieval import random_retrieve, bm25_retrieve, dense_retrieve
from tokenization import tokenize

BASE_DIR = Path(__file__).resolve().parent
K_VALUES = [1, 3, 5, 10]


def retrieve(
    query: str,
    documents: list[Document],
    strategy: str,
    rng: Random,
    model: SentenceTransformer | None = None,
    cache: EmbeddingCache | None = None,
    config: dict | None = None,
) -> RetrievalResult:
    if strategy == "random":
        document_ids = [doc.id for doc in documents]
        return random_retrieve(document_ids, rng)

    elif strategy == "bm25":
        tokenized_documents = {doc.id: tokenize(doc.text) for doc in documents}

        index = build_inverted_index(tokenized_documents)
        query_tokens = tokenize(query)

        return bm25_retrieve(query_tokens, index)

    elif strategy == "dense":
        if model is None or cache is None or config is None:
            raise ValueError("Dense retrieval requires a model, cache and configuration.")

        document_texts = [doc.text for doc in documents]
        document_ids = [doc.id for doc in documents]

        document_embeddings = encode_texts(document_texts, model, cache, config)

        query_embedding = encode_texts([query], model, cache, config)[0]

        return dense_retrieve(query_embedding, document_embeddings, document_ids)

    raise ValueError(f"Unsupported strategy: {strategy}")


def retrieve_many(
    query: str,
    documents: list[Document],
    strategies: list[str],
    rng: Random,
    model: SentenceTransformer | None = None,
    cache: EmbeddingCache | None = None,
    config: dict | None = None,
) -> dict[str, RetrievalResult]:
    results: dict[str, RetrievalResult] = {}

    def get_result(strategy: str) -> RetrievalResult:
        if strategy not in results:
            if strategy == "bm25_dense_rrf":
                ranking = reciprocal_rank_fusion(
                    [
                        get_result("bm25").ranking,
                        get_result("dense").ranking,
                    ]
                )

                results[strategy] = RetrievalResult(
                    ranking=ranking,
                    scores=None,
                )

            elif strategy == "bm25_dense_weighted":
                bm25_scores = get_result("bm25").scores
                dense_scores = get_result("dense").scores

                if bm25_scores is None or dense_scores is None:
                    raise ValueError("Weighted fusion requires scores from both retrievers.")

                results[strategy] = weighted_score_fusion(
                    bm25_scores,
                    dense_scores,
                    alpha=0.5,
                )

            else:
                results[strategy] = retrieve(
                    query,
                    documents,
                    strategy,
                    rng,
                    model=model,
                    cache=cache,
                    config=config,
                )

        return results[strategy]

    return {strategy: get_result(strategy) for strategy in strategies}


def run_benchmark(
    strategies: list[str],
    model_name: str = "all-MiniLM-L6-v2",
):
    dataset = load_dataset(str(BASE_DIR / "data" / "longmemeval_s_cleaned.json"))

    rng = Random(42)
    model = None
    cache = None
    config = None

    dense_strategies = (
        "dense",
        "bm25_dense_rrf",
        "bm25_dense_weighted",
    )

    if any(s in strategies for s in dense_strategies):
        model = SentenceTransformer(model_name, device="cuda")

        config = {
            "model_name": model_name,
            "max_seq_length": model.max_seq_length,
            "normalize_embeddings": True,
        }

        cache = EmbeddingCache(str(BASE_DIR / "embeddings.db"))

    try:
        scores = {strategy: {k: [] for k in K_VALUES} for strategy in strategies}

        for question in tqdm(dataset, desc="Benchmarking"):
            relevant_ids = question["relevant_ids"]

            if question["abstention_question"] or not relevant_ids:
                continue

            documents = sessions_to_documents(question["sessions"])

            results = retrieve_many(
                question["question"],
                documents,
                strategies,
                rng,
                model=model,
                cache=cache,
                config=config,
            )

            for strategy, retrieval_result in results.items():
                for k in K_VALUES:
                    result = evaluate_retrieval(
                        retrieval_result.ranking,
                        relevant_ids,
                        k,
                    )

                    scores[strategy][k].append(result)

    finally:
        if cache is not None:
            cache.close()

    # Print cache statistics
    if cache is not None:
        total = cache.hits + cache.misses
        hit_rate = cache.hits / total if total else 0

        print("\nEMBEDDING CACHE")
        print(f"Total lookups: {total}")
        print(f"Cache hits:    {cache.hits}")
        print(f"Cache misses:  {cache.misses}")
        print(f"Hit rate:      {hit_rate:.2%}")

    # Print evaluation metrics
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
    strategies = [
        "random",
        "bm25",
        "dense",
        "bm25_dense_rrf",
        "bm25_dense_weighted",
    ]

    try:
        run_benchmark(
            strategies,
            model_name="Alibaba-NLP/gte-modernbert-base",
        )

    except Exception:
        playsound(str(BASE_DIR / "benchmark_failure.mp3"))
        raise

    else:
        playsound(str(BASE_DIR / "benchmark_success.mp3"))
