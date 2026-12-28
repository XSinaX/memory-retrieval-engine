import math


def evaluate_retrieval(ranked_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if len(relevant_ids) == 0:
        raise ValueError("relevant_ids must contain at least one relevant ID.")

    retrieved = ranked_ids[:k]
    correct_retrieved = set(retrieved) & relevant_ids
    precision_k = len(correct_retrieved) / k
    recall_k = len(correct_retrieved) / len(relevant_ids)
    recall_any_k = 1.0 if len(correct_retrieved) > 0 else 0.0
    recall_all_k = 1.0 if correct_retrieved == relevant_ids else 0.0
    flag = True
    rr = 0
    dcg = 0

    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant_ids)) + 1))

    for rank, session_id in enumerate(retrieved, start=1):
        if session_id in relevant_ids:
            if rr == 0:
                rr = 1 / rank

            dcg += 1 / math.log2(rank + 1)

    ndcg = dcg / idcg

    return {
        "precision": precision_k,
        "recall": recall_k,
        "recall_any": recall_any_k,
        "recall_all": recall_all_k,
        "reciprocal_rank": rr,
        "ndcg": ndcg,
    }


if __name__ == "__main__":
    test_cases = [
        ("Perfect ranking", ["A", "B", "C"], {"A", "B"}, 3, 1.0),
        ("Partial retrieval", ["A", "B", "C"], {"B", "D"}, 3, 0.3869),
        ("No relevant results", ["A", "B", "C"], {"D", "E"}, 3, 0.0),
        ("Insufficient K", ["A", "B", "C"], {"A", "B", "C"}, 2, 1.0),
    ]

    for name, ranked, relevant, k, expected_ndcg in test_cases:
        result = evaluate_retrieval(ranked, relevant, k)

        print(f"\n{name}:")
        for metric, value in result.items():
            print(f"  {metric}: {value:.4f}")

        assert math.isclose(result["ndcg"], expected_ndcg, abs_tol=0.0001), f"Failed: {name}"

    print("\nAll tests passed.")
