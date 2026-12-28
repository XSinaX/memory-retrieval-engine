import random
from statistics import mean

from dataset import load_dataset
from evaluation import evaluate_retrieval
from retrieval import random_retrieve

dataset = load_dataset("data/longmemeval_s_cleaned.json")
rng = random.Random(42)
results = {k: [] for k in [1, 3, 5, 10]}
length = 0
for question in dataset:
    if question["abstention_question"] or len(question["relevant_ids"]) == 0:
        continue

    ranking = random_retrieve(question["sessions"], rng)
    relevant_ids = set(question["relevant_ids"])

    for k in [1, 3, 5, 10]:
        eval_result = evaluate_retrieval(ranking, relevant_ids, k)
        results[k].append(eval_result)
    length += 1


for k, evaluations in results.items():
    mean_metrics = {metric: mean(result[metric] for result in evaluations) for metric in evaluations[0]}

    print(f"\nResults for K={k}:")

    for metric, value in mean_metrics.items():
        print(f"  {metric}: {value:.4f}")
