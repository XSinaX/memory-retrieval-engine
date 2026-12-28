import json

from collections import Counter

with open("data/longmemeval_s_cleaned.json", encoding="utf-8") as f:
    dataset = json.load(f)

question_types = Counter()
history_counts = []
relevant_counts = []
abstention_count = 0

for item in dataset:
    question_types[item["question_type"]] += 1

    history_counts.append(len(item["haystack_sessions"]))
    relevant_counts.append(len(item["answer_session_ids"]))

    if item["question_id"].endswith("_abs"):
        abstention_count += 1

print("Question Types:")
for question_type, count in question_types.items():
    print(f"{question_type}: {count}")

print("\nHistory Counts:")
print(f"Min: {min(history_counts)}")
print(f"Max: {max(history_counts)}")
print(f"Average: {sum(history_counts) / len(history_counts)}")

print("\nRelevant Counts:")
print(f"Min: {min(relevant_counts)}")
print(f"Max: {max(relevant_counts)}")
print(f"Average: {sum(relevant_counts) / len(relevant_counts)}")

print(f"\nAbstention Count: {abstention_count}")


sample = dataset[0]
relevant_ids = set(sample["answer_session_ids"])

relevant_sessions = [
    session
    for session_id, session in zip(sample["haystack_session_ids"], sample["haystack_sessions"])
    if session_id in relevant_ids
]
print("\nSample Relevant Sessions:")
for session in relevant_sessions:
    print("\n", session)

print(sample.keys())

inconsistent_ids = [
    "b5ef892d",
    "3a704032",
    "80ec1f4f",
    "7024f17c",
    "00ca467f",
    "60472f9c",
    "gpt4_194be4b3",
    "gpt4_731e37d7",
    "1a8a66a6",
    "81507db6",
    "gpt4_e061b84g",
    "b46e15ee",
    "gpt4_d6585ce9",
    "gpt4_1e4a8aec",
    "gpt4_f420262d",
    "gpt4_59149c78",
    "gpt4_e414231f",
    "gpt4_4929293b",
    "gpt4_fa19884d",
    "9a707b82",
    "eac54add",
    "4dfccbf8",
    "0bc8ad93",
    "6e984302",
    "gpt4_68e94288",
    "gpt4_2655b836",
    "gpt4_5dcc0aab",
    "b9cfe692",
    "gpt4_93f6379c",
    "6613b389",
    "22d2cb42",
    "eace081b",
]

samples = [item for item in dataset if item["question_id"] in inconsistent_ids]

with open("data/inconsistent_samples.json", "w", encoding="utf-8") as f:
    json.dump(samples, f, indent=2)
