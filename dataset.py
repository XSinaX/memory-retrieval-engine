import json


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)

    cleaned_dataset = []

    for item in dataset:
        # ---- Combine sessions ----
        sessions = item["haystack_sessions"]
        session_ids = item["haystack_session_ids"]
        session_dates = item["haystack_dates"]

        combined_sessions = zip(session_ids, session_dates, sessions, strict=True)

        # ---- Clean sessions ----
        relevant_turns = []
        cleaned_sessions = []

        for session_id, date, session in combined_sessions:
            for j, message in enumerate(session):
                if message.get("has_answer"):
                    relevant_turns.append({"session_id": session_id, "message_index": j})

                message.pop("has_answer", None)

            cleaned_sessions.append({"id": session_id, "date": date, "messages": session})

        # ---- Is abstention question ----
        abstention_question = item["question_id"].endswith("_abs")

        # ---- Cleaned item ----
        new_item = {
            "question_id": item["question_id"],
            "question_type": item["question_type"],
            "question": item["question"],
            "question_date": item["question_date"],
            "expected_answer": item["answer"],
            "sessions": cleaned_sessions,
            "relevant_ids": {turn["session_id"] for turn in relevant_turns},
            "relevant_turns": relevant_turns,
            "abstention_question": abstention_question,
        }

        cleaned_dataset.append(new_item)

    return cleaned_dataset


if __name__ == "__main__":
    dataset = load_dataset("data/longmemeval_s_cleaned.json")
    print(f"Loaded {len(dataset)} questions.")
