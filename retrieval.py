def random_retrieve(sessions, rng):
    session_ids = list(dict.fromkeys(s["id"] for s in sessions))
    return rng.sample(session_ids, len(session_ids))
