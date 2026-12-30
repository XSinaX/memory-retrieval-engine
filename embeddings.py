import numpy as np
from sentence_transformers import SentenceTransformer

from embedding_cache import EmbeddingCache


def encode_texts(
    texts: list[str],
    model: SentenceTransformer,
    cache: EmbeddingCache,
    config: dict,
    batch_size: int = 4,
) -> np.ndarray:
    results = []
    keys = []
    missing_texts = {}

    for text in texts:
        key = cache.generate_key(text, config)
        keys.append(key)

        embedding = cache.get(key)

        if embedding is None:
            missing_texts[key] = text
            results.append(None)
        else:
            results.append(embedding)

    if missing_texts:
        missing_embeddings = model.encode(
            list(missing_texts.values()),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        new_embeddings = dict(zip(missing_texts.keys(), missing_embeddings, strict=True))

        cache.put_many(list(new_embeddings.items()))

        for i in range(len(results)):
            if results[i] is None:
                results[i] = new_embeddings[keys[i]]

    return np.stack(results)
