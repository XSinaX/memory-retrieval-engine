import numpy as np
from sentence_transformers import SentenceTransformer


def encode_texts(texts: list[str], model: SentenceTransformer, batch_size: int = 4) -> np.ndarray:
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
