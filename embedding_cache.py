import sqlite3
import hashlib
import numpy as np
import json


class EmbeddingCache:

    def __init__(self, db_path: str):
        self.connection = sqlite3.connect(db_path)
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                key TEXT PRIMARY KEY NOT NULL,
                embedding BLOB NOT NULL
            )
        """)
        self.connection.commit()

        self.hits = 0
        self.misses = 0

    def generate_key(self, text: str, config: dict) -> str:
        payload = {"text": text, "config": config}

        serialized = json.dumps(payload, sort_keys=True)
        key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        return key

    def get(self, key: str) -> np.ndarray | None:
        cursor = self.connection.execute(
            "SELECT embedding FROM embeddings WHERE key = ?",
            (key,),
        )

        row = cursor.fetchone()

        if row is None:
            self.misses += 1
            return None

        self.hits += 1
        return np.frombuffer(row[0], dtype=np.float32)

    def put(self, key: str, embedding: np.ndarray) -> None:
        binary_data = embedding.astype(np.float32).tobytes()
        self.connection.execute(
            """
                INSERT INTO embeddings (key, embedding)
                VALUES (?, ?)
                ON CONFLICT(key) DO NOTHING
            """,
            (key, binary_data),
        )
        self.connection.commit()

    def put_many(self, entries: list[tuple[str, np.ndarray]]) -> None:
        binary_entries = ((key, embedding.astype(np.float32).tobytes()) for key, embedding in entries)
        self.connection.executemany(
            """
                INSERT INTO embeddings (key, embedding)
                VALUES (?, ?)
                ON CONFLICT(key) DO NOTHING
            """,
            binary_entries,
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
