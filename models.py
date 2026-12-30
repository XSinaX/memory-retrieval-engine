from dataclasses import dataclass


@dataclass
class Document:
    id: str
    text: str
    date: str | None = None


@dataclass
class RetrievalResult:
    ranking: list[str]
    scores: dict[str, float] | None = None
