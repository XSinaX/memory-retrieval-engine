import re


def tokenize(text: str, strategy: str = "regex", lowercase: bool = True) -> list[str]:
    if lowercase:
        text = text.lower()
    if strategy == "regex":
        tokens = re.findall(r"\b\w+\b", text)
    elif strategy == "whitespace":
        tokens = text.split()
    else:
        raise ValueError("Invalid tokenization strategy. Use 'regex' or 'whitespace'.")
    return tokens
