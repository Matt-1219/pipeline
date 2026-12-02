"""Basic text normalization."""

import string


def collapse_whitespace(text: str) -> str:
    """Runs of whitespace become one space; leading and trailing whitespace is removed."""
    return " ".join(text.split())


def strip_punctuation(text: str) -> str:
    """``text`` without ASCII punctuation characters."""
    return text.translate(str.maketrans("", "", string.punctuation))
