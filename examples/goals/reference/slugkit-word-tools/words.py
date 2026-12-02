"""Reference solution (words) of examples/goals/slugkit-word-tools.json (not shown to any model)."""


def truncate_words(text, max_words, ellipsis="..."):
    if max_words < 0:
        raise ValueError("max_words must be >= 0")
    words = text.split()
    if not words:
        return ""
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + ellipsis

