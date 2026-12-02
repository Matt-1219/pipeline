"""Reference solution (names) of examples/goals/slugkit-word-tools.json (not shown to any model)."""


def initials(text, max_letters=None):
    if max_letters is not None and max_letters < 1:
        raise ValueError("max_letters must be >= 1")
    out = []
    for word in text.split():
        letter = next((c for c in word if c.isascii() and c.isalpha()), None)
        if letter:
            out.append(letter.upper())
    if max_letters is not None:
        out = out[:max_letters]
    if not out:
        raise ValueError(f"no initials in {text!r}")
    return "".join(out)
