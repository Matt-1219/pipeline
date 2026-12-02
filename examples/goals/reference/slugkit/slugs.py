"""Reference solution of examples/goals/slugkit-slugs.json (not shown to any model)."""

import re
import unicodedata


def slugify(text, sep="-", max_length=None):
    if not sep:
        raise ValueError("sep must not be empty")
    if max_length is not None and max_length < 1:
        raise ValueError("max_length must be >= 1")
    ascii_text = "".join(c for c in unicodedata.normalize("NFKD", text)
                         if not unicodedata.combining(c))
    words = re.findall(r"[a-z0-9]+", ascii_text.lower())
    slug = sep.join(words)
    if max_length is not None:
        slug = slug[:max_length]
        while slug.endswith(sep):
            slug = slug[: -len(sep)]
    if not slug:
        raise ValueError(f"no slug for {text!r}")
    return slug


def unique_slug(text, existing, sep="-", max_length=None):
    base = slugify(text, sep=sep, max_length=max_length)
    if base not in existing:
        return base
    n = 2
    while True:
        suffix = f"{sep}{n}"
        stem = base
        if max_length is not None:
            stem = stem[: max(1, max_length - len(suffix))]
            while stem.endswith(sep):
                stem = stem[: -len(sep)]
        candidate = stem + suffix
        if candidate not in existing:
            return candidate
        n += 1
