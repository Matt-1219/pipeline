"""slugkit: text normalization helpers for identifiers and URLs."""

from .slugs import slugify, unique_slug
from .text import collapse_whitespace, strip_punctuation

__all__ = ["collapse_whitespace", "slugify", "strip_punctuation", "unique_slug"]
