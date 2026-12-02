from slugkit import collapse_whitespace, strip_punctuation


def test_collapse_whitespace():
    assert collapse_whitespace("  a \t b\n\nc ") == "a b c"
    assert collapse_whitespace("") == ""


def test_strip_punctuation():
    assert strip_punctuation("Hello, world!") == "Hello world"
