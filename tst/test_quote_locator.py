from src.quote_locator import QuoteLocator

TEXT = "<p>Intro.</p><p>We <b>sell</b> your   data.</p> Outro."


def test_stored_location():
    start = TEXT.index("We")
    quote = TEXT[start : start + 10]
    assert QuoteLocator(TEXT).locate(quote, stored_start=start) == (start, start + 10)


def test_moved_quote_found_exactly():
    text = "A new intro. " + TEXT
    start = text.index("Outro.")
    assert QuoteLocator(text).locate("Outro.", stored_start=TEXT.index("Outro.")) == (start, start + len("Outro."))


def test_ignores_tags_whitespace_and_case():
    start, end = QuoteLocator(TEXT).locate("we sell your data.")
    # Starts and ends on visible characters, so the closing </p> is left out
    assert TEXT[start:end] == "We <b>sell</b> your   data."


def test_nbsp_and_multi_character_lowercase():
    text = "Data&nbsp;is shared with İstanbul partners."
    # "İ" lowercases to "i" plus a combining dot, both of which map back to the "İ"
    start, end = QuoteLocator(text).locate("data is shared with i̇stanbul")
    assert text[start:end] == "Data&nbsp;is shared with İstanbul"


def test_not_found_or_blank():
    locator = QuoteLocator(TEXT)
    assert locator.locate("We buy your data.") is None
    assert locator.locate("   ") is None
    assert locator.locate("<b></b>") is None
    assert locator.locate(None) is None
    assert locator.locate(float("nan")) is None
