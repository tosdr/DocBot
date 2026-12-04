import re

"""
Python port of phoenix's QuoteLocator (app/services/quote_locator.rb), which phoenix uses to re-anchor points whenever a
document's text changes (Document#reconcile_points!). Keep the two in step, so docbot finds a quote where phoenix would.
"""

# Skipped when normalizing: HTML tags, and whitespace (including non-breaking spaces)
IGNORED = re.compile(r"<[^>]*>|(?:\s|&nbsp;)+", re.IGNORECASE)


class QuoteLocator:
    """
    Finds where a point's quote sits in a document's text. Always answers with character offsets into the raw stored
    text (HTML included) -- what quote_start / quote_end refer to -- never into the normalized copy used for matching.
    Tried in order:
      1. the stored location, if the quote is still exactly there;
      2. anywhere else in the text, exact (first occurrence);
      3. ignoring HTML tags, whitespace and letter case: every visible character must match, but markup, spacing and
         capitalization may have changed.

    Build one locator per text and reuse it across that text's points: the normalized copy of the text is computed
    once, and only if some quote needs step 3.
    """

    def __init__(self, text: str | None):
        self.text = text or ""
        self._normalized: tuple[str, list[int]] | None = None

    def locate(self, quote, stored_start: int | None = None) -> tuple[int, int] | None:
        """The quote's location as (start, end) raw-text offsets, end exclusive, or None when it isn't in the text"""
        # Not a str covers a missing quote_text, which pandas may hold as NaN
        if not isinstance(quote, str) or quote.strip() == "":
            return None

        if stored_start is not None and self.text[stored_start : stored_start + len(quote)] == quote:
            return stored_start, stored_start + len(quote)

        exact = self.text.find(quote)
        if exact != -1:
            return exact, exact + len(quote)

        return self._locate_normalized(quote)

    @staticmethod
    def normalize(raw: str) -> tuple[str, list[int]]:
        """The visible characters of `raw`, lowercased, plus the raw offset each one came from"""
        chars: list[str] = []
        offsets: list[int] = []

        def add_visible(start: int, end: int):
            segment = raw[start:end]
            lowered = segment.lower()
            if len(lowered) == len(segment):
                chars.append(lowered)
                offsets.extend(range(start, end))
                return
            # Some characters lowercase to several (e.g. "İ"), each of which maps back to the one raw character
            for offset in range(start, end):
                lowered_char = raw[offset].lower()
                chars.append(lowered_char)
                offsets.extend([offset] * len(lowered_char))

        pos = 0
        for match in IGNORED.finditer(raw):
            add_visible(pos, match.start())
            pos = match.end()
        add_visible(pos, len(raw))
        return "".join(chars), offsets

    def _locate_normalized(self, quote: str) -> tuple[int, int] | None:
        needle, _ = self.normalize(quote)
        if needle == "":
            return None

        if self._normalized is None:
            self._normalized = self.normalize(self.text)
        haystack, offsets = self._normalized
        found = haystack.find(needle)
        if found == -1:
            return None

        # Map the first and last matched characters back to the raw text. The range ends right after the last visible
        # character, so a tag that used to close the quote is left out.
        return offsets[found], offsets[found + len(needle) - 1] + 1
