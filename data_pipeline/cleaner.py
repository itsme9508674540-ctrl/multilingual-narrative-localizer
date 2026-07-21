"""Text cleaning utilities for the data pipeline."""
import re
import html
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class TextCleaner:
    """Removes HTML, non-printable chars, encoding artifacts from text.

    Preserves standard punctuation and meaningful whitespace while
    removing all HTML tags, non-printable characters, and common
    encoding artifacts (mojibake, escaped unicode).
    """

    # Regex for HTML tags
    _HTML_TAG_PATTERN = re.compile(r'<[^>]+>')

    # Non-printable characters (excluding standard whitespace)
    _NON_PRINTABLE_PATTERN = re.compile(
        r'[^\x20-\x7E\n\t\r\u0900-\u097F\u0980-\u09FF\u0A80-\u0AFF\u0B00-\u0B7F\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]'
    )

    # Multiple consecutive whitespace (normalize to single)
    _MULTI_SPACE_PATTERN = re.compile(r'[ \t]+')

    # Multiple consecutive newlines
    _MULTI_NEWLINE_PATTERN = re.compile(r'\n{3,}')

    # Common mojibake patterns
    _MOJIBAKE_PATTERNS = [
        (re.compile(r'â€™'), "'"),
        (re.compile(r'â€œ'), '"'),
        (re.compile(r'â€\x9d'), '"'),
        (re.compile(r'â€˜'), "'"),
        (re.compile(r'â€ '), " "),
        (re.compile(r'â€\x8d'), ""),
        (re.compile(r'â€"'), "-"),
        (re.compile(r'â€"'), "-"),
        (re.compile(r'Â'), ""),
    ]

    # Escaped unicode sequences like \u0041
    _ESCAPED_UNICODE_PATTERN = re.compile(r'\\u([0-9a-fA-F]{4})')

    def clean(self, text: str) -> Optional[str]:
        """Clean text by removing artifacts while preserving punctuation.

        Removes HTML tags, non-printable characters, common mojibake patterns,
        and escaped unicode sequences. Normalizes whitespace and returns None
        if the result is empty after cleaning.

        Args:
            text: Raw text to clean.

        Returns:
            Cleaned text, or None if text is empty/whitespace-only after cleaning.
        """
        if not text or not text.strip():
            logger.debug("Discarded empty or whitespace-only text input")
            return None

        # Unescape HTML entities first
        result = html.unescape(text)

        # Remove HTML tags
        result = self._HTML_TAG_PATTERN.sub('', result)

        # Fix common mojibake
        for pattern, replacement in self._MOJIBAKE_PATTERNS:
            result = pattern.sub(replacement, result)

        # Replace escaped unicode sequences with actual characters
        result = self._ESCAPED_UNICODE_PATTERN.sub(
            lambda m: chr(int(m.group(1), 16)), result
        )

        # Remove non-printable characters (keep Unicode scripts for Hindi etc.)
        result = self._NON_PRINTABLE_PATTERN.sub('', result)

        # Normalize whitespace
        result = self._MULTI_SPACE_PATTERN.sub(' ', result)
        result = self._MULTI_NEWLINE_PATTERN.sub('\n\n', result)
        result = result.strip()

        # Return None if empty after cleaning
        if not result:
            logger.debug("Text became empty after cleaning, discarding")
            return None

        return result
