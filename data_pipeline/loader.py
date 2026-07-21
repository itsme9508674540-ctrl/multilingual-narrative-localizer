"""Dataset loading and filtering for the data pipeline module."""
import logging
import re
from typing import List, Optional
from data_pipeline.exceptions import DataPipelineError

logger = logging.getLogger(__name__)

MIN_VALID_SAMPLES = 500
MIN_TOKEN_COUNT = 50
DEFAULT_MAX_TOKENS = 2048


class DatasetLoader:
    """Loads and filters English narrative datasets from Hugging Face.

    Uses a configurable tokenizer for accurate token counting and filtering.
    The tokenizer is loaded lazily on first access to avoid unnecessary
    initialization overhead.
    """

    def __init__(self, tokenizer_name: str = "google/gemma-2b"):
        """Initialize the DatasetLoader with a tokenizer.

        Args:
            tokenizer_name: Name or path of the HuggingFace tokenizer to use
                for token counting. Defaults to "google/gemma-2b".
        """
        self.tokenizer_name = tokenizer_name
        self._tokenizer: Optional[object] = None

    @property
    def tokenizer(self):
        """Lazily load and return the configured tokenizer."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tokenizer

    def load(
        self,
        dataset_name: str,
        split: str = "train",
        text_column: str = "article",
    ) -> List[str]:
        """Load a dataset from Hugging Face and filter by token count.

        Loads the specified dataset split, extracts text from the given column,
        and filters out samples with fewer than 50 tokens. Raises an error if
        the dataset source is unreachable or if fewer than 500 valid samples
        remain after filtering.

        Args:
            dataset_name: Hugging Face dataset identifier (e.g., "cnn_dailymail").
            split: Dataset split to load (default: "train").
            text_column: Column name containing the narrative text (default: "article").

        Returns:
            A list of text strings that each contain at least 50 tokens.

        Raises:
            DataPipelineError: If the dataset source is unreachable, returns an
                error, or if fewer than 500 valid samples remain after filtering.
        """
        try:
            from datasets import load_dataset

            dataset = load_dataset(dataset_name, split=split)
        except Exception as e:
            raise DataPipelineError(
                f"Failed to load dataset '{dataset_name}' ({split}): {e}",
                source=dataset_name,
            ) from e

        if text_column not in dataset.column_names:
            raise DataPipelineError(
                f"Column '{text_column}' not found in dataset '{dataset_name}'. "
                f"Available columns: {dataset.column_names}",
                source=dataset_name,
            )

        valid_samples: List[str] = []
        discarded_count = 0

        for idx, row in enumerate(dataset):
            text = row[text_column]
            if not text or not text.strip():
                discarded_count += 1
                logger.debug(
                    f"Discarded sample {idx}: empty or whitespace-only text"
                )
                continue

            token_count = self.count_tokens(text)
            if token_count >= MIN_TOKEN_COUNT:
                valid_samples.append(text)
            else:
                discarded_count += 1
                logger.debug(
                    f"Discarded sample {idx}: only {token_count} tokens (minimum {MIN_TOKEN_COUNT} required)"
                )

        logger.info(
            f"Loaded {len(valid_samples)} valid samples from '{dataset_name}' (discarded {discarded_count})"
        )

        if len(valid_samples) < MIN_VALID_SAMPLES:
            raise DataPipelineError(
                f"Insufficient valid samples: got {len(valid_samples)}, "
                f"minimum {MIN_VALID_SAMPLES} required after filtering "
                f"(discarded {discarded_count} samples with < {MIN_TOKEN_COUNT} tokens)",
                source=dataset_name,
            )

        return valid_samples

    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in the given text.

        Uses the configured tokenizer to encode the text and returns the
        number of resulting tokens.

        Args:
            text: Input text to tokenize.

        Returns:
            Number of tokens as measured by the configured tokenizer.
        """
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate_at_sentence_boundary(self, text: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        """Truncate text at the nearest sentence boundary at or below max_tokens.

        If the text is already within the token limit, it is returned unchanged.
        Otherwise, finds the last sentence boundary (period, exclamation mark,
        question mark followed by whitespace or end of string) that falls within
        the token limit. If no sentence boundary is found within the limit, falls
        back to truncating at the token boundary.

        The output is always a prefix of the original text and contains at most
        max_tokens tokens.

        Args:
            text: Input text to potentially truncate.
            max_tokens: Maximum number of tokens allowed. Defaults to 2048.

        Returns:
            The text truncated at a sentence boundary, or the original text if
            it is already within the token limit.
        """
        if self.count_tokens(text) <= max_tokens:
            return text

        # Find sentence boundaries in the original text.
        # A sentence boundary is '.', '!', or '?' followed by whitespace or end
        sentence_boundary_pattern = re.compile(r'[.!?](?:\s|$)')

        # Collect all sentence boundary positions (end of the punctuation mark)
        boundaries: List[int] = []
        for match in sentence_boundary_pattern.finditer(text):
            boundaries.append(match.start() + 1)

        # Use binary search to find the last boundary within the token limit.
        best_result = ""
        low, high = 0, len(boundaries) - 1
        while low <= high:
            mid = (low + high) // 2
            candidate = text[:boundaries[mid]]
            if self.count_tokens(candidate) <= max_tokens:
                best_result = candidate
                low = mid + 1
            else:
                high = mid - 1

        # If we found a valid sentence boundary, return it
        if best_result:
            return best_result

        # Fallback: no sentence boundary found within the limit.
        # Truncate at the token level by encoding, truncating token IDs, and decoding.
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        truncated_ids = token_ids[:max_tokens]
        decoded = self.tokenizer.decode(truncated_ids, skip_special_tokens=True)

        # Ensure result is a prefix of the original text
        if text.startswith(decoded):
            return decoded

        # If tokenizer decode doesn't produce an exact prefix (can happen with
        # some tokenizers that normalize whitespace), find the longest prefix of
        # the original text that fits within the token limit.
        low, high = 1, min(len(decoded) + 10, len(text))
        best_fallback = ""
        while low <= high:
            mid = (low + high) // 2
            candidate = text[:mid]
            if self.count_tokens(candidate) <= max_tokens:
                best_fallback = candidate
                low = mid + 1
            else:
                high = mid - 1
        return best_fallback

    def filter_by_min_tokens(self, text: str, min_tokens: int = MIN_TOKEN_COUNT) -> bool:
        """Check if text meets the minimum token count threshold.

        Args:
            text: Input text to check.
            min_tokens: Minimum number of tokens required. Defaults to 50.

        Returns:
            True if the text has at least min_tokens tokens, False otherwise.
        """
        return self.count_tokens(text) >= min_tokens
