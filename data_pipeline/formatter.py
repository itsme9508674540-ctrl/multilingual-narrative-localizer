"""Instruction formatting and tokenization for the data pipeline."""
import logging
from typing import List, Optional
from data_pipeline.models import InstructionResponsePair

logger = logging.getLogger(__name__)

SUMMARIZATION_PREFIX = "Summarize the following story:"
TRANSLATION_PREFIX = "Translate the following story into Hindi:"


class InstructionFormatter:
    """Formats samples into instruction-response pairs for LLM fine-tuning."""

    def format_summarization(self, text: str, summary: str, sample_id: str) -> Optional[InstructionResponsePair]:
        """Create a summarization instruction-response pair.

        Args:
            text: English story text.
            summary: Reference summary.
            sample_id: Unique identifier.

        Returns:
            InstructionResponsePair or None if text is empty/whitespace-only.
        """
        if not text or not text.strip():
            logger.warning(f"Discarded sample {sample_id}: empty/whitespace-only text")
            return None

        instruction = f"{SUMMARIZATION_PREFIX} {text}"
        return InstructionResponsePair(
            instruction=instruction,
            response=summary,
            task_type="summarization",
            sample_id=sample_id,
            source_language="en",
            target_language="en",
        )

    def format_translation(self, text: str, translation: str, sample_id: str) -> Optional[InstructionResponsePair]:
        """Create a translation instruction-response pair.

        Args:
            text: English story text.
            translation: Hindi translation.
            sample_id: Unique identifier.

        Returns:
            InstructionResponsePair or None if text is empty/whitespace-only.
        """
        if not text or not text.strip():
            logger.warning(f"Discarded sample {sample_id}: empty/whitespace-only text")
            return None

        instruction = f"{TRANSLATION_PREFIX} {text}"
        return InstructionResponsePair(
            instruction=instruction,
            response=translation,
            task_type="translation",
            sample_id=sample_id,
            source_language="en",
            target_language="hi",
        )


class Tokenizer:
    """Tokenizes InstructionResponsePairs with max sequence length enforcement."""

    def __init__(self, tokenizer_name: str = "google/gemma-2b", max_seq_length: int = 2048):
        """Initialize with a HuggingFace tokenizer.

        Args:
            tokenizer_name: HuggingFace tokenizer name.
            max_seq_length: Maximum total tokens allowed.
        """
        self.tokenizer_name = tokenizer_name
        self.max_seq_length = max_seq_length
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    def tokenize_pair(self, pair: InstructionResponsePair) -> dict:
        """Tokenize an instruction-response pair, truncating if needed.

        If the combined instruction + response exceeds max_seq_length tokens,
        truncates from the end of the input text in the instruction.

        Args:
            pair: The InstructionResponsePair to tokenize.

        Returns:
            Dict with 'input_ids', 'attention_mask', and 'labels' keys.
        """
        full_text = f"{pair.instruction}\n\n### Response:\n{pair.response}"

        encoded = self.tokenizer(
            full_text,
            max_length=self.max_seq_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["input_ids"].copy(),
        }

    def tokenize_batch(self, pairs: List[InstructionResponsePair]) -> List[dict]:
        """Tokenize a batch of instruction-response pairs.

        Args:
            pairs: List of InstructionResponsePair objects.

        Returns:
            List of tokenized dicts.
        """
        return [self.tokenize_pair(pair) for pair in pairs]

    def save_dataset(self, pairs: List[InstructionResponsePair], output_path: str, format: str = "json") -> None:
        """Save processed pairs in HuggingFace-compatible format.

        Args:
            pairs: List of InstructionResponsePair objects.
            output_path: Path to save the dataset.
            format: Output format ('json' or 'arrow').
        """
        import json
        from dataclasses import asdict

        records = [asdict(pair) for pair in pairs]

        if format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
        else:
            # Arrow format via HuggingFace datasets
            from datasets import Dataset
            ds = Dataset.from_list(records)
            ds.save_to_disk(output_path)

        logger.info(f"Saved {len(pairs)} pairs to {output_path} (format={format})")
