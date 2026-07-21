"""Data models for the data pipeline module."""
from dataclasses import dataclass


@dataclass
class InstructionResponsePair:
    """A single instruction-response training sample.

    Attributes:
        instruction: Task instruction prefix combined with input text.
        response: Expected model output.
        task_type: Either "summarization" or "translation".
        sample_id: Unique identifier for traceability.
        source_language: Source language code (e.g., "en").
        target_language: Target language code ("en" for summarization, "hi" for translation).
    """

    instruction: str
    response: str
    task_type: str
    sample_id: str
    source_language: str
    target_language: str


@dataclass
class ParallelCorpusRecord:
    """A single record in the parallel corpus.

    Attributes:
        source_text: English story text.
        target_text: Hindi translation.
        source_language: Source language code (e.g., "en").
        target_language: Target language code (e.g., "hi").
        sample_id: Unique identifier.
    """

    source_text: str
    target_text: str
    source_language: str
    target_language: str
    sample_id: str
