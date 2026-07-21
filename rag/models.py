"""Data models for the RAG (Retrieval-Augmented Generation) module."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RAGResponse:
    """Response from a RAG query.

    Attributes:
        answer: Generated or extracted answer to the query.
        source_chunks: List of source text chunks used for answering.
        similarity_scores: Cosine similarity scores for each chunk.
        is_insufficient: True if not enough relevant chunks were found.
        error: Error message if query failed, None on success.
    """

    answer: str
    source_chunks: List[str] = field(default_factory=list)
    similarity_scores: List[float] = field(default_factory=list)
    is_insufficient: bool = False
    error: Optional[str] = None
