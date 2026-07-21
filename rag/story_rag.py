"""Story Retrieval-Augmented Generation (RAG) for context-based QA."""
import logging
from typing import List, Optional

from rag.models import RAGResponse

logger = logging.getLogger(__name__)

# Configuration constants
CHUNK_MIN_TOKENS = 200
CHUNK_MAX_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50
TOP_K = 5
SIMILARITY_THRESHOLD = 0.5


class StoryRAG:
    """Retrieval-Augmented Generation for story comprehension.

    Ingests a story, chunks it, embeds chunks using sentence-transformers,
    builds a FAISS index, and supports query-based retrieval + answer generation.
    """

    def __init__(self):
        """Initialize the RAG system."""
        self.embedder = None
        self.index = None
        self.chunks = []
        self._initialize_embedder()

    def _initialize_embedder(self):
        """Initialize the sentence-transformers embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading sentence-transformers model")
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. Install with: "
                "pip install sentence-transformers"
            )

    def ingest(self, story_text: str) -> None:
        """Ingest a story: chunk, embed, and build FAISS index.

        Args:
            story_text: The full story text to ingest.

        Raises:
            ValueError: If story is empty.
        """
        if not story_text or not story_text.strip():
            raise ValueError("Story text cannot be empty")

        # Chunk the story
        self.chunks = self._chunk_text(story_text)
        if not self.chunks:
            logger.warning("No chunks generated from story")
            return

        logger.info(f"Ingested story into {len(self.chunks)} chunks")

        # Embed chunks
        embeddings = self.embedder.encode(self.chunks, convert_to_tensor=True)

        # Build FAISS index
        try:
            import faiss
            import numpy as np

            # Convert to numpy for FAISS
            if hasattr(embeddings, 'cpu'):
                embeddings_np = embeddings.cpu().numpy()
            else:
                embeddings_np = np.array(embeddings, dtype=np.float32)

            # Create index
            dimension = embeddings_np.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # IP = cosine similarity
            self.index.add(embeddings_np.astype(np.float32))

            logger.info(f"Built FAISS index with {len(self.chunks)} embeddings")
        except ImportError:
            raise ImportError(
                "FAISS not installed. Install with: pip install faiss-cpu"
            )

    def query(self, question: str, max_length: int = 500) -> RAGResponse:
        """Query the RAG system for context-aware answers.

        Args:
            question: The question to answer.
            max_length: Maximum length of the answer.

        Returns:
            RAGResponse with answer, source chunks, and similarity scores.
        """
        if not question or not question.strip():
            return RAGResponse(
                answer="",
                source_chunks=[],
                similarity_scores=[],
                is_insufficient=True,
                error="Question cannot be empty",
            )

        if self.index is None or not self.chunks:
            return RAGResponse(
                answer="",
                source_chunks=[],
                similarity_scores=[],
                is_insufficient=True,
                error="No story has been ingested yet",
            )

        try:
            # Embed question
            import numpy as np
            query_embedding = self.embedder.encode(question, convert_to_tensor=True)
            if hasattr(query_embedding, 'cpu'):
                query_embedding_np = query_embedding.cpu().numpy().reshape(1, -1).astype(np.float32)
            else:
                query_embedding_np = np.array(query_embedding, dtype=np.float32).reshape(1, -1)

            # Search index
            distances, indices = self.index.search(query_embedding_np, TOP_K)
            distances = distances[0]
            indices = indices[0]

            # Filter by similarity threshold
            valid_chunks = []
            valid_scores = []
            for dist, idx in zip(distances, indices):
                if dist >= SIMILARITY_THRESHOLD and idx < len(self.chunks):
                    valid_chunks.append(self.chunks[idx])
                    valid_scores.append(float(dist))

            if not valid_chunks:
                return RAGResponse(
                    answer="I couldn't find relevant information in the story to answer this question.",
                    source_chunks=[],
                    similarity_scores=[],
                    is_insufficient=True,
                    error=None,
                )

            # Generate answer from top 3 chunks (extractive approach)
            answer = self._generate_answer(question, valid_chunks[:3])

            return RAGResponse(
                answer=answer,
                source_chunks=valid_chunks[:3],
                similarity_scores=valid_scores[:3],
                is_insufficient=False,
                error=None,
            )

        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            return RAGResponse(
                answer="",
                source_chunks=[],
                similarity_scores=[],
                is_insufficient=True,
                error=str(e),
            )

    def _chunk_text(self, text: str) -> List[str]:
        """Chunk text with overlap, aiming for CHUNK_MIN-MAX_TOKENS.

        Uses word-level splitting with 0.75 words-per-token approximation.

        Args:
            text: Text to chunk.

        Returns:
            List of overlapping text chunks.
        """
        # Approximate tokens from words (0.75 words per token on average)
        words = text.split()
        words_per_token = 0.75
        target_chunk_words = int(CHUNK_MAX_TOKENS / words_per_token)
        overlap_words = int(CHUNK_OVERLAP_TOKENS / words_per_token)

        chunks = []
        i = 0
        while i < len(words):
            chunk_end = min(i + target_chunk_words, len(words))
            chunk = " ".join(words[i:chunk_end])

            # Enforce minimum chunk size
            if len(chunk.split()) >= int(CHUNK_MIN_TOKENS / words_per_token):
                chunks.append(chunk)

            i = chunk_end - overlap_words

        return chunks

    def _generate_answer(self, question: str, chunks: List[str]) -> str:
        """Generate answer from retrieved chunks (extractive approach).

        Args:
            question: The original question.
            chunks: List of relevant chunks.

        Returns:
            Generated answer.
        """
        # Simple extractive approach: combine top chunks and extract relevant sentences
        combined = " ".join(chunks)
        sentences = combined.split(". ")

        # Find sentences relevant to key question words
        question_words = set(question.lower().split())
        relevant_sentences = []

        for sentence in sentences:
            sent_words = set(sentence.lower().split())
            overlap = len(question_words & sent_words)
            if overlap > 0:
                relevant_sentences.append((overlap, sentence))

        if relevant_sentences:
            # Sort by relevance and take top sentences
            relevant_sentences.sort(reverse=True)
            answer = ". ".join([s[1] for s in relevant_sentences[:2]])
            return answer.strip()

        # Fallback: return first chunk
        return combined.split(". ")[0] + "."
