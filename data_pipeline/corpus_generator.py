"""Parallel corpus generation for English-Hindi translation training."""
import logging
import random
import time
from typing import List, Optional, Tuple, Protocol
from data_pipeline.models import ParallelCorpusRecord

logger = logging.getLogger(__name__)


class TranslationBackend(Protocol):
    """Protocol for translation backends."""

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        ...


class GoogleTranslateBackend:
    """Translation backend using googletrans (free, no API key)."""

    def __init__(self):
        self._translator = None

    @property
    def translator(self):
        if self._translator is None:
            try:
                from deep_translator import GoogleTranslator
                self._translator = GoogleTranslator(source='en', target='hi')
            except ImportError:
                raise ImportError(
                    "deep-translator package required. Install with: pip install deep-translator"
                )
        return self._translator

    def translate(self, text: str, source_lang: str = "en", target_lang: str = "hi") -> str:
        """Translate text using Google Translate via deep-translator."""
        # deep-translator has a 5000 char limit, chunk if needed
        if len(text) <= 4500:
            return self.translator.translate(text)

        # Split into chunks at sentence boundaries
        chunks = []
        current = ""
        for sentence in text.split(". "):
            if len(current) + len(sentence) > 4000:
                if current:
                    chunks.append(current)
                current = sentence
            else:
                current = current + ". " + sentence if current else sentence
        if current:
            chunks.append(current)

        translated_chunks = [self.translator.translate(chunk) for chunk in chunks]
        return " ".join(translated_chunks)


class MockTranslateBackend:
    """Mock translation for demo/testing (generates sample Hindi text)."""

    # Sample Hindi translations for demo purposes
    _SAMPLE_TRANSLATIONS = [
        "एक समय की बात है, एक दूर देश में एक राजा रहता था।",
        "उसने अपनी यात्रा जारी रखी और कई नए दोस्त बनाए।",
        "कहानी का सार यह है कि सच्चाई हमेशा जीतती है।",
        "वह बहुत खुश था क्योंकि उसने अपना लक्ष्य प्राप्त कर लिया।",
        "इस प्रकार, गाँव में शांति और समृद्धि लौट आई।"
    ]

    def translate(self, text: str, source_lang: str = "en", target_lang: str = "hi") -> str:
        """Return mock Hindi translation for demo purposes."""
        import hashlib
        # Use hash of input to select a deterministic "translation"
        idx = int(hashlib.md5(text.encode()).hexdigest(), 16) % len(self._SAMPLE_TRANSLATIONS)
        base = self._SAMPLE_TRANSLATIONS[idx]
        # Make it proportional to input length
        repetitions = max(1, len(text) // 100)
        return " ".join([base] * repetitions)


class ParallelCorpusGenerator:
    """Generates English-Hindi parallel corpus using a translation backend."""

    def __init__(self, backend: Optional[TranslationBackend] = None, max_retries: int = 3):
        """Initialize with a translation backend.

        Args:
            backend: Translation backend to use. Defaults to MockTranslateBackend.
            max_retries: Maximum retry attempts per sample.
        """
        self.backend = backend or MockTranslateBackend()
        self.max_retries = max_retries

    def generate(self, stories: List[str], count: Optional[int] = None) -> List[ParallelCorpusRecord]:
        """Generate parallel corpus by translating English stories to Hindi.

        Args:
            stories: List of English story texts.
            count: Number of stories to translate (default: all).

        Returns:
            List of ParallelCorpusRecord objects.
        """
        if count is not None:
            stories = stories[:count]

        corpus = []
        failed_count = 0

        for i, story in enumerate(stories):
            sample_id = f"parallel_{i:05d}"
            translation = self._translate_with_retry(story, sample_id)

            if translation is None:
                failed_count += 1
                continue

            # Validate translation
            if not translation or len(translation.strip()) < 10:
                logger.warning(f"Discarded {sample_id}: translation too short ({len(translation)} chars)")
                failed_count += 1
                continue

            corpus.append(ParallelCorpusRecord(
                source_text=story,
                target_text=translation,
                source_language="en",
                target_language="hi",
                sample_id=sample_id,
            ))

        logger.info(f"Generated {len(corpus)} parallel records ({failed_count} failed)")
        return corpus

    def _translate_with_retry(self, text: str, sample_id: str) -> Optional[str]:
        """Translate with exponential backoff retry logic."""
        for attempt in range(self.max_retries):
            try:
                result = self.backend.translate(text, "en", "hi")
                return result
            except Exception as e:
                wait_time = 2 ** attempt  # 1s, 2s, 4s
                logger.warning(
                    f"Translation failed for {sample_id} (attempt {attempt + 1}/{self.max_retries}): {e}"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait_time)

        logger.error(f"All {self.max_retries} retries failed for {sample_id}, skipping")
        return None

    def split(self, corpus: List[ParallelCorpusRecord], seed: int = 42) -> Tuple[List[ParallelCorpusRecord], List[ParallelCorpusRecord]]:
        """Split corpus into 80% train / 20% eval with fixed seed.

        Args:
            corpus: Full parallel corpus.
            seed: Random seed for reproducibility.

        Returns:
            Tuple of (train_corpus, eval_corpus).
        """
        rng = random.Random(seed)
        indices = list(range(len(corpus)))
        rng.shuffle(indices)

        split_point = int(len(corpus) * 0.8)
        train_indices = sorted(indices[:split_point])
        eval_indices = sorted(indices[split_point:])

        train_corpus = [corpus[i] for i in train_indices]
        eval_corpus = [corpus[i] for i in eval_indices]

        logger.info(f"Split corpus: {len(train_corpus)} train, {len(eval_corpus)} eval")
        return train_corpus, eval_corpus
