"""Tests for the data_pipeline.loader module."""
import pytest
from unittest.mock import Mock, patch

from data_pipeline.loader import DatasetLoader
from data_pipeline.exceptions import DataPipelineError


class TestDatasetLoaderInit:
    """Tests for DatasetLoader initialization."""

    def test_init_default_tokenizer(self):
        """Test initialization with default tokenizer."""
        loader = DatasetLoader()
        assert loader.tokenizer is not None
        assert hasattr(loader.tokenizer, 'encode')

    def test_init_custom_tokenizer(self):
        """Test initialization with custom tokenizer."""
        custom_tokenizer = Mock()
        loader = DatasetLoader(tokenizer=custom_tokenizer)
        assert loader.tokenizer is custom_tokenizer


class TestCountTokens:
    """Tests for count_tokens method."""

    def test_count_tokens_basic(self):
        """Test token counting."""
        loader = DatasetLoader()
        text = "This is a test sentence."
        count = loader.count_tokens(text)

        # Should return a positive count
        assert isinstance(count, int)
        assert count > 0

    def test_count_tokens_empty(self):
        """Test token counting for empty text."""
        loader = DatasetLoader()
        count = loader.count_tokens("")

        assert count == 0

    def test_count_tokens_whitespace_only(self):
        """Test token counting for whitespace-only text."""
        loader = DatasetLoader()
        count = loader.count_tokens("   \n\t  ")

        assert count == 0


class TestLoad:
    """Tests for load method with mock datasets."""

    def test_load_valid_dataset(self):
        """Test loading a valid dataset."""
        loader = DatasetLoader()

        # Mock the datasets.load_dataset function
        with patch('data_pipeline.loader.load_dataset') as mock_load:
            mock_dataset = Mock()
            mock_dataset.column_names = ['text', 'other']
            mock_dataset.__iter__ = Mock(return_value=iter([
                {'text': 'Article 1 with enough content to exceed minimum tokens needed.'},
                {'text': 'Article 2 with even more content to ensure we have a valid article.'},
                {'text': 'Short article 3 content.'},
            ]))
            mock_load.return_value = mock_dataset

            result = loader.load('wikitext', split='train', text_column='text')

            assert isinstance(result, list)
            assert all(isinstance(text, str) for text in result)

    def test_load_insufficient_samples(self):
        """Test error when dataset has too few samples."""
        loader = DatasetLoader()

        with patch('data_pipeline.loader.load_dataset') as mock_load:
            mock_dataset = Mock()
            mock_dataset.column_names = ['text']
            mock_dataset.__iter__ = Mock(return_value=iter([
                {'text': 'Short article with some content.'},
            ]))
            mock_load.return_value = mock_dataset

            with pytest.raises(DataPipelineError) as exc_info:
                loader.load('small_dataset', split='train', text_column='text')

            assert 'source' in str(exc_info.value) or 'minimum' in str(exc_info.value).lower()

    def test_load_missing_column(self):
        """Test error when text column is missing."""
        loader = DatasetLoader()

        with patch('data_pipeline.loader.load_dataset') as mock_load:
            mock_dataset = Mock()
            mock_dataset.column_names = ['other_column']
            mock_load.return_value = mock_dataset

            with pytest.raises(DataPipelineError):
                loader.load('dataset', split='train', text_column='missing_column')


class TestTruncateAtSentenceBoundary:
    """Tests for truncate_at_sentence_boundary method."""

    def test_truncate_within_limit(self):
        """Test truncation of text within token limit."""
        loader = DatasetLoader()
        text = "First sentence. Second sentence. Third sentence."

        truncated = loader.truncate_at_sentence_boundary(text, max_tokens=100)

        # Should return full text if under limit
        assert len(loader.count_tokens(truncated)) <= 100

    def test_truncate_exceeding_limit(self):
        """Test truncation of text exceeding token limit."""
        loader = DatasetLoader()
        text = "First sentence. " * 100

        truncated = loader.truncate_at_sentence_boundary(text, max_tokens=50)

        # Should truncate and end at a sentence boundary
        token_count = len(loader.tokenizer.encode(truncated, add_special_tokens=False))
        assert token_count <= 50
        assert truncated.endswith(('.', '!', '?')) or truncated[-1] != ' '

    def test_truncate_preserves_sentence_boundary(self):
        """Test that truncation respects sentence boundaries."""
        loader = DatasetLoader()
        text = "Complete sentence one. Complete sentence two. Complete sentence three."

        truncated = loader.truncate_at_sentence_boundary(text, max_tokens=20)

        # Should end with punctuation
        assert truncated.rstrip().endswith(('.', '!', '?'))


class TestFilterByMinTokens:
    """Tests for filter_by_min_tokens method."""

    def test_filter_above_threshold(self):
        """Test filtering text above minimum token count."""
        loader = DatasetLoader()
        text = "This is a test text with sufficient tokens to pass the filter."

        result = loader.filter_by_min_tokens(text, min_tokens=5)

        assert result is True

    def test_filter_below_threshold(self):
        """Test filtering text below minimum token count."""
        loader = DatasetLoader()
        text = "Short."

        result = loader.filter_by_min_tokens(text, min_tokens=50)

        assert result is False

    def test_filter_empty_text(self):
        """Test filtering empty text."""
        loader = DatasetLoader()
        result = loader.filter_by_min_tokens("", min_tokens=10)

        assert result is False
