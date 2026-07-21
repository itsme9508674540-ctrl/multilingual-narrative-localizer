"""Tests for the data_pipeline.formatter module."""
import pytest
from hypothesis import given, strategies as st

from data_pipeline.formatter import InstructionFormatter, Tokenizer
from data_pipeline.models import InstructionResponsePair


class TestInstructionFormatter:
    """Tests for the InstructionFormatter class."""

    def test_format_summarization_basic(self):
        """Test basic summarization formatting."""
        formatter = InstructionFormatter()
        story = "Once upon a time in a faraway land, there lived a king."
        result = formatter.format_summarization(story)

        assert isinstance(result, InstructionResponsePair)
        assert "Summarize the following story" in result.instruction
        assert story in result.instruction
        assert result.task_type == "summarization"
        assert result.source_language == "en"

    def test_format_summarization_empty(self):
        """Test summarization with empty input."""
        formatter = InstructionFormatter()
        result = formatter.format_summarization("")

        assert result is None

    def test_format_summarization_whitespace_only(self):
        """Test summarization with whitespace-only input."""
        formatter = InstructionFormatter()
        result = formatter.format_summarization("   \n\t  ")

        assert result is None

    def test_format_translation_basic(self):
        """Test basic translation formatting."""
        formatter = InstructionFormatter()
        story = "The cat sat on the mat."
        result = formatter.format_translation(story)

        assert isinstance(result, InstructionResponsePair)
        assert "Translate the following story into Hindi" in result.instruction
        assert story in result.instruction
        assert result.task_type == "translation"
        assert result.source_language == "en"
        assert result.target_language == "hi"

    def test_format_translation_empty(self):
        """Test translation with empty input."""
        formatter = InstructionFormatter()
        result = formatter.format_translation("")

        assert result is None

    def test_format_translation_whitespace_only(self):
        """Test translation with whitespace-only input."""
        formatter = InstructionFormatter()
        result = formatter.format_translation("   \n\t  ")

        assert result is None

    @given(text=st.text(min_size=1).filter(lambda x: x.strip()))
    def test_format_summarization_non_empty_text(self, text):
        """Property test: non-empty text should produce valid pair."""
        formatter = InstructionFormatter()
        result = formatter.format_summarization(text)

        assert result is not None
        assert isinstance(result, InstructionResponsePair)
        assert result.instruction is not None
        assert result.task_type == "summarization"

    @given(text=st.text(min_size=1).filter(lambda x: x.strip()))
    def test_format_translation_non_empty_text(self, text):
        """Property test: non-empty text should produce valid pair."""
        formatter = InstructionFormatter()
        result = formatter.format_translation(text)

        assert result is not None
        assert isinstance(result, InstructionResponsePair)
        assert result.instruction is not None
        assert result.task_type == "translation"


class TestTokenizer:
    """Tests for the Tokenizer class."""

    def test_tokenizer_initialization(self):
        """Test tokenizer initialization."""
        tokenizer = Tokenizer()
        assert tokenizer.max_seq_length == 2048

    def test_tokenize_pair(self):
        """Test tokenizing a single pair."""
        tokenizer = Tokenizer()
        pair = InstructionResponsePair(
            instruction="Summarize this.",
            response="Summary here.",
            task_type="summarization",
            sample_id="test_001",
            source_language="en",
        )

        result = tokenizer.tokenize_pair(pair)

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" in result
        assert isinstance(result["input_ids"], list)
        assert len(result["input_ids"]) > 0

    def test_tokenize_batch(self):
        """Test tokenizing a batch of pairs."""
        tokenizer = Tokenizer()
        pairs = [
            InstructionResponsePair(
                instruction="Summarize 1.",
                response="Summary 1.",
                task_type="summarization",
                sample_id=f"test_{i:03d}",
                source_language="en",
            )
            for i in range(5)
        ]

        result = tokenizer.tokenize_batch(pairs)

        assert isinstance(result, dict)
        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" in result
        assert len(result["input_ids"]) == 5

    def test_tokenize_max_seq_length_enforcement(self):
        """Test that max_seq_length is enforced."""
        tokenizer = Tokenizer(max_seq_length=50)
        long_text = "word " * 100

        pair = InstructionResponsePair(
            instruction=long_text,
            response=long_text,
            task_type="summarization",
            sample_id="test_001",
            source_language="en",
        )

        result = tokenizer.tokenize_pair(pair)

        # Should be truncated to max_seq_length
        assert len(result["input_ids"]) <= 50

    def test_save_dataset_json(self, tmp_path):
        """Test saving tokenized dataset in JSON format."""
        tokenizer = Tokenizer()
        pairs = [
            InstructionResponsePair(
                instruction=f"Instruct {i}.",
                response=f"Response {i}.",
                task_type="summarization",
                sample_id=f"test_{i:03d}",
                source_language="en",
            )
            for i in range(3)
        ]

        output_file = tmp_path / "test_dataset.json"
        tokenizer.save_dataset(pairs, output_file, format="json")

        assert output_file.exists()
        # Verify JSON is valid
        import json
        with open(output_file) as f:
            data = json.load(f)
        assert isinstance(data, list)
        assert len(data) > 0

    def test_save_dataset_arrow(self, tmp_path):
        """Test saving tokenized dataset in Arrow format."""
        try:
            import pyarrow.parquet  # noqa
        except ImportError:
            pytest.skip("pyarrow not installed")

        tokenizer = Tokenizer()
        pairs = [
            InstructionResponsePair(
                instruction=f"Instruct {i}.",
                response=f"Response {i}.",
                task_type="summarization",
                sample_id=f"test_{i:03d}",
                source_language="en",
            )
            for i in range(3)
        ]

        output_file = tmp_path / "test_dataset.arrow"
        tokenizer.save_dataset(pairs, output_file, format="arrow")

        assert output_file.exists()
