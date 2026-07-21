"""Pytest configuration and fixtures."""
import pytest
from hypothesis import settings, HealthCheck

# Configure Hypothesis for different profiles
def pytest_configure(config):
    """Configure test profiles."""
    # Test profile: dev (default for development)
    settings.register_profile(
        "dev",
        max_examples=100,
        deadline=5000,
        suppress_health_check=[HealthCheck.too_slow],
    )

    # Test profile: ci (for CI/CD)
    settings.register_profile(
        "ci",
        max_examples=200,
        deadline=5000,
        suppress_health_check=[HealthCheck.too_slow],
    )

    # Load profile (use 'dev' by default)
    settings.load_profile("dev")


@pytest.fixture
def mock_tokenizer():
    """Provide a mock tokenizer for testing.

    The mock tokenizer uses text.split() to approximate tokenization.
    """
    class MockTokenizer:
        def __init__(self):
            self.pad_token = "[PAD]"
            self.eos_token = "[EOS]"

        def encode(self, text, add_special_tokens=False, **kwargs):
            """Mock encoding using word splitting."""
            if not text or not text.strip():
                return []
            return text.strip().split()

        def decode(self, token_ids, skip_special_tokens=True):
            """Mock decoding."""
            return " ".join(str(t) for t in token_ids)

    return MockTokenizer()
