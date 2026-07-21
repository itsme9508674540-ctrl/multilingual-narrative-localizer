"""Custom exceptions for the data pipeline module."""


class DataPipelineError(Exception):
    """Raised when the data pipeline encounters an unrecoverable error.

    This includes failures such as:
    - Dataset source unreachable or returning errors during loading
    - Insufficient valid samples after filtering (minimum 500 required)
    """

    def __init__(self, message: str, source: str | None = None):
        self.source = source
        super().__init__(message)
