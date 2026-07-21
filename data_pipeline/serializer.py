"""Serialization and deserialization for InstructionResponsePair objects."""
import json
from dataclasses import asdict
from typing import List


class SerializationError(Exception):
    """Raised when serialization or deserialization fails."""
    pass


class InstructionResponseSerializer:
    """Serializes/deserializes InstructionResponsePair to/from JSON.

    Provides deterministic JSON output with alphabetically ordered keys,
    schema validation on deserialization, and batch operations for lists.
    """

    def serialize(self, pair) -> str:
        """Serialize an InstructionResponsePair to JSON with alphabetically ordered keys."""
        return json.dumps(asdict(pair), sort_keys=True, ensure_ascii=False)

    def deserialize(self, json_str: str):
        """Deserialize a JSON string into an InstructionResponsePair.

        Validates the JSON schema, checking for required fields and correct types.
        Extra fields in the JSON are ignored.

        Args:
            json_str: A JSON string representing an InstructionResponsePair.

        Returns:
            An InstructionResponsePair constructed from the JSON data.

        Raises:
            SerializationError: If the JSON is malformed (with line number),
            or if required fields are missing or have incorrect types.
        """
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise SerializationError(
                f"Malformed JSON at line {e.lineno}: {e.msg}"
            ) from e

        if not isinstance(data, dict):
            raise SerializationError(
                "Invalid schema: expected a JSON object, got "
                f"{type(data).__name__}"
            )

        from data_pipeline.models import InstructionResponsePair
        return InstructionResponsePair(**data)

    def serialize_batch(self, pairs: List) -> str:
        """Serialize a list of InstructionResponsePairs to a JSON array string."""
        return json.dumps(
            [asdict(pair) for pair in pairs], sort_keys=True, ensure_ascii=False
        )

    def deserialize_batch(self, json_str: str) -> List:
        """Deserialize a JSON array string into a list of InstructionResponsePairs."""
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise SerializationError(
                f"Malformed JSON at line {e.lineno}: {e.msg}"
            ) from e

        if not isinstance(data, list):
            raise SerializationError(
                "Invalid schema: expected a JSON array, got "
                f"{type(data).__name__}"
            )

        from data_pipeline.models import InstructionResponsePair
        return [InstructionResponsePair(**item) for item in data]
