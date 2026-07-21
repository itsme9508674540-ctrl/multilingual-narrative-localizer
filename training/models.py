"""Data models for the training module."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning.

    Attributes:
        rank: LoRA rank parameter (range: 4-128).
        alpha: LoRA alpha scaling factor (range: 8-256).
        dropout: Dropout rate for LoRA layers (range: 0.0-1.0).
        target_modules: List of model modules to apply LoRA to.
        epochs: Number of training epochs (range: 1-100).
        validation_split: Fraction of training data used for validation.
        learning_rate: Learning rate for the optimizer.
        batch_size: Training batch size.
        max_seq_length: Maximum sequence length for tokenization.
    """

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    epochs: int = 3
    validation_split: float = 0.1
    learning_rate: float = 2e-4
    batch_size: int = 4
    max_seq_length: int = 2048


@dataclass
class TrainingResult:
    """Result of a training run.

    Attributes:
        epochs_completed: Number of epochs successfully completed.
        training_losses: Training loss value per epoch.
        validation_losses: Validation loss value per epoch.
        adapter_path: Path to the saved adapter weights.
        error: Error message if training failed, None otherwise.
    """

    epochs_completed: int
    training_losses: List[float]
    validation_losses: List[float]
    adapter_path: str
    error: Optional[str] = None
