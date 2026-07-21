"""Utility functions for model loading and configuration."""
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Recommended models with metadata
RECOMMENDED_MODELS = {
    "gemma-2b": {
        "name": "google/gemma-2b",
        "parameters": "2B",
        "type": "language_model",
        "description": "Small efficient model suitable for fine-tuning with LoRA.",
    },
    "phi-2": {
        "name": "microsoft/phi-2",
        "parameters": "2.7B",
        "type": "language_model",
        "description": "Compact model with strong reasoning capabilities.",
    },
    "tinyllama": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "parameters": "1.1B",
        "type": "language_model",
        "description": "Ultra-lightweight chat model.",
    },
}


def get_model_info(model_key: str) -> Dict:
    """Get metadata about a recommended model.

    Args:
        model_key: Key in RECOMMENDED_MODELS (e.g., 'gemma-2b').

    Returns:
        Dictionary with model metadata.

    Raises:
        ValueError: If model_key is not found.
    """
    if model_key not in RECOMMENDED_MODELS:
        available = ", ".join(RECOMMENDED_MODELS.keys())
        raise ValueError(
            f"Unknown model '{model_key}'. Available: {available}"
        )

    return RECOMMENDED_MODELS[model_key]


def load_model_and_tokenizer(
    model_name: str,
    quantize: bool = True,
    device_map: str = "auto",
):
    """Load a language model and tokenizer with optional 4-bit quantization.

    Args:
        model_name: HuggingFace model identifier or short name.
        quantize: Whether to apply 4-bit BitsAndBytes quantization.
        device_map: Device placement strategy ('auto', 'cpu', 'cuda').

    Returns:
        Tuple of (model, tokenizer).

    Raises:
        RuntimeError: If model cannot be loaded.

    Example:
        >>> model, tokenizer = load_model_and_tokenizer("gemma-2b", quantize=True)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    # Resolve short names to full HuggingFace identifiers
    if model_name in RECOMMENDED_MODELS:
        full_name = RECOMMENDED_MODELS[model_name]["name"]
    else:
        full_name = model_name

    logger.info(f"Loading model: {full_name}")

    try:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(full_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Try loading with quantization
        if quantize:
            try:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    full_name,
                    quantization_config=bnb_config,
                    device_map=device_map,
                    trust_remote_code=True,
                )
                logger.info("Model loaded with 4-bit quantization")
            except (ImportError, Exception) as e:
                # Fallback: load without quantization
                logger.warning(
                    f"4-bit quantization failed ({e}), loading without quantization"
                )
                model = AutoModelForCausalLM.from_pretrained(
                    full_name,
                    device_map=device_map,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True,
                )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                full_name,
                device_map=device_map,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True,
            )
            logger.info("Model loaded without quantization")

        return model, tokenizer

    except Exception as e:
        raise RuntimeError(f"Failed to load model '{full_name}': {e}") from e


def verify_lora_compatibility(model) -> bool:
    """Verify that a model has modules compatible with LoRA.

    LoRA requires linear layers in target modules (typically q_proj, v_proj).

    Args:
        model: The loaded model to check.

    Returns:
        True if model has LoRA-compatible modules, False otherwise.

    Example:
        >>> model, tokenizer = load_model_and_tokenizer("gemma-2b")
        >>> is_compatible = verify_lora_compatibility(model)
    """
    target_modules = ["q_proj", "v_proj"]

    for name, module in model.named_modules():
        # Check if any target module is present
        for target in target_modules:
            if target in name:
                logger.info(f"Found LoRA-compatible module: {name}")
                return True

    logger.warning("No LoRA-compatible modules found")
    return False
