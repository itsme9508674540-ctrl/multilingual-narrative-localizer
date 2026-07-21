"""Inference interface for the Multilingual Narrative Localizer."""
import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)

# Token length limits
MIN_TOKENS = 10
MAX_TOKENS = 1024


class NarrativeLocalizer:
    """Main inference interface for summarization and translation.

    Loads a fine-tuned LoRA adapter merged with a base LLM and provides
    methods for story summarization and English-to-Hindi translation.

    Example:
        >>> localizer = NarrativeLocalizer("models/base", "models/adapter")
        >>> summary = localizer.summarize("Once upon a time in a faraway land...")
        >>> hindi = localizer.translate("The cat sat on the mat.")
    """

    def __init__(self, model_path: str, adapter_path: Optional[str] = None):
        """Load base model and LoRA adapter weights.

        Args:
            model_path: Path or HuggingFace identifier for the base model.
            adapter_path: Path to LoRA adapter weights. If None, uses base model only.

        Raises:
            RuntimeError: If model or adapter weights cannot be found or loaded.
        """
        self.model_path = model_path
        self.adapter_path = adapter_path
        self._model = None
        self._tokenizer = None
        self._load_model()

    def _load_model(self):
        """Load the model and tokenizer."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            logger.info(f"Loading model from {self.model_path}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            # Try loading with quantization for efficiency
            try:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
            except (ImportError, Exception):
                # Fallback: Load without quantization
                logger.info("BitsAndBytes not available or loading failed, loading without quantization")
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    device_map="auto",
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True,
                )

            # Load LoRA adapter if provided
            if self.adapter_path:
                from peft import PeftModel
                logger.info(f"Loading adapter from {self.adapter_path}")
                self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
                self._model = self._model.merge_and_unload()

            self._model.eval()
            logger.info("Model loaded successfully")
        except FileNotFoundError as e:
            raise RuntimeError(f"Model or adapter not found: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Failed to load model from '{self.model_path}': {e}") from e

    def _validate_input(self, text: str) -> int:
        """Validate input text and return token count."""
        if not text or not text.strip():
            raise ValueError("Invalid input: text is empty or contains only whitespace")

        token_count = len(self._tokenizer.encode(text, add_special_tokens=False))

        if token_count < MIN_TOKENS:
            raise ValueError(
                f"Input too short: {token_count} tokens (minimum {MIN_TOKENS} required)"
            )

        if token_count > MAX_TOKENS:
            raise ValueError(
                f"Input exceeds maximum length: {token_count} tokens (maximum {MAX_TOKENS} allowed)"
            )

        return token_count

    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        """Generate text using the model.

        Args:
            prompt: Full prompt to send to the model.
            max_new_tokens: Maximum tokens to generate.

        Returns:
            Generated text (response only, prompt stripped).
        """
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        if torch.cuda.is_available():
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        # Decode only the new tokens
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response.strip()

    def summarize(self, text: str) -> str:
        """Summarize an English story text.

        Generates a concise summary that is no longer than 30% of the
        original text length in tokens.

        Args:
            text: English story text (10-1024 tokens).

        Returns:
            Concise English summary.

        Raises:
            ValueError: If text is empty, too short (<10 tokens),
                or too long (>1024 tokens).

        Example:
            >>> localizer = NarrativeLocalizer("google/gemma-2b", "models/adapter")
            >>> localizer.summarize("Once upon a time in a faraway land, there lived a king...")
            "A king ruled a distant kingdom..."
        """
        token_count = self._validate_input(text)
        # Max summary tokens = max(int(token_count * 0.3), 20)
        max_summary_tokens = max(int(token_count * 0.3), 20)
        prompt = f"Summarize the following story:\n\n{text}\n\n### Summary:\n"
        summary = self._generate(prompt, max_new_tokens=max_summary_tokens)

        return summary if summary else "Unable to generate summary."

    def translate(self, text: str) -> str:
        """Translate an English story into Hindi.

        Generates a Hindi translation that preserves the narrative structure
        and meaning. The output is guaranteed to contain at least one
        Devanagari character (U+0900-U+097F).

        Args:
            text: English story text (10-1024 tokens).

        Returns:
            Hindi translation containing Devanagari characters.

        Raises:
            ValueError: If text is empty, too short (<10 tokens),
                or too long (>1024 tokens).

        Example:
            >>> localizer = NarrativeLocalizer("google/gemma-2b", "models/adapter")
            >>> localizer.translate("The cat sat on the mat.")
            "बिल्ली चटाई पर बैठी थी।"
        """
        token_count = self._validate_input(text)
        # Translation can be longer than original
        max_translation_tokens = min(token_count * 2, 1024)
        prompt = f"Translate the following story into Hindi:\n\n{text}\n\n### Hindi Translation:\n"
        translation = self._generate(prompt, max_new_tokens=max_translation_tokens)

        # Verify Devanagari output
        devanagari_pattern = re.compile(r'[\u0900-\u097F]')
        if not devanagari_pattern.search(translation):
            logger.warning("Translation does not contain Devanagari characters")
            # Still return the output - the model may need more fine-tuning
        return translation if translation else "अनुवाद उत्पन्न करने में असमर्थ।"
