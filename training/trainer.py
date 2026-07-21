"""LoRA fine-tuning trainer using PEFT and Hugging Face Transformers."""
import logging
import math
import os
from typing import Optional
from training.models import LoRAConfig, TrainingResult

logger = logging.getLogger(__name__)


class LoRATrainer:
    """Fine-tunes a base model with LoRA adapters using PEFT.

    Applies Low-Rank Adaptation to query and value projection layers
    for parameter-efficient fine-tuning.
    """

    def __init__(self, model_name: str, lora_config: Optional[LoRAConfig] = None):
        """Initialize the trainer with model and LoRA configuration.

        Args:
            model_name: HuggingFace model identifier (e.g., 'google/gemma-2b').
            lora_config: LoRA hyperparameters. Uses defaults if None.

        Raises:
            ValueError: If LoRA config parameters are out of valid ranges.
        """
        self.model_name = model_name
        self.config = lora_config or LoRAConfig()
        self._validate_config()
        self.model = None
        self.tokenizer = None

    def _validate_config(self):
        """Validate LoRA configuration parameters are within acceptable ranges."""
        if not (4 <= self.config.rank <= 128):
            raise ValueError(f"LoRA rank must be 4-128, got {self.config.rank}")
        if not (8 <= self.config.alpha <= 256):
            raise ValueError(f"LoRA alpha must be 8-256, got {self.config.alpha}")
        if not (0.0 <= self.config.dropout <= 1.0):
            raise ValueError(f"LoRA dropout must be 0.0-1.0, got {self.config.dropout}")
        if not (1 <= self.config.epochs <= 100):
            raise ValueError(f"Epochs must be 1-100, got {self.config.epochs}")

    def setup_model(self):
        """Load base model with quantization and apply LoRA adapters.

        Loads the model in 4-bit quantization and applies LoRA to the
        target modules (q_proj, v_proj by default).
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        import torch

        # Quantization config for 4-bit loading
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        logger.info(f"Loading model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)

        # Apply LoRA
        peft_config = LoraConfig(
            r=self.config.rank,
            lora_alpha=self.config.alpha,
            lora_dropout=self.config.dropout,
            target_modules=self.config.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.model = get_peft_model(self.model, peft_config)
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"LoRA applied: {trainable_params:,} trainable params "
            f"({100 * trainable_params / total_params:.2f}% of {total_params:,} total)"
        )

    def train(self, dataset_path: str, output_dir: str = "models/adapter") -> TrainingResult:
        """Train the model with LoRA on the provided dataset.

        Args:
            dataset_path: Path to the training dataset (JSON format).
            output_dir: Directory to save adapter weights.

        Returns:
            TrainingResult with training metrics and adapter path.
        """
        from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
        from datasets import load_dataset

        if self.model is None:
            self.setup_model()

        # Load dataset
        dataset = load_dataset("json", data_files=dataset_path, split="train")

        # Tokenize
        def tokenize_fn(examples):
            texts = [
                f"{inst}\n\n### Response:\n{resp}"
                for inst, resp in zip(examples["instruction"], examples["response"])
            ]
            return self.tokenizer(
                texts,
                max_length=self.config.max_seq_length,
                truncation=True,
                padding=False,
            )

        tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)

        # Split into train/validation
        split = tokenized.train_test_split(test_size=self.config.validation_split, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]

        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            weight_decay=0.01,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=10,
            fp16=True,
            report_to="none",
            load_best_model_at_end=True,
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer, mlm=False
        )

        # Train
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )

        training_losses = []
        validation_losses = []
        epochs_completed = 0

        try:
            train_result = trainer.train()

            # Extract per-epoch losses from log history
            for log_entry in trainer.state.log_history:
                if "loss" in log_entry and "eval_loss" not in log_entry:
                    training_losses.append(log_entry["loss"])
                if "eval_loss" in log_entry:
                    validation_losses.append(log_entry["eval_loss"])

            # Check for NaN
            if any(math.isnan(loss) for loss in training_losses):
                raise ValueError("Training loss became NaN")

            # Save adapter
            self.save_adapter(output_dir)

            return TrainingResult(
                epochs_completed=epochs_completed or self.config.epochs,
                training_losses=training_losses,
                validation_losses=validation_losses,
                adapter_path=output_dir,
                error=None,
            )

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Training failed: {error_msg}")

            # Save checkpoint if at least one epoch completed
            if epochs_completed > 0:
                checkpoint_dir = f"{output_dir}/checkpoint-rescue"
                os.makedirs(checkpoint_dir, exist_ok=True)
                self.model.save_pretrained(checkpoint_dir)
                logger.info(f"Saved rescue checkpoint to {checkpoint_dir}")

            return TrainingResult(
                epochs_completed=epochs_completed,
                training_losses=training_losses,
                validation_losses=validation_losses,
                adapter_path=output_dir if epochs_completed > 0 else "",
                error=error_msg,
            )

    def save_adapter(self, path: str) -> None:
        """Save LoRA adapter weights separately from the base model.

        Args:
            path: Directory to save adapter weights.
        """
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info(f"Adapter weights saved to {path}")
