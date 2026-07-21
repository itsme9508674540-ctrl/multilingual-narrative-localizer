# Multilingual Narrative Localizer

A production-ready ML pipeline for transforming English short stories into Hindi summaries and translations using LoRA-fine-tuned Large Language Models.

## Overview

The Multilingual Narrative Localizer is an end-to-end system for:
- **Data Pipeline**: Clean and format English narratives into training pairs
- **Training**: Fine-tune language models with LoRA for parameter efficiency
- **Inference**: Generate Hindi summaries and translations of English stories
- **Evaluation**: Assess quality using ROUGE, BLEU, chrF, and LLM-as-Judge metrics
- **RAG**: Retrieve relevant story sections for context-aware question answering

## Features

### Data Processing
- **Text Cleaning**: Remove HTML artifacts, fix mojibake, handle escaped unicode
- **Instruction Formatting**: Convert raw text into instruction-response training pairs
- **Parallel Corpus**: Generate English-Hindi pairs via translation backends
- **Tokenization**: HuggingFace tokenizer with max sequence length enforcement

### Training
- **LoRA Fine-Tuning**: 4-bit quantized base models with parameter-efficient adapters
- **Configurable Hyperparameters**: Rank (4-128), alpha (8-256), dropout (0.0-1.0), epochs (1-100)
- **Validation Splits**: Built-in train/validation splitting with checkpoint management
- **Error Handling**: NaN detection and rescue checkpoint saving

### Inference
- **Dual Tasks**: Summarization (max 30% of input length) and translation (up to 2x input)
- **Merged Adapters**: Combine LoRA weights with base model for faster inference
- **Validation**: Input length checks (10-1024 tokens) and Devanagari script verification
- **Quantization Support**: 4-bit inference for memory-efficient deployment

### Evaluation
- **ROUGE Metrics**: ROUGE-1, ROUGE-2, ROUGE-L F1 scores for summarization
- **Translation Metrics**: BLEU and chrF corpus-level scores
- **LLM Judge**: GPT-4 based evaluation on narrative flow, cultural appropriateness, meaning preservation (1-5 scale)
- **Report Generation**: JSON formatted evaluation reports with statistics

### RAG System
- **Semantic Chunking**: 200-500 token chunks with 50-token overlap
- **FAISS Indexing**: Fast similarity-based retrieval (IndexFlatIP for cosine)
- **Threshold Filtering**: Minimum similarity score of 0.5
- **Extractive Answering**: Combine top chunks with query-aware sentence selection

## Installation

### Prerequisites
- Python 3.10 or higher
- CUDA 11.8+ (for GPU acceleration, optional but recommended)

### Setup

```bash
# Clone repository
git clone <repository_url>
cd multilingual-narrative-localizer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
```
transformers==4.44.2
peft==0.12.0
torch==2.4.0
datasets==2.21.0
bitsandbytes==0.43.3
sentence-transformers==3.0.1
faiss-cpu==1.8.0.post1
deep-translator==1.11.4
rouge-score==0.1.2
sacrebleu==2.4.0
pytest==7.4.3
hypothesis==6.88.0
```

## Quick Start

### Demo Pipeline
Run the complete pipeline with 5 sample stories:

```bash
python pipeline.py --mode demo
```

Output:
- `output/training_data.json` - Instruction-response pairs and parallel corpus
- `output/evaluation_report.json` - Mock evaluation metrics

### Training

```python
from training.trainer import LoRATrainer
from training.models import LoRAConfig

# Load model with LoRA
config = LoRAConfig(
    rank=16,
    alpha=32,
    dropout=0.05,
    epochs=3
)

trainer = LoRATrainer("google/gemma-2b", lora_config=config)
result = trainer.train("output/training_data.json", output_dir="models/adapter")

print(f"Training completed: {result.epochs_completed} epochs")
print(f"Training losses: {result.training_losses}")
```

### Inference

```python
from inference.localizer import NarrativeLocalizer

# Load model with adapter
localizer = NarrativeLocalizer("google/gemma-2b", "models/adapter")

# Summarize
story = "In a small village at the edge of a great forest..."
summary = localizer.summarize(story)
print(summary)

# Translate to Hindi
hindi_translation = localizer.translate(story)
print(hindi_translation)
```

### Evaluation

```python
from evaluation.evaluators import SummarizationEvaluator, TranslationEvaluator, LLMJudge

evaluator = SummarizationEvaluator()
rouge_result = evaluator.evaluate(predictions, references)
print(f"ROUGE-1 F1: {rouge_result.rouge1_f1:.3f}")

translator_eval = TranslationEvaluator()
trans_result = translator_eval.evaluate(predictions, references)
print(f"BLEU: {trans_result.bleu_score:.3f}, chrF: {trans_result.chrf_score:.3f}")

judge = LLMJudge(api_key="sk-...")  # or None for mock scoring
judge_result = judge.evaluate(translations, references)
print(f"Narrative Flow: {judge_result.narrative_flow.mean:.2f}/5")
```

### RAG System

```python
from rag.story_rag import StoryRAG

rag = StoryRAG()
rag.ingest("Once upon a time in a faraway land...")

# Query
response = rag.query("Where does the story take place?")
print(f"Answer: {response.answer}")
print(f"Confidence: {'High' if response.similarity_scores else 'Low'}")
```

## Project Structure

```
multilingual-narrative-localizer/
├── data_pipeline/           # Data processing
│   ├── models.py           # Data class definitions
│   ├── cleaner.py          # Text cleaning and preprocessing
│   ├── formatter.py        # Instruction-response formatting
│   ├── loader.py           # Dataset loading and filtering
│   ├── corpus_generator.py # English-Hindi parallel corpus
│   ├── serializer.py       # JSON serialization
│   └── exceptions.py       # Custom exceptions
├── training/               # Fine-tuning with LoRA
│   ├── models.py          # LoRAConfig, TrainingResult
│   └── trainer.py         # LoRATrainer class
├── inference/             # Deployment and inference
│   └── localizer.py       # NarrativeLocalizer class
├── evaluation/            # Evaluation metrics
│   ├── models.py         # Result dataclasses
│   └── evaluators.py     # ROUGE, BLEU, LLM judge
├── rag/                  # Retrieval-Augmented Generation
│   ├── models.py        # RAGResponse
│   └── story_rag.py     # StoryRAG class
├── tests/               # Unit and integration tests
│   ├── conftest.py     # Pytest configuration
│   ├── test_formatter.py
│   └── test_loader.py
├── notebooks/          # Jupyter notebooks
│   └── demo_inference.ipynb
├── model_utils.py      # Model loading utilities
├── pipeline.py         # Main orchestration
├── pyproject.toml      # Project metadata
└── README.md          # This file
```

## Configuration

### Model Selection

Recommended models for LoRA fine-tuning:

```python
from model_utils import get_model_info

# View available models
models = ["gemma-2b", "phi-2", "tinyllama"]
for m in models:
    info = get_model_info(m)
    print(f"{info['name']}: {info['parameters']} ({info['type']})")
```

### Hyperparameter Ranges

| Parameter | Min | Max | Default |
|-----------|-----|-----|---------|
| LoRA Rank | 4 | 128 | 16 |
| LoRA Alpha | 8 | 256 | 32 |
| Dropout | 0.0 | 1.0 | 0.05 |
| Epochs | 1 | 100 | 3 |
| Batch Size | 1 | 64 | 4 |

## Testing

### Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_formatter.py

# Run with hypothesis profile
pytest tests/ --hypothesis-profile=ci
```

### Test Profiles

- **dev** (default): 100 examples, 5000ms deadline
- **ci**: 200 examples, 5000ms deadline

## Performance Notes

### Quantization
- 4-bit BitsAndBytes significantly reduces memory (75-80% reduction)
- Trade-off: Slight latency increase (~5-10%)
- Strongly recommended for models > 7B parameters

### LoRA Efficiency
- Reduces trainable parameters by 90-95% vs full fine-tuning
- Typically requires 2-4x less VRAM than standard fine-tuning
- Training time similar to base model fine-tuning

### RAG Retrieval
- FAISS IndexFlatIP: O(n) search, suitable for <1M documents
- Consider IndexHNSW or IndexIVFFlat for larger corpora
- Similarity threshold tuning critical for precision/recall balance

## Troubleshooting

### Out of Memory (OOM)
1. Reduce `batch_size` in LoRAConfig
2. Enable `--quantize` flag in model loading
3. Reduce `max_seq_length` in tokenizer
4. Use smaller base model (tinyllama vs gemma-2b)

### Low Translation Quality
1. Increase LoRA `rank` (16 → 32/64)
2. Extend training `epochs` (3 → 5-10)
3. Use GoogleTranslateBackend instead of mock for training data
4. Collect more diverse training examples

### Slow RAG Queries
1. Use IndexHNSW for faster approximate search
2. Reduce chunk size (tokens) for faster embedding
3. Pre-compute embeddings and cache results
4. Consider hybrid BM25 + semantic search

## Citation

```bibtex
@software{multilingual_narrative_localizer,
  title={Multilingual Narrative Localizer},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/multilingual-narrative-localizer}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -am 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Acknowledgments

- HuggingFace for Transformers and Datasets libraries
- Meta for FAISS vector search
- OpenAI for GPT-based evaluation capabilities

## Support

For issues, questions, or contributions, please open an issue on GitHub or contact the development team.

