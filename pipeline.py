"""Main pipeline orchestration for the multilingual narrative localizer."""
import argparse
import json
import logging
import os
from typing import List

from data_pipeline.cleaner import TextCleaner
from data_pipeline.formatter import InstructionFormatter
from data_pipeline.corpus_generator import ParallelCorpusGenerator, MockTranslateBackend
from data_pipeline.serializer import InstructionResponseSerializer
from evaluation.models import ROUGEResult, TranslationResult, JudgeResult, ScoreSummary
from evaluation.evaluators import EvaluationReporter

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Demo stories for testing
DEMO_STORIES = [
    "In a small village at the edge of a great forest, there lived a young shepherd named Asha. "
    "Every morning, she would take her flock of sheep to graze in the meadows. One fateful day, "
    "she discovered an ancient temple hidden deep within the forest. The temple was covered in "
    "moss and vines, but it still held a magical aura. Asha decided to explore its mysteries.",

    "The old lighthouse keeper named Raj had guarded the beacon for fifty years. He knew every "
    "stone, every creak in the floor, and every secret passage. One night, during a terrible storm, "
    "a ship in distress sent signals. Raj raced to the top of the lighthouse and kept the light "
    "burning bright, guiding the ship safely to the harbor.",

    "Priya was a young artist in the city who loved to paint traditional patterns. Her art was "
    "inspired by the legends her grandmother told her. One day, a famous gallery owner discovered "
    "her work and offered to display her paintings. Her dream of sharing her heritage through art "
    "was finally coming true.",

    "The monsoon rains had flooded the village square, turning it into a temporary lake. The children "
    "couldn't go to school, and the merchants couldn't sell their goods. But the clever village "
    "headman organized the youth to build temporary bridges using bamboo and rope. Within days, "
    "the village was back to normal, united by their shared effort.",

    "Deep in the mountains lived a wise old sage who had studied the ancient texts for a lifetime. "
    "Young scholars from across the land would come to seek his wisdom. He would teach them not just "
    "from books, but from nature itself. Every leaf, every stream, every stone had lessons to offer "
    "to those willing to listen.",
]


def run_demo_pipeline():
    """Run the complete pipeline with 5 demo stories.

    This demo:
    1. Cleans raw English stories
    2. Formats them into instruction-response pairs
    3. Generates English-Hindi parallel corpus
    4. Saves training data
    5. Creates a mock evaluation report
    """
    logger.info("Starting demo pipeline...")

    # Initialize components
    cleaner = TextCleaner()
    formatter = InstructionFormatter()
    corpus_gen = ParallelCorpusGenerator(backend=MockTranslateBackend())
    serializer = InstructionResponseSerializer()

    # Step 1: Clean stories
    logger.info("Step 1: Cleaning stories...")
    cleaned_stories = []
    for i, story in enumerate(DEMO_STORIES):
        cleaned = cleaner.clean(story)
        if cleaned:
            cleaned_stories.append(cleaned)
            logger.debug(f"Cleaned story {i+1}")

    logger.info(f"Cleaned {len(cleaned_stories)} stories")

    # Step 2: Format into instruction-response pairs
    logger.info("Step 2: Formatting instruction-response pairs...")
    pairs = []
    for story in cleaned_stories:
        # Summarization pair
        summ_pair = formatter.format_summarization(story)
        if summ_pair:
            pairs.append(summ_pair)

        # Translation pair
        trans_pair = formatter.format_translation(story)
        if trans_pair:
            pairs.append(trans_pair)

    logger.info(f"Generated {len(pairs)} instruction-response pairs")

    # Step 3: Generate parallel corpus (English-Hindi)
    logger.info("Step 3: Generating parallel corpus...")
    corpus = corpus_gen.generate(cleaned_stories, count=len(cleaned_stories))
    train_corpus, eval_corpus = corpus_gen.split(corpus)

    logger.info(f"Generated {len(corpus)} parallel records ({len(train_corpus)} train, {len(eval_corpus)} eval)")

    # Step 4: Save training data
    logger.info("Step 4: Saving training data...")
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    training_data = {
        "instruction_response_pairs": [
            {
                "instruction": p.instruction,
                "response": p.response,
                "task_type": p.task_type,
                "sample_id": p.sample_id,
                "source_language": p.source_language,
                "target_language": getattr(p, 'target_language', None),
            }
            for p in pairs
        ],
        "parallel_corpus": [
            {
                "source_text": r.source_text,
                "target_text": r.target_text,
                "source_language": r.source_language,
                "target_language": r.target_language,
                "sample_id": r.sample_id,
            }
            for r in corpus
        ],
    }

    training_data_path = os.path.join(output_dir, "training_data.json")
    with open(training_data_path, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved training data to {training_data_path}")

    # Step 5: Create mock evaluation report
    logger.info("Step 5: Creating evaluation report...")
    mock_rouge = ROUGEResult(
        rouge1_f1=0.45,
        rouge2_f1=0.32,
        rougeL_f1=0.38,
        num_samples=len(eval_corpus),
        num_excluded=0,
    )

    mock_translation = TranslationResult(
        bleu_score=0.38,
        chrf_score=0.55,
        num_samples=len(eval_corpus),
        num_excluded=0,
    )

    mock_judge = JudgeResult(
        narrative_flow=ScoreSummary(mean=4.2, min=3, max=5),
        cultural_appropriateness=ScoreSummary(mean=4.1, min=3, max=5),
        meaning_preservation=ScoreSummary(mean=4.0, min=3, max=5),
        num_samples=len(eval_corpus),
        num_excluded=0,
    )

    report_path = os.path.join(output_dir, "evaluation_report.json")
    EvaluationReporter.generate_report(
        rouge_result=mock_rouge,
        translation_result=mock_translation,
        judge_result=mock_judge,
        output_path=report_path,
    )

    logger.info(f"Saved evaluation report to {report_path}")
    logger.info("Demo pipeline completed successfully!")


def main():
    """Main entry point with command-line interface."""
    parser = argparse.ArgumentParser(
        description="Multilingual Narrative Localizer Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "full", "evaluate"],
        default="demo",
        help="Pipeline mode: demo (quick test), full (end-to-end), or evaluate (evaluation only)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="HuggingFace dataset name (for full mode)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for results",
    )

    args = parser.parse_args()

    if args.mode == "demo":
        logger.info("Running in DEMO mode")
        run_demo_pipeline()

    elif args.mode == "full":
        logger.info("Running in FULL mode")
        if not args.dataset:
            logger.error("--dataset required for full mode")
            return
        logger.info(f"Full pipeline would process dataset: {args.dataset}")
        # Full implementation would load large datasets and train/evaluate

    elif args.mode == "evaluate":
        logger.info("Running in EVALUATE mode")
        logger.info(f"Evaluation would use data from {args.output_dir}")

    logger.info("Pipeline execution completed")


if __name__ == "__main__":
    main()
    print(serializer.serialize(cleaned))
