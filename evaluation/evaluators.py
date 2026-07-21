"""Evaluation metrics and reporters for the pipeline."""
import json
import logging
import os
from typing import List, Optional

from evaluation.models import (
    ROUGEResult, TranslationResult, JudgeResult, ScoreSummary
)

logger = logging.getLogger(__name__)


class SummarizationEvaluator:
    """Evaluates summarization using ROUGE metrics."""

    def evaluate(self, predictions: List[str], references: List[str]) -> ROUGEResult:
        """Evaluate predictions against reference summaries using ROUGE.

        Args:
            predictions: List of predicted summaries.
            references: List of reference summaries.

        Returns:
            ROUGEResult with ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
        """
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        num_excluded = 0

        for pred, ref in zip(predictions, references):
            # Skip if either is empty
            if not pred or not ref or not pred.strip() or not ref.strip():
                num_excluded += 1
                continue

            scores = scorer.score(ref, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)

        # Calculate means (avoid division by zero)
        num_samples = len(rouge1_scores)
        rouge1_mean = sum(rouge1_scores) / num_samples if num_samples > 0 else 0.0
        rouge2_mean = sum(rouge2_scores) / num_samples if num_samples > 0 else 0.0
        rougeL_mean = sum(rougeL_scores) / num_samples if num_samples > 0 else 0.0

        return ROUGEResult(
            rouge1_f1=rouge1_mean,
            rouge2_f1=rouge2_mean,
            rougeL_f1=rougeL_mean,
            num_samples=num_samples + num_excluded,
            num_excluded=num_excluded,
        )


class TranslationEvaluator:
    """Evaluates translation quality using BLEU and chrF metrics."""

    def evaluate(self, predictions: List[str], references: List[str]) -> TranslationResult:
        """Evaluate predictions against reference translations.

        Args:
            predictions: List of predicted translations.
            references: List of reference translations (each a list of references per sample).

        Returns:
            TranslationResult with BLEU and chrF scores.
        """
        import sacrebleu

        # Prepare references: sacrebleu expects List[List[str]]
        refs = [ref if isinstance(ref, list) else [ref] for ref in references]

        num_excluded = 0
        valid_predictions = []
        valid_refs = []

        for pred, ref_list in zip(predictions, refs):
            # Skip if prediction is empty
            if not pred or not pred.strip():
                num_excluded += 1
                continue

            # Skip if all references are empty
            if all(not r or not r.strip() for r in ref_list):
                num_excluded += 1
                continue

            valid_predictions.append(pred)
            valid_refs.append(ref_list)

        # Calculate BLEU and chrF
        if valid_predictions:
            bleu = sacrebleu.corpus_bleu(valid_predictions, valid_refs)
            chrf = sacrebleu.corpus_chrf(valid_predictions, valid_refs)
            bleu_score = bleu.score
            chrf_score = chrf.score
        else:
            bleu_score = 0.0
            chrf_score = 0.0

        return TranslationResult(
            bleu_score=bleu_score,
            chrf_score=chrf_score,
            num_samples=len(valid_predictions) + num_excluded,
            num_excluded=num_excluded,
        )


class LLMJudge:
    """Evaluates translations using an LLM judge (with mock fallback)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """Initialize the judge with optional OpenAI API key.

        Args:
            api_key: OpenAI API key. If None, uses mock scoring.
            model: LLM model identifier (default: gpt-4).
        """
        self.api_key = api_key
        self.model = model
        self.use_mock = api_key is None

    def evaluate(self, translations: List[str], references: List[str]) -> JudgeResult:
        """Evaluate translations on narrative flow, cultural appropriateness, and meaning preservation.

        Uses an LLM judge to score on 1-5 scale. Falls back to mock scoring if no API key.

        Args:
            translations: List of Hindi translations to evaluate.
            references: List of English source texts.

        Returns:
            JudgeResult with score summaries for each dimension.
        """
        if self.use_mock:
            return self._mock_evaluate(translations, references)

        # Real LLM evaluation (requires OpenAI API key)
        scores = {
            'narrative_flow': [],
            'cultural_appropriateness': [],
            'meaning_preservation': [],
        }

        num_excluded = 0

        for translation, reference in zip(translations, references):
            if not translation or not translation.strip() or not reference or not reference.strip():
                num_excluded += 1
                continue

            # Prompt the LLM judge
            prompt = f"""Rate the following Hindi translation on these 3 dimensions (1-5 scale):

English Source: {reference}

Hindi Translation: {translation}

Provide ratings in JSON format:
{{
  "narrative_flow": <1-5>,
  "cultural_appropriateness": <1-5>,
  "meaning_preservation": <1-5>
}}

Only output the JSON object, no other text."""

            try:
                response = self._call_llm(prompt)
                rating = json.loads(response)
                scores['narrative_flow'].append(rating.get('narrative_flow', 3))
                scores['cultural_appropriateness'].append(rating.get('cultural_appropriateness', 3))
                scores['meaning_preservation'].append(rating.get('meaning_preservation', 3))
            except Exception as e:
                logger.warning(f"LLM judge error: {e}, skipping sample")
                num_excluded += 1

        # Calculate summaries
        def make_summary(vals):
            return ScoreSummary(
                mean=sum(vals) / len(vals) if vals else 0.0,
                min=min(vals) if vals else 0.0,
                max=max(vals) if vals else 0.0,
            )

        return JudgeResult(
            narrative_flow=make_summary(scores['narrative_flow']),
            cultural_appropriateness=make_summary(scores['cultural_appropriateness']),
            meaning_preservation=make_summary(scores['meaning_preservation']),
            num_samples=len(scores['narrative_flow']) + num_excluded,
            num_excluded=num_excluded,
        )

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM API with the given prompt."""
        import openai
        openai.api_key = self.api_key
        response = openai.ChatCompletion.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        return response.choices[0].message.content

    def _mock_evaluate(self, translations: List[str], references: List[str]) -> JudgeResult:
        """Provide deterministic mock scores for testing."""
        scores = {
            'narrative_flow': [],
            'cultural_appropriateness': [],
            'meaning_preservation': [],
        }

        num_excluded = 0

        for translation, reference in zip(translations, references):
            if not translation or not translation.strip() or not reference or not reference.strip():
                num_excluded += 1
                continue

            # Deterministic mock scores based on text length
            base_score = min(5, 2 + len(translation) // 50)
            scores['narrative_flow'].append(base_score)
            scores['cultural_appropriateness'].append(base_score - 1 if base_score > 1 else 1)
            scores['meaning_preservation'].append(base_score)

        # Calculate summaries
        def make_summary(vals):
            return ScoreSummary(
                mean=sum(vals) / len(vals) if vals else 0.0,
                min=min(vals) if vals else 0.0,
                max=max(vals) if vals else 0.0,
            )

        return JudgeResult(
            narrative_flow=make_summary(scores['narrative_flow']),
            cultural_appropriateness=make_summary(scores['cultural_appropriateness']),
            meaning_preservation=make_summary(scores['meaning_preservation']),
            num_samples=len(scores['narrative_flow']) + num_excluded,
            num_excluded=num_excluded,
        )


class EvaluationReporter:
    """Generates and saves evaluation reports."""

    @staticmethod
    def generate_report(
        rouge_result: Optional[ROUGEResult] = None,
        translation_result: Optional[TranslationResult] = None,
        judge_result: Optional[JudgeResult] = None,
        output_path: str = "evaluation_report.json",
    ) -> dict:
        """Generate a combined evaluation report and save to JSON.

        Args:
            rouge_result: Summarization evaluation results.
            translation_result: Translation evaluation results.
            judge_result: LLM judge evaluation results.
            output_path: Path to save the report JSON.

        Returns:
            Dictionary representation of the report.
        """
        report = {}

        if rouge_result:
            report['summarization'] = {
                'rouge1_f1': rouge_result.rouge1_f1,
                'rouge2_f1': rouge_result.rouge2_f1,
                'rougeL_f1': rouge_result.rougeL_f1,
                'num_samples': rouge_result.num_samples,
                'num_excluded': rouge_result.num_excluded,
            }

        if translation_result:
            report['translation'] = {
                'bleu_score': translation_result.bleu_score,
                'chrf_score': translation_result.chrf_score,
                'num_samples': translation_result.num_samples,
                'num_excluded': translation_result.num_excluded,
            }

        if judge_result:
            report['judge_evaluation'] = {
                'narrative_flow': {
                    'mean': judge_result.narrative_flow.mean,
                    'min': judge_result.narrative_flow.min,
                    'max': judge_result.narrative_flow.max,
                },
                'cultural_appropriateness': {
                    'mean': judge_result.cultural_appropriateness.mean,
                    'min': judge_result.cultural_appropriateness.min,
                    'max': judge_result.cultural_appropriateness.max,
                },
                'meaning_preservation': {
                    'mean': judge_result.meaning_preservation.mean,
                    'min': judge_result.meaning_preservation.min,
                    'max': judge_result.meaning_preservation.max,
                },
                'num_samples': judge_result.num_samples,
                'num_excluded': judge_result.num_excluded,
            }

        # Save to JSON
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        logger.info(f"Evaluation report saved to {output_path}")
        return report
