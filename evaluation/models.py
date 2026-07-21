"""Data models for the evaluation module."""
from dataclasses import dataclass


@dataclass
class ScoreSummary:
    """Summary statistics for a set of scores.

    Attributes:
        mean: Arithmetic mean of the scores.
        min: Minimum score value.
        max: Maximum score value.
    """

    mean: float
    min: float
    max: float


@dataclass
class ROUGEResult:
    """ROUGE evaluation results for summarization.

    Attributes:
        rouge1_f1: Mean ROUGE-1 F1 score across all samples.
        rouge2_f1: Mean ROUGE-2 F1 score across all samples.
        rougeL_f1: Mean ROUGE-L F1 score across all samples.
        num_samples: Number of samples evaluated.
        num_excluded: Number of samples excluded (e.g., empty pairs).
    """

    rouge1_f1: float
    rouge2_f1: float
    rougeL_f1: float
    num_samples: int
    num_excluded: int


@dataclass
class TranslationResult:
    """Translation evaluation results (BLEU and chrF).

    Attributes:
        bleu_score: Corpus-level BLEU score.
        chrf_score: Corpus-level chrF score.
        num_samples: Number of samples evaluated.
        num_excluded: Number of samples excluded (e.g., empty pairs).
    """

    bleu_score: float
    chrf_score: float
    num_samples: int
    num_excluded: int


@dataclass
class JudgeResult:
    """LLM-as-Judge evaluation results.

    Attributes:
        narrative_flow: Score summary for narrative flow dimension (1-5 scale).
        cultural_appropriateness: Score summary for cultural appropriateness (1-5 scale).
        meaning_preservation: Score summary for meaning preservation (1-5 scale).
        num_samples: Number of samples evaluated.
        num_excluded: Number of samples excluded (e.g., unparseable responses).
    """

    narrative_flow: ScoreSummary
    cultural_appropriateness: ScoreSummary
    meaning_preservation: ScoreSummary
    num_samples: int
    num_excluded: int
