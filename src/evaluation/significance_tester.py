import logging
from typing import List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

from src.config.study_config import StudyConfig
from src.domain.entities import MetricField, UnlearningMethod
from src.evaluation.result_selector import ResultSelector

logger = logging.getLogger(__name__)

_PERCENT: float = 100.0


class SignificanceTester:
    """
    Interface for testing, for every compared method and tested metric,
    whether the paired differences from the retrained model of the same run
    are centred on zero, through a two-sided Wilcoxon signed-rank test with
    Holm correction over the whole family of tests, so that a deviation from
    exact retraining is claimed only when it is unlikely to arise by chance
    and the independent retraining serves as a negative control.

    Attributes:
        config (StudyConfig): Configuration of the study, including the compared methods and the tested metrics.
        selector (ResultSelector): Provider of the paired differences from retraining.

    Methods:
        _holm(p_values: Sequence[float]) -> np.ndarray:
            Returns the Holm-adjusted p-values of a family of tests.

        test() -> None:
            Runs the family of tests and logs the median difference and the adjusted p-value of each.
    """

    def __init__(self, config: StudyConfig, selector: ResultSelector) -> None:
        if not config.evaluation.tested_metrics:
            raise ValueError("The significance analysis requires at least one tested metric.")
        self.config: StudyConfig = config
        self.selector: ResultSelector = selector
        logger.info("Significance tester initialization completed.")

    def _holm(self, p_values: Sequence[float]) -> np.ndarray:
        values = np.asarray(p_values, dtype=float)
        order = np.argsort(values)
        scaled = (len(values) - np.arange(len(values))) * values[order]
        adjusted = np.empty_like(values)
        adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
        return adjusted

    def test(self) -> None:
        logger.info("Starting the paired significance tests against retraining.")
        tests: List[Tuple[str, str, float, float]] = []
        for method_name in self.config.unlearning.compared_methods:
            for metric_name in self.config.evaluation.tested_metrics:
                differences = self.selector.differences(UnlearningMethod(method_name), MetricField(metric_name))
                tests.append((method_name, metric_name, float(np.median(differences)), float(wilcoxon(differences, alternative="two-sided").pvalue)))
        adjusted = self._holm([p_value for _, _, _, p_value in tests])
        level = self.config.evaluation.significance_level
        for (method_name, metric_name, median, _), p_value in zip(tests, adjusted, strict=True):
            logger.info(
                f"Paired test against retraining. "
                f"Method: {method_name}. "
                f"Metric: {metric_name}. "
                f"Median difference: {_PERCENT * median:+.2f} percentage points. "
                f"Adjusted p-value: {p_value:.2e}. "
                f"Significant: {p_value < level}. "
            )
        logger.info(f"Paired significance tests successfully completed. Tests: {len(tests)}. Significant: {int(np.sum(adjusted < level))}.")
