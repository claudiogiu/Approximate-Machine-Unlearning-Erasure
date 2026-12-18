from typing import Any, Dict, Sequence, Tuple

import numpy as np

from src.domain.entities import MetricField, UnlearningMethod


class ResultSelector:
    """
    Interface for extracting from the recorded metrics the distribution over
    the independent runs of the paired differences between a method and the
    retrained model of the same run, so that the tests and the figure compare
    every method with the exact reference on identical requests.

    Attributes:
        rows (Tuple[Dict[str, Any], ...]): Metrics of every model and run.

    Methods:
        _by_run(method: UnlearningMethod, field: MetricField) -> Dict[int, float]:
            Returns the value of a metric keyed by run.

        differences(method: UnlearningMethod, field: MetricField) -> np.ndarray:
            Returns, run by run, the metric of a method minus the metric of the retrained model.
    """

    def __init__(self, rows: Sequence[Dict[str, Any]]) -> None:
        if not rows:
            raise ValueError("The metrics to select from are empty.")
        self.rows: Tuple[Dict[str, Any], ...] = tuple(rows)

    def _by_run(self, method: UnlearningMethod, field: MetricField) -> Dict[int, float]:
        selected = {int(row[MetricField.RUN.value]): float(row[field.value]) for row in self.rows if row[MetricField.METHOD.value] == method.value}
        if not selected:
            raise ValueError(f"No result exists for the method {method.value}.")
        return selected

    def differences(self, method: UnlearningMethod, field: MetricField) -> np.ndarray:
        by_run = self._by_run(method, field)
        reference = self._by_run(UnlearningMethod.RETRAIN, field)
        if set(by_run) != set(reference):
            raise ValueError(f"The runs of the method {method.value} do not match the runs of the retrained reference.")
        return np.asarray([by_run[run] - reference[run] for run in sorted(by_run)])
