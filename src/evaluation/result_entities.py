from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class StudyOutcome:
    """
    Interface for everything the report needs from the experiment: the
    metrics of every model in every independent run, so that
    rendering never repeats a computation.

    Attributes:
        metrics (Tuple[Dict[str, Any], ...]): One row of metrics per model and run.

    Methods:
        None.
    """

    metrics: Tuple[Dict[str, Any], ...]
