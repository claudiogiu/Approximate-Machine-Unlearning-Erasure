import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.config.constants import FIGURES_DIR
from src.domain.entities import MetricField, UnlearningMethod
from src.evaluation.result_entities import StudyOutcome
from src.evaluation.result_selector import ResultSelector
from src.plotting.figure_style import FigureStyle

logger = logging.getLogger(__name__)

_FIGURE_SIZE: Tuple[float, float] = (10.6, 8.4)
_PERCENT: float = 100.0
_GROUP_SPACING: float = 1.5
_BOX_WIDTH: float = 0.18
_BOX_SPACING: float = 0.24
_GROUP_MARGIN: float = 0.6
_FLIER_SIZE: float = 3.0
_AXIS_LABEL_SIZE: float = 16.0
_LEGEND_SIZE: float = 15.0
_EDGE_WIDTH: float = 0.9
_MEDIAN_WIDTH: float = 1.2
_BOOTSTRAP_SAMPLES: int = 5000
_CONFIDENCE_BOUNDS: Tuple[float, float] = (2.5, 97.5)
_QUARTILES: Tuple[float, float] = (25.0, 75.0)
_LAYOUT: Tuple[float, float, float, float] = (0.10, 0.08, 0.975, 0.92)


class QualityPlot:
    """
    Interface for the quality figure of the study: for every tested metric on
    the horizontal axis, the distributions over the independent runs of the
    difference between each plotted method and the retrained model of the
    same run are drawn as adjacent notched box plots, so that a method that
    truly forgets is centred on zero and every systematic deviation is
    visible together with the uncertainty of its median.

    Attributes:
        style (FigureStyle): Visual identity of the figures.
        figures_dir (Path): Folder receiving the figure.

    Methods:
        _median_interval(values: np.ndarray, generator: np.random.Generator) -> Tuple[float, float]:
            Returns the bootstrap confidence interval of the median, bounded by the quartiles, used as notch.

        build(outcome: StudyOutcome) -> Path:
            Renders the figure and returns its location.
    """

    def __init__(self, style: FigureStyle, figures_dir: Optional[Path] = None) -> None:
        self.style: FigureStyle = style
        self.figures_dir: Path = figures_dir or FIGURES_DIR
        logger.info("Quality plot initialization completed.")

    def _median_interval(self, values: np.ndarray, generator: np.random.Generator) -> Tuple[float, float]:
        resamples = generator.choice(values, size=(_BOOTSTRAP_SAMPLES, len(values)), replace=True)
        low, high = np.percentile(np.median(resamples, axis=1), _CONFIDENCE_BOUNDS)
        first, third = np.percentile(values, _QUARTILES)
        return float(max(low, first)), float(min(high, third))

    def build(self, outcome: StudyOutcome) -> Path:
        logger.info("Starting rendering of the quality figure.")
        config = self.style.config
        style = config.style
        selector = ResultSelector(outcome.metrics)
        methods = [UnlearningMethod(name) for name in style.plotted_methods]
        metrics = [MetricField(name) for name in config.evaluation.tested_metrics]
        edge = style.text_primary
        generator = np.random.default_rng(config.seed)
        figure, axes = plt.subplots(figsize=_FIGURE_SIZE)
        self.style.chart_axes(axes)
        axes.grid(axis="x", visible=False)
        centres = np.arange(len(metrics)) * _GROUP_SPACING
        offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * _BOX_SPACING
        for centre, field in zip(centres, metrics, strict=True):
            for offset, method in zip(offsets, methods, strict=True):
                differences = _PERCENT * selector.differences(method, field)
                axes.boxplot(
                    differences, positions=[centre + offset], widths=_BOX_WIDTH,
                    notch=True, conf_intervals=[self._median_interval(differences, generator)], patch_artist=True,
                    boxprops={"facecolor": self.style.color(method), "edgecolor": edge, "linewidth": _EDGE_WIDTH},
                    medianprops={"color": edge, "linewidth": _MEDIAN_WIDTH},
                    whiskerprops={"color": edge, "linewidth": _EDGE_WIDTH},
                    capprops={"color": edge, "linewidth": _EDGE_WIDTH},
                    flierprops={"marker": "o", "markersize": _FLIER_SIZE, "markerfacecolor": edge, "markeredgecolor": edge},
                    zorder=2,
                )
        axes.set_xticks(centres, style.metric_labels, fontsize=_AXIS_LABEL_SIZE, color=style.text_primary)
        axes.set_xlim(centres[0] - _GROUP_MARGIN, centres[-1] + _GROUP_MARGIN)
        axes.set_ylabel(config.report.quality_axis_label, fontsize=_AXIS_LABEL_SIZE, color=style.text_primary)
        handles = [Patch(facecolor=self.style.color(method), edgecolor=edge, linewidth=_EDGE_WIDTH, label=self.style.label(method)) for method in methods]
        axes.legend(handles=handles, loc="upper left", ncol=1, frameon=True, edgecolor=style.frame, fontsize=_LEGEND_SIZE, labelcolor=style.text_primary)
        figure.subplots_adjust(left=_LAYOUT[0], bottom=_LAYOUT[1], right=_LAYOUT[2], top=_LAYOUT[3])
        self.style.title_block(figure, axes, config.report.quality_title)
        path = self.style.save(figure, self.figures_dir / config.report.quality_name)
        logger.info(f"Quality figure successfully rendered. File: {path.name}.")
        return path
