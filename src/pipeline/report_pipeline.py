import logging
from pathlib import Path
from typing import List, Optional

from src.config.constants import FIGURES_DIR
from src.config.study_config import StudyConfig
from src.evaluation.result_entities import StudyOutcome
from src.plotting.figure_style import FigureStyle
from src.plotting.quality_plot import QualityPlot
from src.services.font_service import FontService

logger = logging.getLogger(__name__)


class ReportPipeline:
    """
    Interface for rendering the figures of the study from its outcome, so
    that the visual report can be iterated without repeating the experiment.

    Attributes:
        config (StudyConfig): Configuration of the study.
        figures_dir (Path): Folder receiving the figures.

    Methods:
        run(outcome: StudyOutcome) -> List[Path]:
            Renders the figures and returns their locations.
    """

    def __init__(self, config: StudyConfig, figures_dir: Optional[Path] = None) -> None:
        self.config: StudyConfig = config
        self.figures_dir: Path = figures_dir or FIGURES_DIR
        logger.info("Report pipeline initialization completed.")

    def run(self, outcome: StudyOutcome) -> List[Path]:
        logger.info("Starting rendering of the report figures.")
        style = FigureStyle(self.config, FontService(self.config.fonts, self.config.source).register())
        paths = [
            QualityPlot(style, self.figures_dir).build(outcome),
        ]
        logger.info(f"Report figures successfully rendered. Figures: {len(paths)}.")
        return paths
