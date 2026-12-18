import logging
from typing import Optional

from src.config.study_config import StudyConfig, StudyConfigLoader
from src.evaluation.result_entities import StudyOutcome
from src.evaluation.result_selector import ResultSelector
from src.evaluation.significance_tester import SignificanceTester
from src.pipeline.experiment_pipeline import ExperimentPipeline
from src.pipeline.report_pipeline import ReportPipeline

logger = logging.getLogger(__name__)


class StudyOrchestrator:
    """
    Interface for executing the study end to end: collection of the open
    data, unlearning experiment with reuse of the stored network weights,
    evaluation, paired significance tests computed in memory and reported in
    the log, and rendering of the figure.

    Attributes:
        config (StudyConfig): Configuration of the study.

    Methods:
        run() -> StudyOutcome:
            Executes the experiment and the report and returns the outcome.
    """

    def __init__(self, config: Optional[StudyConfig] = None) -> None:
        self.config: StudyConfig = config or StudyConfigLoader().load()
        logger.info("Study orchestrator initialization completed.")

    def run(self) -> StudyOutcome:
        logger.info("Starting the study execution.")
        outcome = ExperimentPipeline(self.config).run()
        SignificanceTester(self.config, ResultSelector(outcome.metrics)).test()
        ReportPipeline(self.config).run(outcome)
        logger.info("Study execution successfully completed.")
        return outcome
