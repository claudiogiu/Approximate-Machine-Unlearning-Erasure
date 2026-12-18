import logging
import tomllib
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict

from src.config.constants import CONFIG_TOML_PATH
from src.domain.entities import UnlearningMethod

logger = logging.getLogger(__name__)


class SourceConfig(BaseModel):
    """Pinned location, file names, and integrity checksums of the open Fashion-MNIST archives."""

    model_config = ConfigDict(frozen=True)

    base_url: str
    commit: str
    folder: str
    train_images: str
    train_labels: str
    test_images: str
    test_labels: str
    checksums: Dict[str, str]
    timeout_seconds: float


class DatasetConfig(BaseModel):
    """Size of the training subset, geometry of the images, number of classes, and pixel normalisation."""

    model_config = ConfigDict(frozen=True)

    training_size: int
    image_side: int
    classes: int
    pixel_scale: float


class NetworkConfig(BaseModel):
    """Widths of the hidden layers of the fully connected classifier."""

    model_config = ConfigDict(frozen=True)

    hidden_features: List[int]


class TrainingConfig(BaseModel):
    """Optimisation schedule of the classifiers, inference batching, threading, and reuse of the stored weights."""

    model_config = ConfigDict(frozen=True)

    epochs: int
    batch_size: int
    learning_rate: float
    inference_chunk: int
    threads: int
    reuse_checkpoints: bool
    checkpoint_suffix: str


class UnlearningConfig(BaseModel):
    """Share of the training set to be forgotten, frequency of the stopping checks, schedules of the approximate methods, and methods compared with retraining."""

    model_config = ConfigDict(frozen=True)

    forget_fraction: float
    stop_check_steps: int
    fine_tune_learning_rate: float
    fine_tune_max_epochs: int
    gradient_ascent_learning_rate: float
    gradient_ascent_max_epochs: int
    random_label_learning_rate: float
    random_label_max_epochs: int
    compared_methods: List[str]


class EvaluationConfig(BaseModel):
    """Size of the reference samples of the membership inference attack, and metrics and family-wise level of the paired significance tests against retraining."""

    model_config = ConfigDict(frozen=True)

    membership_reference_size: int
    tested_metrics: List[str]
    significance_level: float


class ReportConfig(BaseModel):
    """File name, title, vertical axis label, and rendering resolution of the figure."""

    model_config = ConfigDict(frozen=True)

    quality_name: str
    quality_title: str
    quality_axis_label: str
    figure_dpi: int


class FontConfig(BaseModel):
    """Pinned location and family of the open font used by the figures, downloaded so that the rendering does not depend on the system fonts."""

    model_config = ConfigDict(frozen=True)

    base_url: str
    commit: str
    family: str
    files: List[str]


class StyleConfig(BaseModel):
    """Visual parameters of the figures, kept apart so that the style can be iterated without code changes."""

    model_config = ConfigDict(frozen=True)

    surface: str
    text_primary: str
    text_secondary: str
    frame: str
    grid: str
    plotted_methods: List[str]
    method_labels: List[str]
    method_colors: List[str]
    metric_labels: List[str]


class StudyConfig(BaseModel):
    """Complete configuration of the study, grouped by topic."""

    model_config = ConfigDict(frozen=True)

    source: SourceConfig
    dataset: DatasetConfig
    network: NetworkConfig
    training: TrainingConfig
    unlearning: UnlearningConfig
    evaluation: EvaluationConfig
    report: ReportConfig
    fonts: FontConfig
    style: StyleConfig
    seed: int
    runs: int
    replica_seed_offset: int


class StudyConfigLoader:
    """
    Interface for loading and validating the parameter sections of the single
    configuration document of the project, so that every assumption of the
    study, including the stopping rules of the approximate methods, is
    declared before the experiment rather than embedded in the source.

    Attributes:
        config_path (Path): Filesystem location of the configuration TOML document.

    Methods:
        load() -> StudyConfig:
            Reads, validates, and returns the study configuration.
    """

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path: Path = config_path or CONFIG_TOML_PATH

    def load(self) -> StudyConfig:
        if not self.config_path.is_file():
            raise ValueError(f"The configuration file does not exist: {self.config_path}.")
        logger.info("Starting loading of the study configuration.")
        with self.config_path.open("rb") as f:
            raw = tomllib.load(f)
        config = StudyConfig(
            source=SourceConfig(**raw["source"]),
            dataset=DatasetConfig(**raw["dataset"]),
            network=NetworkConfig(**raw["network"]),
            training=TrainingConfig(**raw["training"]),
            unlearning=UnlearningConfig(**raw["unlearning"]),
            evaluation=EvaluationConfig(**raw["evaluation"]),
            report=ReportConfig(**raw["report"]),
            fonts=FontConfig(**raw["fonts"]),
            style=StyleConfig(**raw["style"]),
            seed=raw["study"]["seed"],
            runs=raw["study"]["runs"],
            replica_seed_offset=raw["study"]["replica_seed_offset"],
        )
        if not 0.0 < config.unlearning.forget_fraction < 1.0:
            raise ValueError("The forget fraction must lie strictly between zero and one.")
        if config.unlearning.stop_check_steps < 1:
            raise ValueError("The stopping rule must be checked at least once every step.")
        if config.replica_seed_offset < config.runs:
            raise ValueError("The seed offset of the retraining replica must exceed the number of runs, so that no replica shares the seed of another run.")
        if not len(config.style.plotted_methods) == len(config.style.method_labels) == len(config.style.method_colors):
            raise ValueError("Every method requires exactly one label and one color.")
        if not 0.0 < config.evaluation.significance_level < 1.0:
            raise ValueError("The significance level must lie strictly between zero and one.")
        if UnlearningMethod.RETRAIN.value in config.unlearning.compared_methods:
            raise ValueError("The retrained reference cannot be compared with itself.")
        if not set(config.style.plotted_methods) <= set(config.unlearning.compared_methods):
            raise ValueError("Every plotted method must be one of the compared methods.")
        if len(config.style.metric_labels) != len(config.evaluation.tested_metrics):
            raise ValueError("Every tested metric requires exactly one label.")
        if config.runs < 2:
            raise ValueError("The study requires at least two independent runs to describe a distribution.")
        logger.info(
            f"Study configuration successfully loaded. "
            f"Training size: {config.dataset.training_size}. "
            f"Forget fraction: {config.unlearning.forget_fraction:.2f}. "
            f"Replica seed offset: {config.replica_seed_offset}. "
            f"Runs: {config.runs}. "
            f"Seed: {config.seed}. "
        )
        return config
