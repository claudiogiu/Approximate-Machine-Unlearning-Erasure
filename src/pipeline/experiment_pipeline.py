import logging
from functools import partial
from typing import Any, Dict, List

import numpy as np
import torch
from torch import nn

from src.config.study_config import StudyConfig
from src.domain.entities import MetricField, UnlearningMethod
from src.evaluation.result_entities import StudyOutcome
from src.evaluation.unlearning_evaluator import UnlearningEvaluator
from src.features.partition_builder import PartitionBuilder
from src.features.partition_entities import FashionDataset, Partition
from src.ingestion.dataset_collector import DatasetCollector
from src.modeling.network_builder import NetworkBuilder
from src.modeling.network_store import NetworkStore
from src.modeling.network_trainer import NetworkTrainer
from src.modeling.registry import REGISTERED_UNLEARNERS
from src.modeling.unlearner_factory import UnlearnerFactory
from src.modeling.unlearning_entities import UnlearningContext, UnlearningOutcome

logger = logging.getLogger(__name__)


class ExperimentPipeline:
    """
    Interface for executing the unlearning experiment over independent runs:
    collection of the open data, training of the original model of every run,
    service of the same deletion request by exact retraining and by every
    compared method, and evaluation of every resulting model, so that the
    significance tests and the report receive
    complete and reproducible distributions of the deviations from retraining.

    Attributes:
        config (StudyConfig): Configuration of the study.
        trainer (NetworkTrainer): Optimiser shared by every method.
        store (NetworkStore): Checkpointed provider of networks.

    Methods:
        _context(partition: Partition, original: nn.Module, stop_accuracy: float) -> UnlearningContext:
            Returns the tensors and states of a deletion request.

        _row(partition: Partition, method: UnlearningMethod, metrics: Dict[str, float], outcome: UnlearningOutcome, reference: UnlearningOutcome) -> Dict[str, Any]:
            Returns the metrics of one model, with the optimisation steps relative to the retraining of the same run.

        _original(partition: Partition) -> nn.Module:
            Returns the original model of a run.

        _log_costs(rows: List[Dict[str, Any]]) -> None:
            Logs the median optimisation steps of every compared method relative to retraining.

        run() -> StudyOutcome:
            Executes the experiment and returns its outcome.
    """

    def __init__(self, config: StudyConfig) -> None:
        self.config: StudyConfig = config
        self.trainer: NetworkTrainer = NetworkTrainer(config.training, config.unlearning.stop_check_steps)
        self.store: NetworkStore = NetworkStore(config.training, NetworkBuilder(config.network, config.dataset))
        logger.info(f"Experiment pipeline initialization completed. Registered unlearners: {len(REGISTERED_UNLEARNERS)}.")

    def _context(self, partition: Partition, original: nn.Module, stop_accuracy: float) -> UnlearningContext:
        return UnlearningContext(
            partition=partition,
            inputs=torch.from_numpy(partition.inputs),
            labels=torch.from_numpy(partition.labels),
            forget_indices=torch.from_numpy(partition.forget_indices),
            retain_indices=torch.from_numpy(partition.retain_indices),
            original_state=original.state_dict(),
            stop_accuracy=stop_accuracy,
            name_prefix=f"run{partition.run:02d}_request{len(partition.forget_indices)}",
        )

    def _row(self, partition: Partition, method: UnlearningMethod, metrics: Dict[str, float], outcome: UnlearningOutcome, reference: UnlearningOutcome) -> Dict[str, Any]:
        return {
            MetricField.RUN.value: partition.run,
            MetricField.METHOD.value: method.value,
            **metrics,
            MetricField.RELATIVE_STEPS.value: outcome.steps / reference.steps,
        }

    def _original(self, partition: Partition) -> nn.Module:
        training = self.config.training
        optimise = partial(
            self.trainer.descend,
            inputs=torch.from_numpy(partition.inputs),
            labels=torch.from_numpy(partition.labels),
            learning_rate=training.learning_rate,
            max_epochs=training.epochs,
            seed=partition.seed,
        )
        network, _ = self.store.obtain(f"run{partition.run:02d}_original", partition.seed, optimise)
        return network

    def _log_costs(self, rows: List[Dict[str, Any]]) -> None:
        for method_name in self.config.unlearning.compared_methods:
            relative_steps = [float(row[MetricField.RELATIVE_STEPS.value]) for row in rows if row[MetricField.METHOD.value] == method_name]
            logger.info(f"Optimisation cost relative to retraining. Method: {method_name}. Median relative steps: {np.median(relative_steps):.3f}.")

    def run(self) -> StudyOutcome:
        logger.info("Starting the unlearning experiment.")
        config = self.config
        dataset: FashionDataset = DatasetCollector(config.source, config.dataset).collect()
        evaluator = UnlearningEvaluator(config.evaluation, torch.from_numpy(dataset.test_inputs), torch.from_numpy(dataset.test_labels))
        partitions = PartitionBuilder(config.dataset)
        forget_size = round(config.unlearning.forget_fraction * config.dataset.training_size)
        methods = [UnlearningMethod(name) for name in config.unlearning.compared_methods]
        rows: List[Dict[str, Any]] = []
        for run in range(config.runs):
            partition = partitions.build(dataset, run, config.seed + run, forget_size)
            original = self._original(partition)
            original_test = self.trainer.accuracy(original, evaluator.test_inputs, evaluator.test_labels)
            context = self._context(partition, original, original_test)
            retrain = UnlearnerFactory.create(UnlearningMethod.RETRAIN, config, self.trainer, self.store).unlearn(context)
            outcomes: Dict[UnlearningMethod, UnlearningOutcome] = {UnlearningMethod.RETRAIN: retrain}
            for method in methods:
                outcomes[method] = UnlearnerFactory.create(method, config, self.trainer, self.store).unlearn(context)
            for method, outcome in outcomes.items():
                metrics = evaluator.evaluate(outcome.classifier, partition, context.inputs, context.labels)
                rows.append(self._row(partition, method, metrics, outcome, retrain))
            logger.info(f"Independent run successfully completed. Run: {run + 1} of {config.runs}. Original test accuracy: {original_test:.4f}.")
        self._log_costs(rows)
        logger.info(f"Unlearning experiment successfully completed. Evaluated models: {len(rows)}.")
        return StudyOutcome(metrics=tuple(rows))
