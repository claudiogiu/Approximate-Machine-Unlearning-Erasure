import logging
from typing import Dict

import numpy as np
import torch

from src.config.study_config import EvaluationConfig
from src.domain.entities import MetricField
from src.domain.ports import Classifier
from src.features.partition_entities import Partition

logger = logging.getLogger(__name__)

_PROBABILITY_FLOOR: float = 1e-12


class UnlearningEvaluator:
    """
    Interface for the multi-criteria assessment of a model after a deletion
    request: accuracy on the forget and test sets, and the efficacy
    of a loss-threshold membership inference attack, defined as the share of
    forget samples that the attack classifies as never seen, so that every
    method is compared with the retrained reference on the same criteria.

    Attributes:
        config (EvaluationConfig): Size of the reference samples of the attack.
        test_inputs (torch.Tensor): Inputs of the test set.
        test_labels (torch.Tensor): Labels of the test set.

    Methods:
        _losses(classifier: Classifier[torch.Tensor], inputs: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
            Returns the per-sample cross-entropy of a classifier.

        _accuracy(classifier: Classifier[torch.Tensor], inputs: torch.Tensor, labels: torch.Tensor) -> float:
            Returns the classification accuracy of a classifier.

        _threshold(member_losses: np.ndarray, non_member_losses: np.ndarray) -> float:
            Returns the loss threshold that best separates members from non-members in balanced accuracy.

        evaluate(classifier: Classifier[torch.Tensor], partition: Partition, inputs: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
            Returns the accuracies and the membership inference efficacy of a classifier.
    """

    def __init__(self, config: EvaluationConfig, test_inputs: torch.Tensor, test_labels: torch.Tensor) -> None:
        self.config: EvaluationConfig = config
        self.test_inputs: torch.Tensor = test_inputs
        self.test_labels: torch.Tensor = test_labels
        logger.info(f"Unlearning evaluator initialization completed. Test samples: {len(test_labels)}.")

    def _losses(self, classifier: Classifier[torch.Tensor], inputs: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
        probabilities = classifier.probabilities(inputs)
        return -np.log(np.maximum(probabilities[torch.arange(len(labels)), labels].numpy(), _PROBABILITY_FLOOR))

    def _accuracy(self, classifier: Classifier[torch.Tensor], inputs: torch.Tensor, labels: torch.Tensor) -> float:
        return float((classifier.probabilities(inputs).argmax(dim=1) == labels).float().mean())

    def _threshold(self, member_losses: np.ndarray, non_member_losses: np.ndarray) -> float:
        candidates = np.sort(np.concatenate([member_losses, non_member_losses]))
        member_rate = np.searchsorted(np.sort(member_losses), candidates, side="right") / len(member_losses)
        non_member_rate = 1.0 - np.searchsorted(np.sort(non_member_losses), candidates, side="right") / len(non_member_losses)
        return float(candidates[int(np.argmax(member_rate + non_member_rate))])

    def evaluate(self, classifier: Classifier[torch.Tensor], partition: Partition, inputs: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
        generator = np.random.default_rng(partition.seed)
        reference_size = min(self.config.membership_reference_size, len(partition.retain_indices), len(self.test_labels))
        member_positions = torch.from_numpy(generator.choice(partition.retain_indices, size=reference_size, replace=False))
        non_member_positions = torch.from_numpy(generator.choice(len(self.test_labels), size=reference_size, replace=False))
        forget_positions = torch.from_numpy(partition.forget_indices)
        threshold = self._threshold(
            self._losses(classifier, inputs[member_positions], labels[member_positions]),
            self._losses(classifier, self.test_inputs[non_member_positions], self.test_labels[non_member_positions]),
        )
        forget_losses = self._losses(classifier, inputs[forget_positions], labels[forget_positions])
        return {
            MetricField.FORGET_ACCURACY.value: self._accuracy(classifier, inputs[forget_positions], labels[forget_positions]),
            MetricField.TEST_ACCURACY.value: self._accuracy(classifier, self.test_inputs, self.test_labels),
            MetricField.MIA_EFFICACY.value: float(np.mean(forget_losses > threshold)),
        }
