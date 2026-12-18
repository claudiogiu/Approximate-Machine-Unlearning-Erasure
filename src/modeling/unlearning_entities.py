from dataclasses import dataclass
from typing import Dict

import torch

from src.features.partition_entities import Partition
from src.modeling.network_classifier import NetworkClassifier


@dataclass(frozen=True)
class UnlearningContext:
    """
    Interface for everything an unlearning method may use to serve one
    deletion request: the request itself as tensors, the weights of the
    original model, and the accuracy target
    of the stopping rule, so that every method receives the same information.

    Attributes:
        partition (Partition): Deletion request on the training subset of a seed.
        inputs (torch.Tensor): Training inputs of the subset.
        labels (torch.Tensor): Training labels of the subset.
        forget_indices (torch.Tensor): Positions of the samples to be forgotten.
        retain_indices (torch.Tensor): Positions of the samples to be kept.
        original_state (Dict[str, torch.Tensor]): Weights of the model trained on the whole subset.
        stop_accuracy (float): Forget accuracy at which the approximate methods stop, set to the test accuracy of the original model.
        name_prefix (str): Prefix of the checkpoint names of the request.

    Methods:
        None.
    """

    partition: Partition
    inputs: torch.Tensor
    labels: torch.Tensor
    forget_indices: torch.Tensor
    retain_indices: torch.Tensor
    original_state: Dict[str, torch.Tensor]
    stop_accuracy: float
    name_prefix: str


@dataclass(frozen=True)
class UnlearningOutcome:
    """
    Interface for the result of serving one deletion request: the classifier
    after the removal and the number of optimisation steps of the removal.

    Attributes:
        classifier (NetworkClassifier): Model after the removal.
        steps (int): Number of optimisation steps of the removal.

    Methods:
        None.
    """

    classifier: NetworkClassifier
    steps: int
