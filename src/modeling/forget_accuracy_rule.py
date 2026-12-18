import torch
from torch import nn

from src.modeling.network_trainer import NetworkTrainer


class ForgetAccuracyRule:
    """
    Interface for the stopping rule shared by the approximate methods: stop
    as soon as the accuracy on the forget set falls to the test accuracy of
    the original model, the level a model that never saw those samples is
    expected to reach, so that no method is tuned on the retrained reference.

    Attributes:
        trainer (NetworkTrainer): Provider of the accuracy evaluation.
        inputs (torch.Tensor): Inputs of the forget set.
        labels (torch.Tensor): Labels of the forget set.
        target (float): Forget accuracy at which the optimisation stops.

    Methods:
        __call__(network: nn.Module) -> bool:
            Returns whether the network has reached the target forget accuracy.
    """

    def __init__(self, trainer: NetworkTrainer, inputs: torch.Tensor, labels: torch.Tensor, target: float) -> None:
        if not 0.0 < target <= 1.0:
            raise ValueError("The target forget accuracy must lie in the unit interval.")
        self.trainer: NetworkTrainer = trainer
        self.inputs: torch.Tensor = inputs
        self.labels: torch.Tensor = labels
        self.target: float = target

    def __call__(self, network: nn.Module) -> bool:
        return self.trainer.accuracy(network, self.inputs, self.labels) <= self.target
