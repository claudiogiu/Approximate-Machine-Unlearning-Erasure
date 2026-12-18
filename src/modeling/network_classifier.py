import torch
from torch import nn

from src.modeling.network_trainer import NetworkTrainer


class NetworkClassifier:
    """
    Interface for a trained network exposed through the classifier port as
    class probabilities computed in inference chunks, so that every model of
    the study is evaluated through the same entry point.

    Attributes:
        network (nn.Module): Trained network.
        trainer (NetworkTrainer): Provider of chunked inference.

    Methods:
        probabilities(inputs: torch.Tensor) -> torch.Tensor:
            Returns the class probabilities of every input.
    """

    def __init__(self, network: nn.Module, trainer: NetworkTrainer) -> None:
        self.network: nn.Module = network
        self.trainer: NetworkTrainer = trainer

    def probabilities(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.trainer.logits(self.network, inputs), dim=1)
