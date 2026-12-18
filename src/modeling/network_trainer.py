import logging
from typing import Callable, Optional

import torch
from torch import nn

from src.config.study_config import TrainingConfig

logger = logging.getLogger(__name__)

StopRule = Callable[[nn.Module], bool]

_DESCENT: float = 1.0
_ASCENT: float = -1.0


class NetworkTrainer:
    """
    Interface for optimising a classifier with mini-batch Adam in the descent
    or ascent direction of the cross-entropy, with an optional stopping rule
    evaluated before the first step and then every fixed number of steps, and a
    count of the optimisation steps, under deterministic algorithms and a fixed
    number of threads, so that training, retraining, and approximate
    unlearning share one optimiser and one cost measure, no method overshoots
    its target by a whole epoch, and every run is reproduced exactly.

    Attributes:
        config (TrainingConfig): Batch size, threading, and inference batching.
        stop_check_steps (int): Number of optimisation steps between two evaluations of the stopping rule.

    Methods:
        _optimise(network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, learning_rate: float, max_epochs: int, seed: int, direction: float, stop: Optional[StopRule]) -> int:
            Runs the optimisation and returns the number of optimisation steps.

        descend(network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, learning_rate: float, max_epochs: int, seed: int, stop: Optional[StopRule] = None) -> int:
            Minimises the cross-entropy and returns the number of steps.

        ascend(network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, learning_rate: float, max_epochs: int, seed: int, stop: Optional[StopRule] = None) -> int:
            Maximises the cross-entropy and returns the number of steps.

        logits(network: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
            Returns the logits of a network in inference chunks.

        accuracy(network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor) -> float:
            Returns the classification accuracy of a network.
    """

    def __init__(self, config: TrainingConfig, stop_check_steps: int) -> None:
        if stop_check_steps < 1:
            raise ValueError("The stopping rule must be checked at least once every step.")
        torch.set_num_threads(config.threads)
        torch.use_deterministic_algorithms(True)
        self.config: TrainingConfig = config
        self.stop_check_steps: int = stop_check_steps
        logger.info(f"Network trainer initialization completed. Threads: {config.threads}. Stop check steps: {stop_check_steps}.")

    def _optimise(
        self, network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, learning_rate: float, max_epochs: int, seed: int, direction: float, stop: Optional[StopRule],
    ) -> int:
        if len(inputs) == 0:
            raise ValueError("The optimisation requires at least one sample.")
        generator = torch.Generator().manual_seed(seed)
        optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate)
        loss_function = nn.CrossEntropyLoss()
        steps = 0
        stopped = stop is not None and stop(network)
        for _ in range(max_epochs):
            if stopped:
                break
            network.train()
            order = torch.randperm(len(inputs), generator=generator)
            for begin in range(0, len(inputs), self.config.batch_size):
                batch = order[begin:begin + self.config.batch_size]
                optimiser.zero_grad()
                loss = direction * loss_function(network(inputs[batch]), labels[batch])
                loss.backward()
                optimiser.step()
                steps += 1
                if stop is not None and steps % self.stop_check_steps == 0 and stop(network):
                    stopped = True
                    break
        network.eval()
        return steps

    def descend(self, network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, learning_rate: float, max_epochs: int, seed: int, stop: Optional[StopRule] = None) -> int:
        return self._optimise(network, inputs, labels, learning_rate, max_epochs, seed, _DESCENT, stop)

    def ascend(self, network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, learning_rate: float, max_epochs: int, seed: int, stop: Optional[StopRule] = None) -> int:
        return self._optimise(network, inputs, labels, learning_rate, max_epochs, seed, _ASCENT, stop)

    def logits(self, network: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        network.eval()
        with torch.no_grad():
            return torch.cat([network(inputs[begin:begin + self.config.inference_chunk]) for begin in range(0, len(inputs), self.config.inference_chunk)])

    def accuracy(self, network: nn.Module, inputs: torch.Tensor, labels: torch.Tensor) -> float:
        return float((self.logits(network, inputs).argmax(dim=1) == labels).float().mean())
