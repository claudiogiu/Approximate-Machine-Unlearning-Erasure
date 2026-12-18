import logging
from typing import List

import torch
from torch import nn

from src.config.study_config import DatasetConfig, NetworkConfig

logger = logging.getLogger(__name__)


class NetworkBuilder:
    """
    Interface for instantiating the fully connected classifier of the study
    with seeded initial weights, so that every training run of a seed starts
    from the same parameters.

    Attributes:
        network_config (NetworkConfig): Widths of the hidden layers.
        dataset_config (DatasetConfig): Input geometry and number of classes.

    Methods:
        build(seed: int) -> nn.Sequential:
            Returns a freshly initialised classifier.
    """

    def __init__(self, network_config: NetworkConfig, dataset_config: DatasetConfig) -> None:
        if not network_config.hidden_features:
            raise ValueError("The classifier requires at least one hidden layer.")
        self.network_config: NetworkConfig = network_config
        self.dataset_config: DatasetConfig = dataset_config
        logger.info(f"Network builder initialization completed. Hidden features: {network_config.hidden_features}.")

    def build(self, seed: int) -> nn.Sequential:
        torch.manual_seed(seed)
        widths = [self.dataset_config.image_side ** 2, *self.network_config.hidden_features]
        layers: List[nn.Module] = []
        for inputs, outputs in zip(widths[:-1], widths[1:], strict=True):
            layers.extend([nn.Linear(inputs, outputs), nn.ReLU()])
        layers.append(nn.Linear(widths[-1], self.dataset_config.classes))
        return nn.Sequential(*layers)
