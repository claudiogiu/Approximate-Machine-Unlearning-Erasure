import copy
import logging
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn

from src.config.study_config import TrainingConfig
from src.modeling.network_builder import NetworkBuilder
from src.services.checkpoint_service import CheckpointService

logger = logging.getLogger(__name__)


class NetworkStore:
    """
    Interface for obtaining a trained or unlearned network either from its
    checkpoint or by running the supplied optimisation, persisting the result
    with its number of optimisation steps, so that repeated runs restore every
    model and report the cost of the run that produced it.

    Attributes:
        config (TrainingConfig): Checkpoint reuse policy and file suffix.
        builder (NetworkBuilder): Factory of freshly initialised networks.
        checkpoints (CheckpointService): Persistence of the weights.

    Methods:
        obtain(name: str, seed: int, optimise: Callable[[nn.Module], int], initial_state: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[nn.Module, int]:
            Returns the network and the number of optimisation steps that produced it.
    """

    def __init__(self, config: TrainingConfig, builder: NetworkBuilder, checkpoints: Optional[CheckpointService] = None) -> None:
        self.config: TrainingConfig = config
        self.builder: NetworkBuilder = builder
        self.checkpoints: CheckpointService = checkpoints or CheckpointService()
        logger.info(f"Network store initialization completed. Checkpoint reuse: {config.reuse_checkpoints}.")

    def obtain(self, name: str, seed: int, optimise: Callable[[nn.Module], int], initial_state: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[nn.Module, int]:
        file_name = f"{name}{self.config.checkpoint_suffix}"
        network = self.builder.build(seed)
        stored = self.checkpoints.load(file_name) if self.config.reuse_checkpoints else None
        if stored is not None:
            network.load_state_dict(stored["state"])
            network.eval()
            return network, int(stored["metadata"]["steps"])
        if initial_state is not None:
            network.load_state_dict(copy.deepcopy(initial_state))
        steps = optimise(network)
        self.checkpoints.save(file_name, network.state_dict(), {"steps": steps})
        logger.info(f"Network successfully produced. Model: {name}. Steps: {steps}.")
        return network, steps
