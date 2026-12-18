import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.config.constants import MODELS_DIR

logger = logging.getLogger(__name__)


class CheckpointService:
    """
    Interface for persisting and restoring the weights of the trained and
    unlearned classifiers in the models folder, which is excluded from version
    control and from delivery, together with the number of optimisation steps
    that produced them, so that the evaluation and the figure are regenerated
    without repeating the training.

    Attributes:
        checkpoints_dir (Path): Models folder holding the checkpoints.

    Methods:
        path(name: str) -> Path:
            Returns the location of a checkpoint.

        save(name: str, state: Dict[str, torch.Tensor], metadata: Dict[str, Any]) -> Path:
            Writes the weights and their metadata and returns the checkpoint location.

        load(name: str) -> Optional[Dict[str, Any]]:
            Returns the stored weights and metadata, or nothing when the checkpoint is absent.
    """

    def __init__(self, checkpoints_dir: Optional[Path] = None) -> None:
        resolved_dir = checkpoints_dir or MODELS_DIR
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir: Path = resolved_dir
        logger.info("Checkpoint service initialization completed.")

    def path(self, name: str) -> Path:
        return self.checkpoints_dir / name

    def save(self, name: str, state: Dict[str, torch.Tensor], metadata: Dict[str, Any]) -> Path:
        path = self.path(name)
        logger.debug(f"Starting persistence of the network weights. File: {name}.")
        torch.save({"state": state, "metadata": metadata}, path)
        logger.debug(f"Network weights successfully persisted. File: {name}.")
        return path

    def load(self, name: str) -> Optional[Dict[str, Any]]:
        path = self.path(name)
        if not path.is_file():
            return None
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError) as e:
            logger.error(f"Checkpoint loading failed: {e}")
            raise RuntimeError(f"The checkpoint {name} could not be restored.") from e
        logger.debug(f"Network weights successfully restored. File: {name}.")
        return checkpoint
