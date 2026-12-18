import logging

import numpy as np

from src.config.study_config import DatasetConfig
from src.features.partition_entities import FashionDataset, Partition

logger = logging.getLogger(__name__)


class PartitionBuilder:
    """
    Interface for drawing, for every independent run, a training subset and,
    for every request size, a uniformly random forget
    set, so that the deletion requests are reproducible from the declared
    seed and identical across methods.

    Attributes:
        dataset_config (DatasetConfig): Size of the training subset.

    Methods:
        build(dataset: FashionDataset, run: int, seed: int, forget_size: int) -> Partition:
            Returns the deletion request of a run for the supplied number of samples.
    """

    def __init__(self, dataset_config: DatasetConfig) -> None:
        if dataset_config.training_size < 2:
            raise ValueError("The training subset must contain at least two samples.")
        self.dataset_config: DatasetConfig = dataset_config
        logger.info("Partition builder initialization completed.")

    def build(self, dataset: FashionDataset, run: int, seed: int, forget_size: int) -> Partition:
        size = self.dataset_config.training_size
        if size > len(dataset.train_labels):
            raise ValueError("The training subset cannot exceed the training split of the dataset.")
        if not 0 < forget_size < size:
            raise ValueError("A deletion request must remove at least one and fewer than all training samples.")
        subset_generator = np.random.default_rng(seed)
        subset = np.sort(subset_generator.choice(len(dataset.train_labels), size=size, replace=False))
        forget_indices = np.sort(np.random.default_rng([seed, forget_size]).choice(size, size=forget_size, replace=False))
        retain_indices = np.setdiff1d(np.arange(size), forget_indices)
        logger.debug(f"Deletion request successfully drawn. Run: {run}. Forget samples: {forget_size}. Retain samples: {len(retain_indices)}.")
        return Partition(
            run=run,
            seed=seed,
            inputs=dataset.train_inputs[subset],
            labels=dataset.train_labels[subset],
            forget_indices=forget_indices,
            retain_indices=retain_indices,
        )
