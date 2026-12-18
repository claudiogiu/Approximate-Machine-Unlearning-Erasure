from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FashionDataset:
    """
    Interface for the decoded Fashion-MNIST images and labels, flattened and
    normalised to the unit interval, so that every component reads the same
    arrays regardless of the archive format.

    Attributes:
        train_inputs (np.ndarray): Training images as rows of normalised pixel intensities.
        train_labels (np.ndarray): Class of every training image.
        test_inputs (np.ndarray): Test images as rows of normalised pixel intensities.
        test_labels (np.ndarray): Class of every test image.

    Methods:
        None.
    """

    train_inputs: np.ndarray
    train_labels: np.ndarray
    test_inputs: np.ndarray
    test_labels: np.ndarray


@dataclass(frozen=True)
class Partition:
    """
    Interface for one deletion request on the training subset of one
    independent run: the training data, and the indices of the forget and
    retain sets, so that every method
    receives exactly the same request.

    Attributes:
        run (int): Index of the independent run.
        seed (int): Seed of the run, derived from the declared seed of the study.
        inputs (np.ndarray): Training inputs of the subset.
        labels (np.ndarray): Training labels of the subset.
        forget_indices (np.ndarray): Positions of the samples to be forgotten.
        retain_indices (np.ndarray): Positions of the samples to be kept.

    Methods:
        None.
    """

    run: int
    seed: int
    inputs: np.ndarray
    labels: np.ndarray
    forget_indices: np.ndarray
    retain_indices: np.ndarray
