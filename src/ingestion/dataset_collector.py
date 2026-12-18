import gzip
import logging
from pathlib import Path
from typing import Optional

import numpy as np

from src.config.constants import PROCESSED_DATASET_PATH
from src.config.study_config import DatasetConfig, SourceConfig
from src.features.partition_entities import FashionDataset
from src.services.dataset_service import DatasetService

logger = logging.getLogger(__name__)

_IMAGE_HEADER_BYTES: int = 16
_LABEL_HEADER_BYTES: int = 8


class DatasetCollector:
    """
    Interface for collecting the verified Fashion-MNIST archives, decoding
    their IDX format into normalised arrays, and caching the result in the
    processed data folder, so that the decoding runs once per environment.

    Attributes:
        source_config (SourceConfig): Pinned location and file names of the archives.
        dataset_config (DatasetConfig): Geometry and normalisation of the images.
        service (DatasetService): Client of the dataset repository.
        processed_path (Path): File receiving the decoded arrays.

    Methods:
        _images(path: Path) -> np.ndarray:
            Returns the flattened and normalised images of an archive.

        _labels(path: Path) -> np.ndarray:
            Returns the labels of an archive.

        collect() -> FashionDataset:
            Returns the decoded dataset, from the processed cache when available.
    """

    def __init__(self, source_config: SourceConfig, dataset_config: DatasetConfig, service: Optional[DatasetService] = None, processed_path: Optional[Path] = None) -> None:
        resolved_path = processed_path or PROCESSED_DATASET_PATH
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        self.source_config: SourceConfig = source_config
        self.dataset_config: DatasetConfig = dataset_config
        self.service: DatasetService = service or DatasetService(source_config)
        self.processed_path: Path = resolved_path
        logger.info("Dataset collector initialization completed.")

    def _images(self, path: Path) -> np.ndarray:
        pixels = np.frombuffer(gzip.decompress(path.read_bytes()), dtype=np.uint8, offset=_IMAGE_HEADER_BYTES)
        side = self.dataset_config.image_side
        return (pixels.reshape(-1, side * side) / self.dataset_config.pixel_scale).astype(np.float32)

    def _labels(self, path: Path) -> np.ndarray:
        return np.frombuffer(gzip.decompress(path.read_bytes()), dtype=np.uint8, offset=_LABEL_HEADER_BYTES).astype(np.int64)

    def collect(self) -> FashionDataset:
        if self.processed_path.is_file():
            with np.load(self.processed_path) as arrays:
                dataset = FashionDataset(**{key: arrays[key] for key in arrays.files})
            logger.info(f"Decoded dataset successfully restored. Training images: {len(dataset.train_labels)}. Test images: {len(dataset.test_labels)}.")
            return dataset
        logger.info("Starting collection and decoding of the Fashion-MNIST archives.")
        source = self.source_config
        dataset = FashionDataset(
            train_inputs=self._images(self.service.fetch(source.train_images)),
            train_labels=self._labels(self.service.fetch(source.train_labels)),
            test_inputs=self._images(self.service.fetch(source.test_images)),
            test_labels=self._labels(self.service.fetch(source.test_labels)),
        )
        if len(dataset.train_inputs) != len(dataset.train_labels) or len(dataset.test_inputs) != len(dataset.test_labels):
            raise RuntimeError("The decoded images and labels of the dataset have inconsistent lengths.")
        np.savez(self.processed_path, **dataset.__dict__)
        logger.info(f"Fashion-MNIST archives successfully decoded. Training images: {len(dataset.train_labels)}. Test images: {len(dataset.test_labels)}.")
        return dataset
