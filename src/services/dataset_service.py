import hashlib
import logging
from pathlib import Path
from typing import Optional

import requests

from src.config.constants import DATASET_ARCHIVES_DIR
from src.config.study_config import SourceConfig

logger = logging.getLogger(__name__)


class DatasetService:
    """
    Interface for downloading the Fashion-MNIST archives from the official
    repository of the dataset at a pinned commit and verifying their
    checksums, with a local cache, so that every run uses byte-identical data.

    Attributes:
        config (SourceConfig): Pinned location, file names, and checksums of the archives.
        cache_dir (Path): Folder holding the downloaded archives.
        _session (requests.Session): Persistent HTTP session.

    Methods:
        _checksum(path: Path) -> str:
            Returns the SHA-256 digest of a file.

        _verify(path: Path) -> bool:
            Returns whether a cached archive matches its declared checksum.

        fetch(file_name: str) -> Path:
            Returns the local archive of a file, downloading and verifying it when absent.
    """

    def __init__(self, config: SourceConfig, cache_dir: Optional[Path] = None) -> None:
        resolved_dir = cache_dir or DATASET_ARCHIVES_DIR
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.config: SourceConfig = config
        self.cache_dir: Path = resolved_dir
        self._session: requests.Session = requests.Session()
        logger.info("Dataset service initialization completed.")

    def _checksum(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _verify(self, path: Path) -> bool:
        return path.is_file() and self._checksum(path) == self.config.checksums[path.name]

    def fetch(self, file_name: str) -> Path:
        if file_name not in self.config.checksums:
            raise ValueError(f"No checksum is declared for the archive {file_name}.")
        cache_path = self.cache_dir / file_name
        if self._verify(cache_path):
            return cache_path
        url = f"{self.config.base_url}/{self.config.commit}/{self.config.folder}/{file_name}"
        logger.info(f"Starting download of a dataset archive. File: {file_name}.")
        try:
            response = self._session.get(url, timeout=self.config.timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as e:
            logger.error(f"Dataset download failed: {e}")
            raise RuntimeError(f"The dataset repository did not return the archive {file_name}.") from e
        cache_path.write_bytes(response.content)
        if not self._verify(cache_path):
            raise RuntimeError(f"The archive {file_name} does not match its declared checksum.")
        logger.info(f"Dataset archive successfully downloaded and verified. File: {file_name}. Bytes: {len(response.content)}.")
        return cache_path
