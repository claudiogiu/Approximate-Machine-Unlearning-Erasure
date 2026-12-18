import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_TOML_PATH: Path = PROJECT_ROOT / "config.toml"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"

DATA_DIR: Path = (
    Path(os.getenv("DATA_DIR"))
    if os.getenv("DATA_DIR")
    else PROJECT_ROOT / "data"
)
RAW_DIR: Path = DATA_DIR / "raw"
DATASET_ARCHIVES_DIR: Path = RAW_DIR / "fashion_mnist"
FONTS_DIR: Path = RAW_DIR / "fonts"
PROCESSED_DIR: Path = DATA_DIR / "processed"
PROCESSED_DATASET_PATH: Path = PROCESSED_DIR / "fashion_mnist.npz"
MODELS_DIR: Path = (
    Path(os.getenv("MODELS_DIR"))
    if os.getenv("MODELS_DIR")
    else PROJECT_ROOT / "models"
)
LOG_LEVEL: Optional[str] = os.getenv("LOG_LEVEL") or None
