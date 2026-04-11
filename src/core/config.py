from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.core.exceptions import ConfigError

@dataclass(slots = True)
class TrainConfig:
    backend: str
    experiment_name: str
    model : str
    dataset : str
    epochs: int
    batch_size: int
    learning_rate: float
    num_classes: int
    device: str
    seed: int
    output_dir: str

RequiredFields = {
    "backend",
    "experiment_name",
    "model",
    "dataset",
    "epochs",
    "batch_size",
    "learning_rate",
    "num_classes",
    "device",
    "seed",
    "output_dir",
}

def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config File {path} does not exist.")
    if path.suffix not in {".yaml", ".yml"}:
        raise ConfigError(f"Config File {path} is not a yaml file.")
    with path.open("r", encoding = "utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ConfigError(f"Config File {path} is not a valid yaml file.")
    return data

def validate_config(data: dict[str, Any]) -> None:
    missing = RequiredFields - data.keys()
    if missing:
        raise ConfigError(f"Config File is missing required fields: {sorted(missing)}")
    if data["backend"] not in {"torch", "tf"}:
        raise ConfigError(f"Config File has invalid backend: {data['backend']}. Must be one of 'torch' or 'tf'.")
    if data["dataset"] not in {"mnist", "cifar10"}:
        raise ConfigError(f"Config File has invalid dataset: {data['dataset']}. Must be one of 'mnist' or 'cifar10'.")
    
def load_train_config(path: str | Path) -> TrainConfig:
    data = load_yaml(path)
    validate_config(data)
    return TrainConfig(**data)
    

