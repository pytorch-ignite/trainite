import importlib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")


class PreprocessorConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")


class TransformConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    root: str
    run_name: str


class OptimizerConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_", default="torch.optim.AdamW")
    lr: float = Field(default=1e-3, gt=0.0)


class LossConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")
    ignore_index: int = -100


class CollateFnConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")


class TrainerConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    epochs: int = Field(default=3, gt=0)
    precision: Literal["float32", "fp16", "bf16"] = "float32"
    log_every_steps: int = Field(default=10, gt=0)
    early_stopping_patience: int | None = Field(default=3, gt=0)
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    collate_fn: CollateFnConfig | None = None


class DataLoaderConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    batch_size: int = Field(default=32, gt=0)
    shuffle: bool = False
    num_workers: int = Field(default=2, ge=0)


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    dataset: DatasetConfig
    transform: TransformConfig | None = None
    dataloader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)


class DataConfigBase(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    train: SplitConfig
    val: SplitConfig
    test: SplitConfig | None = None


class DataWithAutoSplit(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    dataset: DatasetConfig
    transform: TransformConfig | None = None
    dataloader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)
    val_ratio: float = Field(default=0.1, gt=0.0, lt=0.3)
    test: SplitConfig | None = None


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    project_name: str
    preprocessor: PreprocessorConfig
    model: ModelConfig
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    loss: LossConfig
    data: DataConfigBase | DataWithAutoSplit
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    output: OutputConfig
    logger: Literal["tensorboard", "clearml"] = "tensorboard"
    seed: int = 42
    device: str | None = None

    def __str__(self) -> str:
        data = self.model_dump(by_alias=True, polymorphic_serialization=True)
        return yaml.safe_dump(data, sort_keys=False, width=100).rstrip()


def get_target(target_path: str) -> Any:
    """Resolve a dotted import path to a Python class or function.

    Trainite uses a ``_target_`` key in config files (e.g.
    ``_target_: trainite.models.transformer.TransformerModel``) to specify which
    class or function should be instantiated at runtime without hard-coding the
    import.  This function performs that resolution by splitting the path on the
    last dot, importing the module, and returning the named attribute.
    """
    if not target_path:
        raise ValueError("The '_target_' key must not be empty.")

    try:
        # Split 'module.submodule.ClassName' into 'module.submodule' and 'ClassName'
        module_path, symbol_name = target_path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        target_symbol = getattr(module, symbol_name)
    except (ValueError, ImportError, AttributeError) as e:
        raise ImportError(f"Could not locate target '{target_path}': {e}") from e

    return target_symbol


def dump_yaml(data: dict[str, object], path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False))


def dump_config(config: BaseModel, path: str | Path) -> None:
    data = config.model_dump(by_alias=True, polymorphic_serialization=True)
    dump_yaml(data, path)
