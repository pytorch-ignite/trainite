from typing import Literal, Self
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_")
    collate_fn_target: str | None = None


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
    model_config = ConfigDict(validate_assignment=True)
    root: str
    run_name: str


class OptimizerConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_", default="torch.optim.AdamW")
    lr: float = Field(default=1e-3, gt=0.0)


class LossConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    target: str = Field(alias="_target_", default="trainite.models.basic_transformer.CausalLMCrossEntropyLoss")
    ignore_index: int = -100


class DataLoaderConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    batch_size: int = Field(default=32, gt=0)
    shuffle: bool = False
    num_workers: int = Field(default=2, ge=0)


class SplitConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)
    dataset: DatasetConfig
    transform: TransformConfig | None = None
    dataloader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)


class DataConfigBase(BaseModel):
    model_config = ConfigDict(validate_assignment=True)
    train: SplitConfig
    val: SplitConfig
    test: SplitConfig | None = None


class DataWithAutoSplit(BaseModel):
    """Draw train/val from one pool, optionally with a separate test split.

    By default a single dataset is split into train/val/test by ratio.  When
    ``test`` is set, train and val are drawn from ``dataset`` and the test
    loader is built from ``test`` instead, which is how out-of-distribution
    test sets (for example longer arithmetic operands) are configured.
    """

    model_config = ConfigDict(validate_assignment=True)
    dataset: DatasetConfig
    transform: TransformConfig | None = None
    dataloader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)
    test_ratio: float = Field(default=0.2, ge=0.0, lt=0.5)
    val_ratio: float = Field(default=0.1, gt=0.0, lt=0.3)
    test: SplitConfig | None = None

    @model_validator(mode="after")
    def check_split_ratios(self) -> Self:
        if self.test is not None and self.test_ratio != 0.0:
            raise ValueError("test_ratio must be 0 when an explicit test split is provided")
        train_ratio = 1.0 - self.test_ratio - self.val_ratio
        if train_ratio <= 0.5:
            raise ValueError("train ratio (1.0 - test_ratio - val_ratio) must be greater than 0.5")
        if train_ratio > 0.9:
            raise ValueError("train ratio (1.0 - test_ratio - val_ratio) must be less than or equal to 0.9")
        return self


class TrainerConfig(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    epochs: int = Field(default=3, gt=0)
    precision: Literal["float32", "fp16", "bf16"] = "float32"
    log_every_steps: int = Field(default=10, gt=0)
    early_stopping_patience: int | None = Field(default=3, gt=0)
    inference_every_epochs: int | None = Field(default=None, gt=0)
    inference_num_samples: int = Field(default=5, gt=0)
    max_inference_new_tokens: int = Field(default=16, gt=0)
    inference_temperature: float | None = Field(default=None, gt=0)
    grad_clip_norm: float | None = Field(default=None, gt=0.0)
    pack: bool = False
    pack_max_seq_len: int | None = Field(default=None, gt=0)


class ProjectConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)
    project_name: str
    preprocessor: PreprocessorConfig
    model: ModelConfig
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    data: DataConfigBase | DataWithAutoSplit
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    output: OutputConfig
    logger: Literal["tensorboard", "clearml"] = "tensorboard"
    seed: int = 42
    device: str | None = None
