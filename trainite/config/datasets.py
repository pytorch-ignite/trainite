from typing import Self
from pydantic import Field, model_validator
from trainite.config.base import (
    DatasetConfig,
    TransformConfig,
    DataWithAutoSplit,
    DataLoaderConfig,
    DataConfigBase,
    SplitConfig,
)


class PromptCompletionTransformConfig(TransformConfig):
    target: str = Field(
        default="trainite.datasets.string_reverse.PromptCompletionTransform",
        alias="_target_",
    )
    ignore_index: int = -100


class StringReverseDatasetConfig(DatasetConfig):
    target: str = Field(
        default="trainite.datasets.string_reverse.StringReverseDataset",
        alias="_target_",
    )
    per_seq_size: int = Field(default=256, gt=0)
    charset: str | None = "@alpha"
    min_seq_len: int | None = Field(default=1, gt=0)
    max_seq_len: int | None = Field(default=16, gt=0)
    seq_len: int | None = Field(default=None, gt=0)
    seed: int = 42

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if self.seq_len is not None and (self.min_seq_len is not None or self.max_seq_len is not None):
            raise ValueError("Cannot specify both seq_len and min_seq_len/max_seq_len.")

        if self.seq_len is None:
            if self.min_seq_len is None or self.max_seq_len is None:
                raise ValueError("Must specify either seq_len or both min_seq_len and max_seq_len.")
            if self.min_seq_len > self.max_seq_len:
                raise ValueError("min_seq_len must be less than or equal to max_seq_len.")
        return self


class StringReverseDataConfig(DataWithAutoSplit):
    dataset: StringReverseDatasetConfig | None = Field(  # type: ignore[assignment]
        default_factory=StringReverseDatasetConfig
    )
    transform: PromptCompletionTransformConfig | None = Field(default_factory=PromptCompletionTransformConfig)
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    dataloader: DataLoaderConfig = Field(
        default_factory=lambda: DataLoaderConfig(
            batch_size=32,
            shuffle=True,
        )
    )


class CountingTransformConfig(TransformConfig):
    target: str = Field(
        default="trainite.datasets.counting.CountingTransform",
        alias="_target_",
    )
    ignore_index: int = -100


class CountingDatasetConfig(DatasetConfig):
    target: str = Field(
        default="trainite.datasets.counting.CountingDataset",
        alias="_target_",
    )
    total_size: int = Field(default=100, gt=0)
    k: int = Field(default=3, gt=0)
    min_seq_len: int | None = Field(default=10, gt=0)
    max_seq_len: int | None = Field(default=20, gt=0)
    seq_len: int | None = Field(default=None, gt=0)
    seed: int = 42

    @model_validator(mode="after")
    def validate_lengths(self) -> Self:
        if self.seq_len is not None and (self.min_seq_len is not None or self.max_seq_len is not None):
            raise ValueError("Cannot specify both seq_len and min_seq_len/max_seq_len.")

        if self.seq_len is None:
            if self.min_seq_len is None or self.max_seq_len is None:
                raise ValueError("Must specify either seq_len or both min_seq_len and max_seq_len.")
            if self.min_seq_len > self.max_seq_len:
                raise ValueError("min_seq_len must be less than or equal to max_seq_len.")
        return self


class CountingDataConfig(DataWithAutoSplit):
    dataset: CountingDatasetConfig | None = Field(  # type: ignore[assignment]
        default_factory=CountingDatasetConfig
    )
    transform: CountingTransformConfig | None = Field(default_factory=CountingTransformConfig)
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    dataloader: DataLoaderConfig = Field(
        default_factory=lambda: DataLoaderConfig(
            batch_size=32,
            shuffle=True,
        )
    )


class HuggingFaceTransformConfig(TransformConfig):
    target: str = Field(
        default="trainite.datasets.hugging_face.HuggingFaceTransform",
        alias="_target_",
    )
    max_length: int = Field(default=128, gt=1)
    ignore_index: int = -100


class HuggingFaceDatasetConfig(DatasetConfig):
    target: str = Field(default="datasets.load_dataset", alias="_target_")
    path: str = Field(default="namespace/dataset-name", min_length=1)
    name: str | None = None
    split: str = Field(default="train", min_length=1)
    revision: str | None = None


class HuggingFaceDataConfig(DataWithAutoSplit):
    dataset: HuggingFaceDatasetConfig = Field(default_factory=HuggingFaceDatasetConfig)  # type: ignore[assignment]
    transform: HuggingFaceTransformConfig = Field(default_factory=HuggingFaceTransformConfig)
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    dataloader: DataLoaderConfig = Field(
        default_factory=lambda: DataLoaderConfig(
            batch_size=32,
            shuffle=True,
        )
    )


class WikiTextTransformConfig(TransformConfig):
    target: str = Field(
        default="trainite.datasets.wikitext.WikiTextTransform",
        alias="_target_",
    )
    max_length: int = Field(default=128, gt=1)


class WikiTextDatasetConfig(HuggingFaceDatasetConfig):
    path: str = "Salesforce/wikitext"
    # https://huggingface.co/datasets/Salesforce/wikitext
    name: str = "wikitext-2-raw-v1"


class WikiTextDataConfig(DataConfigBase):
    train: SplitConfig = Field(
        default_factory=lambda: SplitConfig(
            dataset=WikiTextDatasetConfig(
                split="train",
            ),
            transform=WikiTextTransformConfig(),
            dataloader=DataLoaderConfig(
                batch_size=32,
                shuffle=True,
            ),
        )
    )

    val: SplitConfig = Field(
        default_factory=lambda: SplitConfig(
            dataset=WikiTextDatasetConfig(
                split="validation",
            ),
            transform=WikiTextTransformConfig(),
            dataloader=DataLoaderConfig(
                batch_size=32,
                shuffle=False,
            ),
        )
    )

    test: SplitConfig = Field(
        default_factory=lambda: SplitConfig(
            dataset=WikiTextDatasetConfig(
                split="test",
            ),
            transform=WikiTextTransformConfig(),
            dataloader=DataLoaderConfig(
                batch_size=32,
                shuffle=False,
            ),
        )
    )


class UltraChat200kTransformConfig(TransformConfig):
    target: str = Field(
        default="trainite.datasets.ultrachat_200k.UltraChat200kTransform",
        alias="_target_",
    )
    max_length: int = Field(default=128, gt=1)
    ignore_index: int = -100


class UltraChat200kDatasetConfig(HuggingFaceDatasetConfig):
    # https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
    path: str = "HuggingFaceH4/ultrachat_200k"
    name: str = "default"


class UltraChat200kDataConfig(DataConfigBase):
    train: SplitConfig = Field(
        default_factory=lambda: SplitConfig(
            dataset=UltraChat200kDatasetConfig(
                split="train_sft",
            ),
            transform=UltraChat200kTransformConfig(),
            dataloader=DataLoaderConfig(
                batch_size=32,
                shuffle=True,
            ),
        )
    )

    val: SplitConfig = Field(
        default_factory=lambda: SplitConfig(
            dataset=UltraChat200kDatasetConfig(
                split="test_sft",
            ),
            transform=UltraChat200kTransformConfig(),
            dataloader=DataLoaderConfig(
                batch_size=32,
                shuffle=False,
            ),
        )
    )


class PythonEduTransformConfig(TransformConfig):
    target: str = Field(
        default="trainite.datasets.python_edu.PythonEduTransform",
        alias="_target_",
    )
    max_length: int = Field(default=128, gt=1)


class PythonEduDatasetConfig(HuggingFaceDatasetConfig):
    path: str = "Avelina/python-edu-cleaned"


class PythonEduDataConfig(DataWithAutoSplit):
    dataset: PythonEduDatasetConfig = Field(default_factory=PythonEduDatasetConfig)
    transform: PythonEduTransformConfig = Field(default_factory=PythonEduTransformConfig)
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    dataloader: DataLoaderConfig = Field(default_factory=lambda: DataLoaderConfig(batch_size=32, shuffle=True))


class ArithmeticAdditionDatasetConfig(DatasetConfig):
    target: str = Field(
        default="trainite.datasets.arithmetic_addition.ArithmeticAdditionDataset",
        alias="_target_",
    )
    size: int = Field(default=10000, gt=0)
    min_digits: int = Field(default=2, gt=0)
    max_digits: int = Field(default=4, gt=0)
    seed: int = 42
    reverse_digits: bool = False
    pad_to_width: bool = False

    @model_validator(mode="after")
    def validate_digit_range(self) -> Self:
        if self.min_digits > self.max_digits:
            raise ValueError("min_digits must be <= max_digits")
        if self.pad_to_width and self.reverse_digits:
            raise ValueError("pad_to_width and reverse_digits are separate formats; pick one")
        return self


def _arithmetic_test_split() -> SplitConfig:
    return SplitConfig(
        dataset=ArithmeticAdditionDatasetConfig(size=1000, min_digits=5, max_digits=5, seed=200),
        transform=PromptCompletionTransformConfig(
            _target_="trainite.datasets.arithmetic_addition.PromptCompletionTransform"
        ),
        dataloader=DataLoaderConfig(batch_size=32, shuffle=False),
    )


class ArithmeticAdditionDataConfig(DataWithAutoSplit):
    dataset: ArithmeticAdditionDatasetConfig = Field(default_factory=ArithmeticAdditionDatasetConfig)
    transform: PromptCompletionTransformConfig = Field(
        default_factory=lambda: PromptCompletionTransformConfig(
            _target_="trainite.datasets.arithmetic_addition.PromptCompletionTransform"
        )
    )
    test_ratio: float = 0.0
    val_ratio: float = 0.1
    test: SplitConfig | None = Field(default_factory=_arithmetic_test_split)
    dataloader: DataLoaderConfig = Field(
        default_factory=lambda: DataLoaderConfig(
            batch_size=32,
            shuffle=True,
        )
    )
