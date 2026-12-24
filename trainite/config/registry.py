from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from trainite.config.base import get_target


class ComponentSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    labels: tuple[str, ...] = ()
    implementation_path: Path
    config_cls_path: str
    implementation_symbol: str
    readme_template_path: Path | None = None
    dependencies: list[str] = []

    @property
    def config_cls(self) -> Any:
        return get_target(self.config_cls_path)


class ModelSpec(ComponentSpec):
    loss_config_cls_path: str | None = None

    @property
    def loss_config_cls(self) -> Any | None:
        return get_target(self.loss_config_cls_path) if self.loss_config_cls_path else None


class DatasetSpec(ComponentSpec):
    builder_symbol: str
    dataset_config_cls_path: str
    preprocessor_spec_name: str | None = None

    @property
    def dataset_config_cls(self) -> type[BaseModel]:
        return get_target(self.dataset_config_cls_path)


class TrainerSpec(ComponentSpec):
    loss_config_cls_path: str | None = None

    @property
    def loss_config_cls(self) -> Any | None:
        return get_target(self.loss_config_cls_path) if self.loss_config_cls_path else None


MODEL_SPECS = {
    "basic-transformer": ModelSpec(
        name="basic_transformer",
        labels=("lm",),
        implementation_path=Path("trainite/models/basic_transformer.py"),
        config_cls_path="trainite.config.models.BasicTransformerModelConfig",
        implementation_symbol="BasicTransformerModel",
        readme_template_path=Path("trainite/templates/components/models/basic_transformer.md"),
    ),
    "rope-transformer": ModelSpec(
        name="rope_transformer",
        labels=("lm",),
        implementation_path=Path("trainite/models/rope_transformer.py"),
        config_cls_path="trainite.config.models.RoPETransformerModelConfig",
        implementation_symbol="RoPETransformerModel",
        readme_template_path=Path("trainite/templates/components/models/rope_transformer.md"),
    ),
    "gemma4-moe": ModelSpec(
        name="gemma4_moe",
        labels=("lm",),
        implementation_path=Path("trainite/models/gemma4_moe.py"),
        config_cls_path="trainite.config.models.Gemma4MoEModelConfig",
        implementation_symbol="Gemma4MoEModel",
        readme_template_path=Path("trainite/templates/components/models/gemma4_moe.md"),
        loss_config_cls_path="trainite.config.loss.Gemma4MoELoss",
    ),
    "gemma4-dense": ModelSpec(
        name="gemma4_dense",
        labels=("lm",),
        implementation_path=Path("trainite/models/gemma4_dense.py"),
        config_cls_path="trainite.config.models.Gemma4DenseModelConfig",
        implementation_symbol="Gemma4DenseModel",
        readme_template_path=Path("trainite/templates/components/models/gemma4_dense.md"),
    ),
}

DATASET_SPECS = {
    "string-reverse": DatasetSpec(
        name="string_reverse",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/string_reverse.py"),
        config_cls_path="trainite.config.datasets.StringReverseDataConfig",
        dataset_config_cls_path="trainite.config.datasets.StringReverseDatasetConfig",
        implementation_symbol="StringReverseDataset",
        builder_symbol="StringReverseDataset",
        readme_template_path=Path("trainite/templates/components/datasets/string_reverse.md"),
        preprocessor_spec_name="char",
    ),
    "counting": DatasetSpec(
        name="counting",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/counting.py"),
        config_cls_path="trainite.config.datasets.CountingDataConfig",
        dataset_config_cls_path="trainite.config.datasets.CountingDatasetConfig",
        implementation_symbol="CountingDataset",
        builder_symbol="CountingDataset",
        readme_template_path=Path("trainite/templates/components/datasets/counting.md"),
        preprocessor_spec_name="char",
    ),
    "hugging-face": DatasetSpec(
        name="hugging_face",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/hugging_face.py"),
        config_cls_path="trainite.config.datasets.HuggingFaceDataConfig",
        dataset_config_cls_path="trainite.config.datasets.HuggingFaceDatasetConfig",
        implementation_symbol="HuggingFaceTransform",
        builder_symbol="datasets.load_dataset",
        readme_template_path=Path("trainite/templates/components/datasets/hugging_face.md"),
        preprocessor_spec_name="gpt2",
        dependencies=["datasets"],
    ),
    "wikitext": DatasetSpec(
        name="wikitext",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/wikitext.py"),
        config_cls_path="trainite.config.datasets.WikiTextDataConfig",
        dataset_config_cls_path="trainite.config.datasets.WikiTextDatasetConfig",
        implementation_symbol="WikiTextTransform",
        builder_symbol="datasets.load_dataset",
        readme_template_path=Path("trainite/templates/components/datasets/wikitext.md"),
        preprocessor_spec_name="gpt2",
        dependencies=["datasets"],
    ),
    "ultrachat-200k": DatasetSpec(
        name="ultrachat_200k",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/ultrachat_200k.py"),
        config_cls_path="trainite.config.datasets.UltraChat200kDataConfig",
        dataset_config_cls_path="trainite.config.datasets.UltraChat200kDatasetConfig",
        implementation_symbol="UltraChat200kTransform",
        builder_symbol="datasets.load_dataset",
        readme_template_path=Path("trainite/templates/components/datasets/ultrachat_200k.md"),
        preprocessor_spec_name="gpt2",
        dependencies=["datasets"],
    ),
    "python-edu": DatasetSpec(
        name="python_edu",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/python_edu.py"),
        config_cls_path="trainite.config.datasets.PythonEduDataConfig",
        dataset_config_cls_path="trainite.config.datasets.PythonEduDatasetConfig",
        implementation_symbol="PythonEduTransform",
        builder_symbol="datasets.load_dataset",
        readme_template_path=Path("trainite/templates/components/datasets/python_edu.md"),
        preprocessor_spec_name="gpt2",
        dependencies=["datasets"],
    ),
    "arithmetic-addition": DatasetSpec(
        name="arithmetic_addition",
        labels=("lm",),
        implementation_path=Path("trainite/datasets/arithmetic_addition.py"),
        config_cls_path="trainite.config.datasets.ArithmeticAdditionDataConfig",
        dataset_config_cls_path="trainite.config.datasets.ArithmeticAdditionDatasetConfig",
        implementation_symbol="ArithmeticAdditionDataset",
        builder_symbol="ArithmeticAdditionDataset",
        readme_template_path=Path("trainite/templates/components/datasets/arithmetic_addition.md"),
        preprocessor_spec_name="char",
    ),
}

TRAINER_SPECS = {
    "decoder-trainer": TrainerSpec(
        name="decoder_trainer",
        labels=("lm",),
        implementation_path=Path("trainite/trainers/decoder_trainer.py"),
        config_cls_path="trainite.config.trainers.DecoderTrainerConfig",
        implementation_symbol="Trainer",
        readme_template_path=Path("trainite/templates/components/trainers/decoder_trainer.md"),
        loss_config_cls_path="trainite.config.loss.CausalLMLoss",
    ),
}

PREPROCESSOR_SPECS = {
    "char": ComponentSpec(
        name="char_tokenizer",
        implementation_path=Path("trainite/preprocessors/char_tokenizer.py"),
        config_cls_path="trainite.config.preprocessors.CharTokenizerConfig",
        implementation_symbol="CharTokenizer",
        readme_template_path=Path("trainite/templates/components/preprocessors/char.md"),
    ),
    "gpt2": ComponentSpec(
        name="gpt2_tokenizer",
        implementation_path=Path("trainite/preprocessors/gpt2_tokenizer.py"),
        config_cls_path="trainite.config.preprocessors.GPT2TokenizerConfig",
        implementation_symbol="load_gpt2_tokenizer",
        readme_template_path=Path("trainite/templates/components/preprocessors/gpt2.md"),
        dependencies=["transformers"],
    ),
}


DEFAULT_MODEL = "rope-transformer"
DEFAULT_DATASET = "string-reverse"
DEFAULT_TRAINER = "decoder-trainer"


REGISTRY = {
    "models": MODEL_SPECS,
    "datasets": DATASET_SPECS,
    "trainers": TRAINER_SPECS,
    "preprocessors": PREPROCESSOR_SPECS,
}

def filter_compatible_specs(
    trainer_labels: tuple[str, ...] | set[str] | list[str],
    specs: dict[str, Any],
) -> dict[str, Any]:
    """Return specs that share at least one label with the selected trainer."""
    trainer_set = set(trainer_labels)
    if not trainer_set:
        return {}
    return {
        key: spec
        for key, spec in specs.items()
        if trainer_set & set(spec.labels)
    }