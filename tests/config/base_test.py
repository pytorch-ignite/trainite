import yaml

import pytest
from pydantic import ValidationError

from trainite.config.base import (
    CollateFnConfig,
    DataConfigBase,
    DataWithAutoSplit,
    LossConfig,
    SplitConfig,
    DatasetConfig,
    TrainerConfig,
    ModelConfig,
    PreprocessorConfig,
    OutputConfig,
    ProjectConfig,
)
from trainite.config.trainers import DecoderTrainerConfig


class MockComponent(DatasetConfig):
    pass


class MockModelConfig(ModelConfig):
    hidden_size: int = 64


class MockDataset(DatasetConfig):
    per_seq_size: int = 256


def test_data_config_option_1():
    # Valid Option 1
    config = DataConfigBase(
        train=SplitConfig(dataset=MockComponent(_target_="dataset.train")),
        val=SplitConfig(dataset=MockComponent(_target_="dataset.val")),
    )
    assert config.train is not None
    assert config.val is not None
    assert config.test is None


def test_data_config_option_1_missing_train():
    # Invalid Option 1: missing train
    with pytest.raises(
        ValidationError,
        match="Field required",
    ):
        DataConfigBase(val=SplitConfig(dataset=MockComponent(_target_="dataset.val")))  # type: ignore


def test_data_config_option_2():
    # Valid Option 2
    config = DataWithAutoSplit(
        dataset=MockComponent(_target_="dataset.all"),
        val_ratio=0.1,
    )
    assert config.dataset is not None
    assert config.test is None
    assert config.val_ratio == 0.1


def test_data_config_option_2_with_standalone_test():
    config = DataWithAutoSplit(
        dataset=MockComponent(_target_="dataset.all"),
        val_ratio=0.1,
        test=SplitConfig(dataset=MockComponent(_target_="dataset.test")),
    )
    assert config.test is not None
    assert config.test.dataset.target == "dataset.test"


def test_data_config_option_2_missing_dataset():
    # Invalid Option 2: missing dataset (but having ratios)
    with pytest.raises(
        ValidationError,
        match="Field required",
    ):
        DataWithAutoSplit(val_ratio=0.1)  # type: ignore


def test_data_config_invalid_ratios():
    with pytest.raises(
        ValidationError,
        match="greater than 0",
    ):
        DataWithAutoSplit(
            dataset=MockComponent(_target_="dataset.all"),
            val_ratio=0.0,
        )

    with pytest.raises(
        ValidationError,
        match="less than 0.3",
    ):
        DataWithAutoSplit(
            dataset=MockComponent(_target_="dataset.all"),
            val_ratio=0.3,
        )


def test_data_config_empty():
    with pytest.raises(ValidationError):
        DataConfigBase()  # type: ignore

    with pytest.raises(ValidationError):
        DataWithAutoSplit()  # type: ignore


def test_trainer_config_precision():
    # Default is float32
    default_config = TrainerConfig()
    assert default_config.precision == "float32"

    # Supported precisions
    for precision in ("float32", "fp16", "bf16"):
        cfg = TrainerConfig(precision=precision)  # type: ignore[arg-type]
        assert cfg.precision == precision

    # Unsupported precision raises ValidationError
    with pytest.raises(ValidationError):
        TrainerConfig(precision="invalid_precision")  # type: ignore[arg-type]


def test_project_config_str():
    config = ProjectConfig(
        project_name="test",
        preprocessor=PreprocessorConfig(_target_="a.B"),
        model=MockModelConfig(_target_="a.C"),
        loss=LossConfig(_target_="a.L"),
        output=OutputConfig(root="out", run_name="run"),
        data=DataWithAutoSplit(
            dataset=MockDataset(_target_="a.D"),
        ),
    )

    output = str(config)
    parsed = yaml.safe_load(output)

    assert output.startswith("project_name: test")
    assert "\n  _target_: a.B" in output
    assert parsed["preprocessor"]["_target_"] == "a.B"
    assert parsed["data"]["dataset"]["_target_"] == "a.D"
    assert parsed["data"]["dataset"]["per_seq_size"] == 256
    assert parsed["model"]["hidden_size"] == 64


def test_trainer_config_default_collate():
    assert TrainerConfig().collate_fn is None
    config = DecoderTrainerConfig()
    assert config.collate_fn is not None
    assert config.collate_fn.target.endswith("CausalLMCollateFn")
    assert config.collate_fn.pack is False


@pytest.mark.parametrize("cfg_cls", [LossConfig, CollateFnConfig])
def test_base_configs_require_target(cfg_cls):
    with pytest.raises(ValidationError, match="Field required"):
        cfg_cls()


@pytest.mark.parametrize(
    "cfg_cls, valid_fields, nested_paths",
    [
        (
            OutputConfig,
            {"root": "out", "run_name": "run"},
            [],
        ),
        (
            SplitConfig,
            {
                "dataset": {
                    "_target_": "dataset.train",
                    "extra_field": "allowed",
                },
                "transform": {
                    "_target_": "a.T",
                    "extra_field": "allowed",
                },
                "dataloader": {"extra_field": "allowed"},
            },
            ["dataset", "transform", "dataloader"],
        ),
        (
            DataConfigBase,
            {
                "train": {
                    "dataset": {
                        "_target_": "dataset.train",
                        "extra_field": "allowed",
                    },
                },
                "val": {
                    "dataset": {
                        "_target_": "dataset.val",
                        "extra_field": "allowed",
                    },
                },
            },
            ["train.dataset", "val.dataset"],
        ),
        (
            DataWithAutoSplit,
            {
                "dataset": {
                    "_target_": "dataset.all",
                    "extra_field": "allowed",
                },
                "val_ratio": 0.1,
            },
            ["dataset"],
        ),
        (
            ProjectConfig,
            {
                "project_name": "test",
                "preprocessor": {
                    "_target_": "a.B",
                    "extra_field": "allowed",
                },
                "model": {
                    "_target_": "a.C",
                    "extra_field": "allowed",
                },
                "loss": {
                    "_target_": "a.L",
                    "extra_field": "allowed",
                },
                "optimizer": {"extra_field": "allowed"},
                "trainer": {
                    "extra_field": "allowed",
                    "collate_fn": {
                        "_target_": "a.F",
                        "extra_field": "allowed",
                    },
                },
                "output": {"root": "out", "run_name": "run"},
                "data": {"dataset": {"_target_": "a.D"}},
            },
            [
                "preprocessor",
                "model",
                "loss",
                "optimizer",
                "trainer",
                "trainer.collate_fn",
            ],
        ),
    ],
)
def test_configs_reject_extra_fields(cfg_cls, valid_fields, nested_paths):
    config = cfg_cls.model_validate(valid_fields)

    for path in nested_paths:
        nested_config = config
        for field in path.split("."):
            nested_config = getattr(nested_config, field)

        assert nested_config.model_extra == {"extra_field": "allowed"}, (
            f"Extra fields were not preserved in {cfg_cls.__name__}.{path}"
        )

    with pytest.raises(
        ValidationError,
        match="Extra inputs are not permitted",
    ):
        cfg_cls.model_validate({**valid_fields, "extra_field": "not_allowed"})
