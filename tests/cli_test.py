import logging
import py_compile
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

import pytest
import yaml

from trainite.cli import init
from trainite.cli.init import Init, init_project, generate_uv_project
from trainite.cli.main import main
from trainite.config.registry import (
    DATASET_SPECS,
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    DEFAULT_TRAINER,
    MODEL_SPECS,
    PREPROCESSOR_SPECS,
    TRAINER_SPECS,
)


def test_generated_pyproject_has_build_system() -> None:
    pyproject = generate_uv_project(
        name="demo",
        version="0.1.0",
        dependencies=["torch"],
    )
    assert 'build-backend = "setuptools.build_meta"' in pyproject
    assert "packages = []" in pyproject


def test_interactive_defaults_are_explicit(monkeypatch):
    monkeypatch.setattr(
        init,
        "DATASET_CHOICES",
        tuple(reversed(init.DATASET_CHOICES)),
    )

    captured = {}

    def fake_prompt_choice(prompt, choices, default, instruction=None):
        captured[prompt] = default
        return default

    def fake_prompt_multi_choice(
        prompt,
        choices,
        default=None,
        instruction=None,
    ):
        captured[prompt] = default
        return ["basic-transformer", init.DEFAULT_MODEL]

    monkeypatch.setattr(init, "_prompt_choice", fake_prompt_choice)
    monkeypatch.setattr(
        init,
        "_prompt_multi_choice",
        fake_prompt_multi_choice,
    )
    monkeypatch.setattr(
        init,
        "_prompt_text",
        lambda *args, **kwargs: args[1],
    )
    monkeypatch.setattr(
        init.questionary,
        "confirm",
        lambda *args, **kwargs: type(
            "Prompt",
            (),
            {"ask": lambda self: False},
        )(),
    )
    monkeypatch.setattr(
        init,
        "init_project",
        lambda config: None,
    )

    init.run_interactive_mode()

    assert captured["Model(s):"] == [DEFAULT_MODEL]
    assert captured["Dataset:"] == DEFAULT_DATASET
    assert captured["Trainer:"] == DEFAULT_TRAINER
    assert captured["Primary active model in config.yaml:"] == init.DEFAULT_MODEL


def test_default_constants_exist_in_registry():
    assert DEFAULT_MODEL in MODEL_SPECS
    assert DEFAULT_DATASET in DATASET_SPECS
    assert DEFAULT_TRAINER in TRAINER_SPECS


def test_primary_model_default_falls_back_when_default_not_selected(monkeypatch):
    monkeypatch.setattr(init, "DEFAULT_MODEL", "not-selected")

    captured = {}

    def fake_prompt_choice(prompt, choices, default, instruction=None):
        captured[prompt] = default
        return default

    def fake_prompt_multi_choice(prompt, choices, default=None, instruction=None):
        return ["basic-transformer", "rope-transformer"]

    monkeypatch.setattr(init, "_prompt_choice", fake_prompt_choice)
    monkeypatch.setattr(
        init,
        "_prompt_multi_choice",
        fake_prompt_multi_choice,
    )
    monkeypatch.setattr(
        init,
        "_prompt_text",
        lambda *args, **kwargs: args[1],
    )
    monkeypatch.setattr(
        init.questionary,
        "confirm",
        lambda *args, **kwargs: type(
            "Prompt",
            (),
            {"ask": lambda self: False},
        )(),
    )
    monkeypatch.setattr(init, "init_project", lambda config: None)

    init.run_interactive_mode()

    assert captured["Primary active model in config.yaml:"] == "basic-transformer"


def test_cli_init_defaults_are_explicit():
    config = Init()

    assert config.model == (DEFAULT_MODEL,)
    assert config.dataset == DEFAULT_DATASET
    assert config.trainer == DEFAULT_TRAINER


def get_valid_project_combinations():
    valid_combinations = []
    for model_name in MODEL_SPECS.keys():
        for dataset_name in DATASET_SPECS.keys():
            for trainer_name in TRAINER_SPECS.keys():
                valid_combinations.append(([model_name], dataset_name, trainer_name))

    all_models = list(MODEL_SPECS.keys())
    if len(all_models) > 1:
        for dataset_name in DATASET_SPECS.keys():
            for trainer_name in TRAINER_SPECS.keys():
                valid_combinations.append((all_models, dataset_name, trainer_name))
    return valid_combinations


@pytest.mark.parametrize(
    "models, dataset, trainer",
    get_valid_project_combinations(),
)
def test_init_generates_valid_project(models: list[str], dataset: str, trainer: str) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        project_dir = Path(temp_dir) / "demo-project"

        # Run trainite init
        cmd = [
            sys.executable,
            "-m",
            "trainite.cli",
            "init",
            "--model",
            *models,
            "--dataset",
            dataset,
            "--trainer",
            trainer,
            str(project_dir),
        ]
        subprocess.run(cmd, check=True, timeout=60)

        dataset_spec = DATASET_SPECS[dataset]
        model_specs = [MODEL_SPECS[m] for m in models]
        trainer_spec = TRAINER_SPECS[trainer]
        preprocessor_spec = (
            PREPROCESSOR_SPECS[dataset_spec.preprocessor_spec_name] if dataset_spec.preprocessor_spec_name else None
        )
        preprocessor_file = f"preprocessors/{preprocessor_spec.name}.py" if preprocessor_spec else None

        expected_files = [
            "config.yaml",
            "config.py",
            *[f"models/{spec.name}.py" for spec in model_specs],
            f"dataset_impl/{dataset_spec.name}.py",
            "dataset_impl/transformed.py",
            "trainer.py",
            "utils.py",
            "main.py",
            "pyproject.toml",
            "README.md",
            preprocessor_file,
        ]

        for filename in expected_files:
            if filename is not None:
                assert (project_dir / filename).exists(), f"{filename} missing"

        # Check that target inside config.yaml is rewritten correctly
        # and points to primary model
        with open(project_dir / "config.yaml", "r") as f:
            generated_config = yaml.safe_load(f)

        assert generated_config["project_name"] == project_dir.name
        assert generated_config["output"]["run_name"] == (f"{models[0]}__{dataset}".replace("-", "_"))
        assert generated_config["model"]["_target_"].startswith("models.")
        assert generated_config["trainer"]["collate_fn"]["_target_"] == "trainer.CausalLMCollateFn"
        expected_loss_target = (
            f"models.{model_specs[0].name}.GemmaMoECausalLMLoss"
            if models[0] == "gemma4-moe"
            else "trainer.CausalLMCrossEntropyLoss"
        )
        assert generated_config["loss"]["_target_"] == expected_loss_target
        assert not (project_dir / "losses").exists()

        generated_main = (project_dir / "main.py").read_text()
        assert "from config import ProjectConfig" in generated_main.splitlines()
        assert "from trainer import Trainer" in generated_main.splitlines()
        assert "trainite." not in generated_main

        # Check if python files are parseable
        python_files = [
            "config.py",
            *[f"models/{spec.name}.py" for spec in model_specs],
            f"dataset_impl/{dataset_spec.name}.py",
            "dataset_impl/transformed.py",
            "trainer.py",
            "utils.py",
            "main.py",
            preprocessor_file,
        ]

        for filename in python_files:
            if filename is not None:
                py_compile.compile(str(project_dir / filename), doraise=True)

        # Check dataset and transform targets
        is_hf_backed = dataset_spec.builder_symbol == "datasets.load_dataset"

        data_config = generated_config["data"]
        if "dataset" in data_config:
            split_configs = [data_config]
            if data_config.get("test"):
                split_configs.append(data_config["test"])
        else:
            split_configs = [data_config[split] for split in ("train", "val", "test") if data_config.get(split)]

        for split_config in split_configs:
            if is_hf_backed:
                assert split_config["dataset"]["_target_"] == "datasets.load_dataset"
            else:
                assert split_config["dataset"]["_target_"].startswith("dataset_impl.")

            assert split_config["transform"]["_target_"].startswith("dataset_impl.")

        # Check Hugging Face-specific configuration
        if is_hf_backed:
            assert generated_config["preprocessor"]["_target_"] == ("preprocessors.gpt2_tokenizer.load_gpt2_tokenizer")

            generated_pyproject = (project_dir / "pyproject.toml").read_text()
            assert "datasets" in generated_pyproject
            assert "transformers" in generated_pyproject


@pytest.mark.integration
def test_generated_project_is_runnable() -> None:
    """
    generate one representative project, install its own declared dependencies
    in an isolated uv environment, and run a minimal training workload.
    """
    model, dataset, trainer = (
        "rope-transformer",
        "string-reverse",
        "decoder-trainer",
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        project_dir = Path(temp_dir) / "runnable-project"

        # 1. Generate project
        subprocess.run(
            [
                sys.executable,
                "-m",
                "trainite.cli",
                "init",
                "--model",
                model,
                "--dataset",
                dataset,
                "--trainer",
                trainer,
                str(project_dir),
            ],
            check=True,
        )

        # 2. Modify config.yaml to run a minimal workload
        config_path = project_dir / "config.yaml"

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        config["trainer"]["epochs"] = 1
        config["trainer"]["log_every_steps"] = 1

        config["model"]["num_layers"] = 1
        config["model"]["hidden_size"] = 8
        config["model"]["feedforward_dim"] = 16

        config["data"]["dataset"]["per_seq_size"] = 16
        config["data"]["dataloader"]["batch_size"] = 8
        config["data"]["val_ratio"] = 0.1

        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)

        # 3. Install ONLY the generated project's dependencies
        try:
            subprocess.run(
                ["uv", "sync"],
                cwd=project_dir,
                check=True,
                timeout=600,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            pytest.fail(
                f"uv sync failed for generated project ({model} + {dataset}) "
                f"-- likely a missing/incorrect dependency in generated pyproject.toml:\n"
                f"STDOUT: {e.stdout}\nSTDERR: {e.stderr}"
            )
        except subprocess.TimeoutExpired:
            pytest.fail(f"uv sync timed out for generated project ({model} + {dataset})")

        # 4. Run the generated project
        try:
            subprocess.run(
                ["uv", "run", "python", "main.py", "config.yaml"],
                cwd=project_dir,
                check=True,
                timeout=300,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            pytest.fail(
                f"Generated project failed to run ({model} + {dataset}):\nSTDOUT: {e.stdout}\nSTDERR: {e.stderr}"
            )
        except subprocess.TimeoutExpired:
            pytest.fail(f"Generated project timed out ({model} + {dataset})")
        finally:
            logging.shutdown()


def test_cli_main_routing(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(argv=[])

    assert exc_info.value.code == 2

    main(argv=["--version"])
    output = capsys.readouterr()

    assert output.out.startswith("Trainite, https://github.com/pytorch-ignite/trainite/\nVersion: ")

    with mock.patch("trainite.cli.main.run_interactive_mode") as mock_interactive:
        main(argv=["init"])
        mock_interactive.assert_called_once()

    with mock.patch("trainite.cli.main.init_project") as mock_init_project:
        main(
            argv=[
                "init",
                "--model",
                "rope-transformer",
                "basic-transformer",
                "--dataset",
                "string-reverse",
                "--trainer",
                "decoder-trainer",
                "dummy_path",
            ]
        )
        mock_init_project.assert_called_once()

    with mock.patch("trainite.cli.main.init_sky") as mock_init_sky:
        main(argv=["add:sky", "--force"])
        mock_init_sky.assert_called_once()


def test_import_without_dependencies() -> None:
    """
    Test that the trainite package and CLI main entrypoint can be imported
    successfully.
    """
    code = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'ignite', 'accelerate'):\n"
        "            raise ImportError(f'Blocked {name}')\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import trainite\n"
        "import trainite.cli.main\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        timeout=10,
        capture_output=True,
        text=True,
    )

    assert "is not a Python type" not in result.stderr


def test_duplicate_models_raises_error():
    with pytest.raises(ValueError, match="Duplicate model entries are not allowed"):
        Init(model=("rope-transformer", "rope-transformer"))


def test_init_with_sky_flag(tmp_path):
    project_dir = tmp_path / "sky-experiment"
    config = Init(project_dir=str(project_dir), sky=True)
    init_project(config)

    assert (project_dir / "sky.yaml").exists()

    sky_content = (project_dir / "sky.yaml").read_text()
    assert 'name: "sky-experiment"' in sky_content
    assert "uv sync" in sky_content

    pyproject_content = (project_dir / "pyproject.toml").read_text()
    assert "skypilot" in pyproject_content


def test_init_without_sky_flag_default(tmp_path):
    project_dir = tmp_path / "no-sky-experiment"
    config = Init(project_dir=str(project_dir), sky=False)
    init_project(config)

    assert not (project_dir / "sky.yaml").exists()

    pyproject_content = (project_dir / "pyproject.toml").read_text()
    assert "skypilot" not in pyproject_content


def test_generated_project_grid_search_logic() -> None:
    """Verifies that generated utils.py and main.py support parameter sweeping."""
    with tempfile.TemporaryDirectory() as temp_dir:
        project_dir = Path(temp_dir) / "sweep-test-project"

        subprocess.run(
            [
                sys.executable,
                "-m",
                "trainite.cli",
                "init",
                "--model",
                "rope-transformer",
                "--dataset",
                "counting",
                "--trainer",
                "decoder-trainer",
                str(project_dir),
            ],
            check=True,
        )

        generated_utils = (project_dir / "utils.py").read_text()
        generated_main = (project_dir / "main.py").read_text()

        assert "def load_grid_configs" in generated_utils
        assert "load_grid_configs" in generated_main


def _recreation_command(project_dir: Path) -> str:
    line = next(line for line in (project_dir / "README.md").read_text().splitlines() if "trainite init" in line)
    return line.lstrip("> ").strip()


def test_recreation_command_quotes_values_containing_spaces(tmp_path):
    project_dir = tmp_path / "quoted-experiment"
    init_project(Init(project_dir=str(project_dir), run_name="my great run", output_root="my outputs"))

    readme = (project_dir / "README.md").read_text()
    assert "Windows Command Prompt (`cmd.exe`)" in readme
    assert "replace single quotes around argument values with double quotes" in readme

    command = _recreation_command(project_dir)

    assert "--run-name 'my great run'" in command
    assert "--output-root 'my outputs'" in command


@pytest.mark.parametrize("run_name", ["", "plain_run"])
def test_recreation_command_leaves_simple_values_unquoted(tmp_path, run_name):
    project_dir = tmp_path / "plain-experiment"
    init_project(Init(project_dir=str(project_dir), run_name=run_name))

    readme = (project_dir / "README.md").read_text()
    assert "POSIX shell quoting" not in readme
    assert "Windows Command Prompt (`cmd.exe`)" not in readme

    command = _recreation_command(project_dir)

    if run_name:
        assert "--run-name plain_run" in command
    assert "'" not in command


def test_recreation_command_quoting_note_for_output_root(tmp_path):
    project_dir = tmp_path / "plain-project"
    init_project(Init(project_dir=str(project_dir), run_name="plain_run", output_root="my outputs"))

    readme = (project_dir / "README.md").read_text()
    assert "Windows Command Prompt (`cmd.exe`)" in readme


def test_recreation_command_is_replayable(tmp_path):
    source_dir = tmp_path / "replay-source"
    init_project(Init(project_dir=str(source_dir), run_name="my great run", output_root="my outputs"))

    # Drop the "trainite init <project-name>" prefix and replay the flags into a new directory.
    flags = shlex.split(_recreation_command(source_dir))[3:]
    replay_dir = tmp_path / "replayed"

    result = subprocess.run(
        [sys.executable, "-m", "trainite.cli", "init", *flags, str(replay_dir)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert "Unrecognized options" not in result.stdout + result.stderr
    assert (replay_dir / "config.yaml").exists()

    replayed_config = yaml.safe_load((replay_dir / "config.yaml").read_text())
    assert replayed_config["output"]["run_name"] == "my great run"
    assert replayed_config["output"]["root"] == "my outputs"


def test_primary_model_defaults_to_first_selected_model():
    config = Init(model=("rope-transformer", "basic-transformer"))

    assert config.primary_model == "rope-transformer"


def test_primary_model_not_in_selection_raises_error():
    with pytest.raises(ValueError, match="must be one of the selected models"):
        Init(model=("rope-transformer",), primary_model="basic-transformer")


def test_interactive_run_name_uses_non_first_primary_model(monkeypatch):
    models = ("rope-transformer", "basic-transformer")
    monkeypatch.setattr(init, "_prompt_multi_choice", Mock(return_value=list(models)))
    monkeypatch.setattr(
        init,
        "_prompt_choice",
        Mock(side_effect=["basic-transformer", DEFAULT_DATASET, DEFAULT_TRAINER]),
    )
    monkeypatch.setattr(init, "_prompt_text", lambda prompt, default, instruction=None: default)
    confirmation = Mock()
    confirmation.ask.return_value = False
    monkeypatch.setattr(init.questionary, "confirm", Mock(return_value=confirmation))
    generate_project = Mock()
    monkeypatch.setattr(init, "init_project", generate_project)

    init.run_interactive_mode()

    generate_project.assert_called_once()
    config = generate_project.call_args.args[0]
    assert config.model == models
    assert config.primary_model == "basic-transformer"
    assert config.run_name == "basic_transformer__string_reverse"


def test_primary_model_drives_generated_config(tmp_path):
    project_dir = tmp_path / "primary-model-experiment"
    config = Init(
        project_dir=str(project_dir),
        model=("rope-transformer", "basic-transformer"),
        primary_model="basic-transformer",
    )
    init_project(config)

    generated_config = yaml.safe_load((project_dir / "config.yaml").read_text())

    # The primary model drives config.yaml and the run name even though it is
    # not first in the selection.
    assert "basic_transformer" in generated_config["model"]["_target_"]
    assert generated_config["trainer"]["collate_fn"]["_target_"] == "trainer.CausalLMCollateFn"
    assert generated_config["loss"]["_target_"] == "trainer.CausalLMCrossEntropyLoss"
    assert generated_config["output"]["run_name"] == "basic_transformer__string_reverse"

    # Both selected models are still generated.
    assert (project_dir / "models/basic_transformer.py").exists()
    assert (project_dir / "models/rope_transformer.py").exists()
    assert "--primary-model basic-transformer" in (project_dir / "README.md").read_text()


@pytest.mark.parametrize(
    "implementation_symbol, expected_import",
    [
        ("Trainer", "from trainer import Trainer"),
        ("CustomTrainer", "from trainer import CustomTrainer as Trainer"),
    ],
)
def test_build_templates_rewrites_main_trainer_import(
    monkeypatch,
    implementation_symbol: str,
    expected_import: str,
) -> None:
    real_render_template = init._render_template

    def render_template(path: Path, replacements=()):
        if path == init.PROJECT_ROOT / "trainite/trainers/custom_trainer.py":
            return "class CustomTrainer:\n    pass\n"
        return real_render_template(path, replacements)

    monkeypatch.setattr(init, "_render_template", render_template)
    trainer_spec = TRAINER_SPECS[DEFAULT_TRAINER].model_copy(
        update={
            "implementation_path": Path("trainite/trainers/custom_trainer.py"),
            "implementation_symbol": implementation_symbol,
        }
    )
    dataset_spec = DATASET_SPECS[DEFAULT_DATASET]
    preprocessor_spec = (
        PREPROCESSOR_SPECS[dataset_spec.preprocessor_spec_name] if dataset_spec.preprocessor_spec_name else None
    )

    templates, _ = init._build_templates(
        [MODEL_SPECS[DEFAULT_MODEL]],
        dataset_spec,
        trainer_spec,
        preprocessor_spec,
        "demo",
    )

    main_py = templates["main.py"]
    assert "from config import ProjectConfig" in main_py.splitlines()
    assert expected_import in main_py.splitlines()
    assert "trainite." not in main_py
