import ast
import html
import json
import logging
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

from accelerate import Accelerator
import torch
import torch.nn.functional as F
from ignite.engine import Engine, Events
from ignite.handlers import DiskSaver
from ignite.handlers.clearml_logger import ClearMLSaver
from ignite.handlers.logger_utils import setup_clearml_logging, setup_tb_logging
from ignite.metrics import Accuracy, Loss, Metric, Perplexity, RunningAverage
from ignite.utils import setup_logger
from torch.utils.data import DataLoader

from config import (
    ProjectConfig,
    TrainerConfig,
)

from utils import (
    attach_early_stopping,
    attach_lr_scheduler,
    build_dataloaders,
    build_model,
    create_accelerator,
    create_run_dir,
    instantiate,
    setup_best_model_checkpoint,
    setup_console_logger,
    setup_training_checkpointing,
)


def _flatten(output: dict[str, torch.Tensor], ignore_index: int = -100) -> tuple[torch.Tensor, torch.Tensor]:
    """Reshape model output from (B, S, vocab) -> (B*S, vocab) and apply the ignore mask.

    PyTorch's ``CrossEntropyLoss`` and Ignite's ``Loss``/``Accuracy`` metrics
    expect a flat prediction tensor of shape (N, C) and a flat target tensor of
    shape (N,).  This helper:

    1. Flattens the logits and targets across the batch and sequence dimensions.
    2. Filters out positions where the target equals ``ignore_index`` (i.e. padding
       and prompt positions that should not contribute to the loss).

    Args:
        output: Dictionary with keys ``"logits"`` (B, S, vocab_size) and
                ``"targets"`` (B, S).
        ignore_index: Label value to exclude from metrics (default: -100, which
                      is PyTorch's default ``CrossEntropyLoss.ignore_index``).

    Returns:
        Tuple of (filtered_logits, filtered_targets) ready for loss/accuracy metrics.
    """
    logits = output["logits"].reshape(-1, output["logits"].size(-1))
    targets = output["targets"].reshape(-1)
    # Build a boolean mask that is True for every non-ignored position
    mask = targets != ignore_index
    # Ignite's Perplexity sums NLL over all tokens before normalizing. With fp16
    # logits that sum can overflow to inf even when the mean NLL is small.
    # Metrics are evaluation-only, so accumulate them in fp32.
    return logits[mask].float(), targets[mask]


class BitsPerByte(Metric):
    """Dataset-level bits per UTF-8 completion byte (NLL_nats / (bytes * ln 2))."""

    def __init__(self, ignore_index: int = -100, device: str | torch.device = "cpu") -> None:
        self.ignore_index = ignore_index
        self._total_nll = 0.0
        self._total_bytes = 0
        super().__init__(output_transform=lambda output: (output, output.get("target_bytes")), device=device)

    def reset(self) -> None:
        self._total_nll = 0.0
        self._total_bytes = 0

    def update(self, output: tuple[dict[str, torch.Tensor], torch.Tensor | None]) -> None:
        batch_output, target_bytes = output
        logits, targets = _flatten(batch_output, ignore_index=self.ignore_index)
        if targets.numel() == 0:
            return
        self._total_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
        if target_bytes is not None:
            self._total_bytes += int(target_bytes.sum().item())
        else:
            self._total_bytes += int(targets.numel())

    def compute(self) -> float:
        if self._total_bytes == 0:
            return 0.0
        return self._total_nll / (self._total_bytes * math.log(2.0))


def _truncate_completion(text: str) -> str:
    """Cut a generated body where it dedents into a new top-level statement."""
    if not text.strip():
        return ""
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith(("def ", "class ", "@", "#")):
            return "".join(lines[:i]).rstrip() + "\n"
    return text.rstrip() + "\n"


def _prompt_entry_point(prompt: str) -> str | None:
    """Return the function name defined by a prompt, or None if it does not parse."""
    try:
        tree = ast.parse(prompt)
    except (SyntaxError, ValueError, RecursionError):
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return None


def _compile_stats(prompt: str, completion: str, entry_point: str | None) -> tuple[bool, bool]:
    """Score a generated body without executing it.

    Returns ``(compiles, has_body)`` where ``has_body`` requires the prompted
    function to still exist with a statement beyond its docstring, so a model
    that emits nothing does not count as a success.
    """
    try:
        tree = ast.parse(prompt + completion)
        compile(tree, "<generated>", "exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False, False
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point
        ),
        None,
    )
    return True, function is not None and len(function.body) >= 2


def _strip_docstring(prompt: str) -> str:
    """Remove a HumanEval prompt's docstring, keeping imports and the signature.

    The result ends at the signature, so generation starts where the body belongs.
    Prompts without a parseable docstring are returned unchanged.
    """
    try:
        tree = ast.parse(prompt)
    except (SyntaxError, ValueError, RecursionError):
        return prompt
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
            continue
        doc = node.body[0]
        if not (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant) and isinstance(doc.value.value, str)):
            continue
        lines = prompt.splitlines(keepends=True)
        return "".join(lines[: doc.lineno - 1] + lines[doc.end_lineno :])
    return prompt


def _summarize_humaneval(result_path: Path) -> dict[str, float | int]:
    """Aggregate one-sample-per-task EvalPlus results into pass@1 rates.

    ``plus`` counts a task only when it also passed ``base``.
    """
    evaluations = json.loads(result_path.read_text())["eval"]
    total = len(evaluations)
    base_passed = sum(row[0]["base_status"] == "pass" for row in evaluations.values())
    plus_passed = sum(
        row[0]["base_status"] == "pass" and row[0]["plus_status"] == "pass" for row in evaluations.values()
    )
    return {
        "total": total,
        "base_passed": base_passed,
        "plus_passed": plus_passed,
        "base_pass_at_1": base_passed / total if total else (0.0 + 1e-8),
        "plus_pass_at_1": plus_passed / total if total else (0.0 + 1e-8),
    }


class Trainer:
    """High-level training orchestrator for decoder-only language models.

    This class wires together PyTorch-Ignite engines with Hugging Face Accelerate
    for scalable, hardware-agnostic training:

    * **Hardware & Distributed (Accelerate)** – handles device placement (CUDA/MPS/CPU),
      multi-GPU Distributed Data Parallel (DDP), and Automatic Mixed Precision (AMP:
      ``float32``, ``fp16``, ``bf16``) without boilerplate.
    * **Engines (Ignite)** – ``self.trainer`` runs the training loop; ``self.train_evaluator``,
      ``self.val_evaluator``, and ``self.test_evaluator`` run evaluation.
    * **Metrics** – cross-entropy, token accuracy and perplexity on each evaluator; training routing diagnostics.
    * **Learning-rate schedule** – linear warm-up + linear decay.
    * **Checkpointing** – last and best-model checkpoints saved to ``run_dir``.
    * **Early stopping** – halts training when validation loss stagnates.
    * **Experiment logging** – TensorBoard or ClearML depending on ``config.logger``.
    * **Inference logging** – optional qualitative sample generation every N epochs.

    Typical usage::

        config = load_config("config.yaml", ProjectConfig)
        trainer = Trainer(config)
        trainer.run()

    References:
    * PyTorch-Ignite: https://pytorch-ignite.ai/concepts/
    * Hugging Face Accelerate: https://huggingface.co/docs/accelerate/index
    """

    def __init__(self, config: ProjectConfig) -> None:
        self.logger: logging.Logger = setup_logger("trainer", level=logging.INFO)
        # Fix randomness for reproducibility across runs with the same seed
        torch.manual_seed(config.seed)
        self.config: ProjectConfig = config
        self.trainer_config: TrainerConfig = config.trainer

        # Setup Accelerate for device placement, mixed precision, and distributed training
        self.accelerator: Accelerator = create_accelerator(config)
        # Strip ordinal index for CPU (e.g. 'cpu:1' on rank 1) to prevent torch.load errors
        self.device: torch.device = (
            torch.device("cpu") if self.accelerator.device.type == "cpu" else self.accelerator.device
        )

        # Build tokenizer from config; dataset-aware preprocessors (e.g. the BPE
        # tokenizer) train on the raw corpus, others ignore the injected arguments.
        dataset_config = config.data.dataset if hasattr(config.data, "dataset") else config.data.train.dataset
        self.tokenizer = instantiate(
            config.preprocessor,
            dataset_path=dataset_config.path,
            split=getattr(dataset_config, "split", "train"),
        )
        self.criterion = instantiate(config.loss)
        self.ignore_index: int = getattr(self.criterion, "ignore_index", -100)
        self.requires_hnet_info = getattr(self.criterion, "requires_hnet_info", False)
        self.train_forward_kwargs = {"return_routing_info": True} if self.requires_hnet_info else {}
        if self.trainer_config.pack and any(
            s.get("block_type") == "mamba2" for s in getattr(config.model, "stages", None) or []
        ):
            raise ValueError("Mamba2 stages do not isolate packed documents; set trainer.pack=false")

        # Build train/val/test DataLoaders from the data config
        train_loader, train_eval_loader, val_loader, test_loader = build_dataloaders(
            config.data,
            self.tokenizer,
            config.seed,
            collate_fn_target=config.model.collate_fn_target,
            pack=self.trainer_config.pack,
            pack_max_seq_len=self.trainer_config.pack_max_seq_len,
            ignore_index=self.ignore_index,
        )
        self.model = build_model(
            config.model, self.device, vocab_size=len(self.tokenizer), pad_token_id=self.tokenizer.pad_token_id
        )
        self.optimizer = instantiate(config.optimizer, params=self.model.parameters())
        self.epochs: int = self.trainer_config.epochs
        self.grad_clip_norm: float | None = getattr(self.trainer_config, "grad_clip_norm", None)
        self.inference_every_epochs = self.trainer_config.inference_every_epochs
        self.inference_num_samples = self.trainer_config.inference_num_samples
        self.max_inference_new_tokens = self.trainer_config.max_inference_new_tokens
        self.benchmark_every_epochs = self.trainer_config.benchmark_every_epochs
        self.benchmark_num_samples = self.trainer_config.benchmark_num_samples
        self.max_benchmark_new_tokens = self.trainer_config.max_benchmark_new_tokens
        self.humaneval_enabled = self.trainer_config.humaneval_enabled
        self.humaneval_max_new_tokens = self.trainer_config.humaneval_max_new_tokens
        self.humaneval_batch_size = self.trainer_config.humaneval_batch_size
        self.humaneval_strip_docstrings = self.trainer_config.humaneval_strip_docstrings
        self.humaneval_truncate_at_top_level = self.trainer_config.humaneval_truncate_at_top_level

        # Prepare components for distributed execution and mixed precision
        (
            self.model,
            self.optimizer,
            self.train_loader,
            prepared_train_eval_loader,
            self.val_loader,
            self.test_loader,
        ) = self.accelerator.prepare(
            self.model,
            self.optimizer,
            train_loader,
            train_eval_loader,
            val_loader,
            test_loader,
        )
        self.train_eval_loader = prepared_train_eval_loader or self.train_loader

        self.total_iters: int = len(self.train_loader) * self.epochs
        self.trainer = Engine(self._train_step)
        self.train_evaluator = Engine(self._eval_step)
        self.val_evaluator = Engine(self._eval_step)
        self.test_evaluator = Engine(self._eval_step)
        self.metrics: dict = self._attach_metrics()

        # Run evaluations at the end of each epoch to log training and validation metrics
        self.trainer.add_event_handler(Events.EPOCH_COMPLETED, self._run_evaluations)

        # Create run directory on rank 0 and broadcast to all ranks
        self.run_dir = create_run_dir(config, self.accelerator)

        # Attach loggers for console
        self.logger = setup_console_logger(
            self.run_dir, self.trainer, self.trainer_config.log_every_steps, self.optimizer
        )

        # Attach learning rate scheduler
        attach_lr_scheduler(self.trainer, self.optimizer, self.total_iters, config.optimizer.lr)

        # Attach early stopping
        if self.trainer_config.early_stopping_patience is not None:
            attach_early_stopping(self.val_evaluator, self.trainer, self.trainer_config.early_stopping_patience)

        # Define validation scoring function for best model
        def score_function(engine_val):
            loss = engine_val.state.metrics["loss"]
            return -loss

        evaluators = {"training": self.train_evaluator, "validation": self.val_evaluator}
        if self.test_loader:
            evaluators["testing"] = self.test_evaluator

        logging_kwargs = {
            "trainer": self.trainer,
            "optimizers": self.optimizer,
            "evaluators": evaluators,
            "log_every_iters": self.trainer_config.log_every_steps,
            "trainer_metric_names": self.trainer_metric_names,
            "evaluator_metric_names": ["loss", "bpb", "token_accuracy", "perplexity"],
        }
        self.exp_logger = None
        if self.accelerator.is_main_process:
            if config.logger == "clearml":
                self.exp_logger = setup_clearml_logging(
                    **logging_kwargs,
                    project_name=config.project_name,
                    task_name=self.run_dir.parent.name + "_" + self.run_dir.name,
                    auto_connect_frameworks={"pytorch": False},
                )
                self.exp_logger.get_task().upload_artifact(
                    name="config.yaml", artifact_object=str(self.run_dir / "config.yaml")
                )
            else:
                self.exp_logger = setup_tb_logging(
                    output_path=str(self.run_dir / "tensorboard"),
                    **logging_kwargs,
                )

        # Setup save handler and checkpointing on main process only
        if self.accelerator.is_main_process:
            if config.logger == "clearml":
                # Keep local checkpoints in run_dir; ClearML uses its configured output_uri for optional uploads.
                save_handler = ClearMLSaver(
                    logger=self.exp_logger,
                    dirname=str(self.run_dir),
                    output_uri=True,
                    require_empty=False,
                )
            else:
                save_handler = DiskSaver(dirname=str(self.run_dir), require_empty=False)

            # Unwrap model before checkpointing to save clean weights without distributed ('module.') prefixes
            unwrapped_model: torch.nn.Module = self.accelerator.unwrap_model(self.model)
            self.best_checkpoint = setup_best_model_checkpoint(
                self.trainer,
                self.val_evaluator,
                {"model": unwrapped_model, "optimizer": self.optimizer},
                save_handler,
                score_function=score_function,
                score_name="val_loss",
            )
            self.last_checkpoint = setup_training_checkpointing(
                self.trainer,
                {"model": unwrapped_model, "optimizer": self.optimizer},
                save_handler,
            )
        else:
            self.best_checkpoint = None
            self.last_checkpoint = None
        # Attach inference logger if inference logging is enabled
        if self.inference_every_epochs is not None:
            self.attach_inference_logger()
        # Attach compile-only benchmark if enabled
        if self.benchmark_every_epochs is not None:
            self.trainer.add_event_handler(
                Events.EPOCH_COMPLETED(every=self.benchmark_every_epochs), self._run_benchmark
            )

    def _train_step(self, engine: Engine, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run a single training iteration: forward pass, loss, backward, optimizer step.

        This is the function passed to the Ignite training ``Engine``.  Ignite calls it
        once per batch and stores the returned dict as ``engine.state.output``, which
        the attached metrics and loggers then read.

        ``set_to_none=True`` in ``zero_grad`` frees gradient memory instead of filling
        it with zeros, which is slightly faster and uses less memory.

        ``accelerator.backward(loss)`` and ``accelerator.clip_grad_norm_`` handle loss
        scaling and gradient synchronization across distributed processes.

        The tensors in the returned dict are ``detach()``-ed so that the compute graph
        is released before they are consumed by metrics or loggers.

        See: https://docs.pytorch.org/ignite/generated/ignite.engine.engine.Engine.html
        """
        self.model.train()
        inputs = batch["input_ids"].to(self.device)
        targets = batch["labels"].to(self.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        self.optimizer.zero_grad(set_to_none=True)
        forward_kwargs = dict(self.train_forward_kwargs)
        if (position_ids := batch.get("position_ids")) is not None:
            forward_kwargs["position_ids"] = position_ids.to(self.device)
        outputs = self.model(inputs, attention_mask=attention_mask, **forward_kwargs)
        logits = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
        loss = self.criterion(outputs, targets)

        self.accelerator.backward(loss)

        if self.grad_clip_norm is not None:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

        self.optimizer.step()
        result = {
            "loss": loss.detach(),
            "logits": logits.detach(),
            "targets": targets.detach(),
        }
        if self.requires_hnet_info:
            routing_stats = outputs[1].detach()
            ratio_loss = routing_stats[:, 0].mean()
            result["lm_loss"] = result["loss"] - self.criterion.ratio_loss_coef * ratio_loss
            result["ratio_loss"] = ratio_loss
            result["hnet_stats"] = routing_stats
        return result

    @torch.no_grad()
    def _eval_step(self, engine: Engine, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run a single evaluation iteration: forward pass only, no gradient tracking.

        ``@torch.no_grad()`` disables gradient computation for the duration of this
        call, reducing memory usage and speeding up evaluation.

        ``loss`` is intentionally absent from the returned dict: the Ignite ``Loss``
        metric recomputes it internally via its ``output_transform`` (``_flatten``),
        ensuring the metric accumulates correctly over the full evaluation set rather
        than averaging pre-computed batch losses.

        See: https://docs.pytorch.org/ignite/generated/ignite.engine.engine.Engine.html
        """
        self.model.eval()
        inputs = batch["input_ids"].to(self.device)
        targets = batch["labels"].to(self.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        target_bytes = batch.get("target_bytes")
        if target_bytes is not None:
            target_bytes = target_bytes.to(self.device)
        logits = self.model(inputs, attention_mask=attention_mask)

        # Pad across processes along sequence dimension (dim=1) if variable lengths exist across ranks
        if self.accelerator.use_distributed:
            logits = self.accelerator.pad_across_processes(logits, dim=1, pad_index=0)
            targets = self.accelerator.pad_across_processes(targets, dim=1, pad_index=self.ignore_index)

        # Gather across all ranks and drop duplicated padding samples on the last batch
        if target_bytes is not None:
            logits, targets, target_bytes = self.accelerator.gather_for_metrics((logits, targets, target_bytes))
            return {"logits": logits, "targets": targets, "target_bytes": target_bytes}
        logits, targets = self.accelerator.gather_for_metrics((logits, targets))
        return {"logits": logits, "targets": targets}

    def _run_evaluations(self, engine: Engine) -> None:
        """Evaluate on the training and validation sets at the end of each epoch.

        Triggered by ``Events.EPOCH_COMPLETED`` on the training engine.

        The train evaluator is run with ``epoch_length=min(train, val)`` so that
        the number of batches evaluated matches the validation set size.  This keeps
        train and validation metrics comparable without running a full pass over the
        (potentially much larger) training set every epoch.
        """
        self.logger.info("Evaluating on training set...")
        self.train_evaluator.run(
            self.train_eval_loader, epoch_length=min(len(self.train_eval_loader), len(self.val_loader))
        )
        train_metrics = self.train_evaluator.state.metrics
        epoch = engine.state.epoch

        self.logger.info("Evaluating on validation set...")
        self.val_evaluator.run(self.val_loader)
        val_metrics = self.val_evaluator.state.metrics
        self.logger.info(
            "epoch=%s train_loss=%.4f train_bpb=%.4f train_token_acc=%.4f train_ppl=%.4f "
            "val_loss=%.4f val_bpb=%.4f val_token_acc=%.4f val_ppl=%.4f",
            epoch,
            train_metrics["loss"],
            train_metrics["bpb"],
            train_metrics["token_accuracy"],
            train_metrics["perplexity"],
            val_metrics["loss"],
            val_metrics["bpb"],
            val_metrics["token_accuracy"],
            val_metrics["perplexity"],
        )
        if self.requires_hnet_info:
            for name in ("lm_loss", "ratio_loss"):
                self.logger.info("%s=%.4f", name, engine.state.metrics[name])
            model = self.accelerator.unwrap_model(self.model)
            for stage in range(model.num_stages):
                rate = engine.state.metrics[f"hnet/stage_{stage}/boundary_rate"]
                prob = engine.state.metrics[f"hnet/stage_{stage}/mean_prob"]
                compression = (1.0 / rate) if rate > 0 else 0.0
                self.logger.info(
                    "hnet/stage_%d boundary_rate=%.4f (%.2fx compression) mean_prob=%.4f",
                    stage,
                    rate,
                    compression,
                    prob,
                )

    def _generate_text(self, prompts: list[torch.Tensor], max_new_tokens: int) -> list[str]:
        """Greedily complete left-padded prompts and decode only the new tokens."""
        pad_token_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
        input_ids = (
            torch.nn.utils.rnn.pad_sequence(
                [ids.flip(0) for ids in prompts], batch_first=True, padding_value=pad_token_id
            )
            .flip(1)
            .to(self.device)
        )
        attention_mask = (
            torch.nn.utils.rnn.pad_sequence(
                [torch.ones_like(ids, dtype=torch.long).flip(0) for ids in prompts],
                batch_first=True,
                padding_value=0,
            )
            .flip(1)
            .to(self.device)
        )
        sequences = self.generate(input_ids=input_ids, max_new_tokens=max_new_tokens, attention_mask=attention_mask)
        return [
            self.tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
            for tokens in sequences[:, input_ids.shape[1] :]
        ]

    def _log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.exp_logger is None:
            return
        if self.config.logger == "clearml":
            title, _, series = tag.partition("/")
            self.exp_logger.get_task().get_logger().report_scalar(title, series, value, step)
        else:
            self.exp_logger.writer.add_scalar(tag, value, global_step=step)

    def _run_benchmark(self, engine: Engine) -> None:
        """Greedily complete fixed validation prompts and score the generated bodies.

        Prompts use evenly spaced, deterministic dataset indices so every run
        compares the same inputs. ``compile`` never executes generated code.
        """
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            dataset = self.val_loader.dataset
            size = len(dataset)  # type: ignore[arg-type]
            num_samples = min(self.benchmark_num_samples, size)
            indices = [round(i * (size - 1) / max(num_samples - 1, 1)) for i in range(num_samples)]
            items = [dataset[i] for i in indices]

            completions = [
                _truncate_completion(text)
                for text in self._generate_text([item.eval_input_ids for item in items], self.max_benchmark_new_tokens)
            ]
            scores = [
                _compile_stats(item.source, completion, _prompt_entry_point(item.source))
                for item, completion in zip(items, completions)
            ]
            compile_rate = sum(compiles for compiles, _ in scores) / num_samples
            body_rate = sum(has_body for _, has_body in scores) / num_samples
            self._log_scalar("bench/compile_rate", compile_rate, engine.state.epoch)
            self._log_scalar("bench/body_rate", body_rate, engine.state.epoch)
            self.logger.info("epoch=%s bench_compile=%.2f bench_body=%.2f", engine.state.epoch, compile_rate, body_rate)
        self.accelerator.wait_for_everyone()

    def _run_humaneval(self) -> None:
        """Solve HumanEval+ mini and score it with EvalPlus' official evaluator.

        Runs once after the best checkpoint is restored. EvalPlus executes
        generated code in subprocesses with timeouts, but this is not a security
        sandbox, so only use it with trusted models and data.

        With ``humaneval_strip_docstrings`` enabled the same problems are solved a
        second time with the docstring removed from the prompt. A large drop means
        the model reads docstrings; no drop means it ignores them, which is the
        failure mode to watch for after training mostly on bare signatures.
        """
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return

        from evalplus.data import get_human_eval_plus  # pyrefly: ignore[missing-import]

        if sys.platform == "darwin":
            # EvalPlus' RLIMIT_AS guard raises "current limit exceeds maximum
            # limit" on macOS; -1 skips the rlimit calls, not the subprocesses.
            os.environ["EVALPLUS_MAX_MEMORY_BYTES"] = "-1"

        problems = get_human_eval_plus(mini=True)
        native = self._evaluate_humaneval(problems, lambda problem: problem["prompt"], "")
        if not self.humaneval_strip_docstrings:
            return

        stripped = self._evaluate_humaneval(problems, lambda problem: _strip_docstring(problem["prompt"]), "_nodoc")
        gap = native["base_pass_at_1"] - stripped["base_pass_at_1"]
        self.logger.info(
            "HumanEval+ (mini) docstring dependency: base %.4f -> %.4f without docstrings (gap %.4f)",
            native["base_pass_at_1"],
            stripped["base_pass_at_1"],
            gap,
        )
        self._log_scalar("humaneval/docstring_gap", gap, self.trainer.state.iteration)

    def _evaluate_humaneval(
        self,
        problems: dict[str, dict[str, str]],
        prompt_for: Callable[[dict[str, str]], str],
        tag: str,
    ) -> dict[str, float | int]:
        """Generate, score and log one HumanEval+ mini pass under ``tag``."""
        from evalplus.evaluate import evaluate  # pyrefly: ignore[missing-import]

        dataset_config = getattr(self.config.data, "dataset", None) or self.config.data.train.dataset
        max_length = getattr(dataset_config, "max_length", 512)

        items = list(problems.items())
        completions: dict[str, str] = {}
        for start in range(0, len(items), self.humaneval_batch_size):
            batch = []
            for task_id, problem in items[start : start + self.humaneval_batch_size]:
                prompt_ids = torch.tensor(
                    self.tokenizer.encode(prompt_for(problem), add_special_tokens=False),
                    device=self.device,
                )
                if prompt_ids.numel() >= max_length:
                    completions[task_id] = ""
                else:
                    batch.append((task_id, prompt_ids))
            if not batch:
                continue

            max_new_tokens = min(
                self.humaneval_max_new_tokens,
                max_length - max(prompt_ids.numel() for _, prompt_ids in batch),
            )
            texts = self._generate_text([prompt_ids for _, prompt_ids in batch], max_new_tokens)
            for (task_id, _), text in zip(batch, texts):
                completions[task_id] = _truncate_completion(text) if self.humaneval_truncate_at_top_level else text

            done = min(start + self.humaneval_batch_size, len(items))
            if done % 20 < self.humaneval_batch_size:
                self.logger.info("HumanEval%s: generated %d/%d", tag, done, len(items))

        samples_path = self.run_dir / f"humaneval_samples{tag}.jsonl"
        samples_path.write_text(
            "\n".join(json.dumps({"task_id": task_id, "completion": completions[task_id]}) for task_id in problems)
            + "\n"
        )
        result_path = Path(str(samples_path).replace(".jsonl", "_eval_results.json"))
        result_path.unlink(missing_ok=True)

        self.logger.info("Evaluating %d HumanEval+ mini samples%s...", len(problems), tag)
        evaluate(dataset="humaneval", samples=str(samples_path), mini=True, i_just_wanna_run=True)

        summary = _summarize_humaneval(result_path)
        self.logger.info(
            "HumanEval+ (mini)%s: base pass@1=%.4f (%d/%d), plus pass@1=%.4f (%d/%d)",
            tag,
            summary["base_pass_at_1"],
            summary["base_passed"],
            summary["total"],
            summary["plus_pass_at_1"],
            summary["plus_passed"],
            summary["total"],
        )
        self._log_scalar(f"humaneval{tag}/base_pass_at_1", summary["base_pass_at_1"], self.trainer.state.iteration)
        self._log_scalar(f"humaneval{tag}/plus_pass_at_1", summary["plus_pass_at_1"], self.trainer.state.iteration)
        return summary

    def run(self) -> None:
        self.logger.info("starting run in %s", self.run_dir)
        try:
            self.trainer.run(self.train_loader, max_epochs=self.epochs)

            if self.test_loader:
                self.test()
        finally:
            self._upload_checkpoints()
            if self.exp_logger is not None:
                self.exp_logger.close()

    def _upload_checkpoints(self) -> None:
        """Upload the final checkpoints once, after training has stopped."""
        if self.config.logger != "clearml" or self.exp_logger is None:
            return
        if not self.accelerator.is_main_process:
            return

        for name in ("best.pt", "last.pt"):
            checkpoint = self.run_dir / name
            if not checkpoint.exists():
                continue

            try:
                self.exp_logger.get_task().upload_artifact(
                    checkpoint.name,
                    artifact_object=str(checkpoint),
                    wait_on_upload=True,
                )
            except Exception:
                self.logger.exception("ClearML upload failed; checkpoint kept at %s", checkpoint)

    def test(self, test_loader: DataLoader | None = None) -> None:
        loader = test_loader or self.test_loader
        if loader is None:
            self.logger.warning("No test loader provided. Skipping testing.")
            return

        self.accelerator.wait_for_everyone()
        # Load best model if available
        checkpoint_handler = self.best_checkpoint
        checkpoint_path = None
        if checkpoint_handler and checkpoint_handler.last_checkpoint:
            checkpoint_path = checkpoint_handler.last_checkpoint
        elif (self.run_dir / "best.pt").exists():
            checkpoint_path = self.run_dir / "best.pt"

        if checkpoint_path is not None:
            self.logger.info("Loading best model for testing from %s", checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            unwrapped_model: torch.nn.Module = self.accelerator.unwrap_model(self.model)
            unwrapped_model.load_state_dict(checkpoint["model"])
        else:
            self.logger.warning("No best model checkpoint found. Using current model for testing.")

        self.logger.info("Running testing...")
        self.test_evaluator.run(loader)
        metrics = self.test_evaluator.state.metrics
        self.logger.info(
            "Test results: loss=%.4f bpb=%.4f token_acc=%.4f perplexity=%.4f",
            metrics["loss"],
            metrics["bpb"],
            metrics["token_accuracy"],
            metrics["perplexity"],
        )

        if self.humaneval_enabled:
            self.logger.info("Running HumanEval+ (mini)...")
            self._run_humaneval()

    def _attach_metrics(self) -> dict[str, Metric]:
        """Create and attach Ignite metrics to the trainer and evaluator engines.

        Metrics are attached once and updated automatically by Ignite after each
        iteration/epoch.  Three evaluators share the same metric definitions so
        results are stored under separate keys (``train_*``, ``val_*``, ``test_*``).

        ``RunningAverage`` computes a smoothed per-iteration loss for the training
        engine so that fluctuations between batches are dampened in the logs.

        ``Loss`` and ``Accuracy`` are epoch-level metrics computed over the full
        evaluation set. Both use ``_flatten`` as their ``output_transform`` so they
        see only non-ignored token positions. Perplexity is exp of the
        token-weighted cross-entropy.

        See: https://docs.pytorch.org/ignite/metrics.html
        """
        # Running average loss tracked per training iteration (logged in console)
        RunningAverage(output_transform=lambda output: output["loss"]).attach(self.trainer, "batch_loss")
        self.trainer_metric_names = ["batch_loss"]
        if self.requires_hnet_info:
            for name in ("lm_loss", "ratio_loss"):
                RunningAverage(output_transform=lambda output, key=name: output[key]).attach(self.trainer, name)
                self.trainer_metric_names.append(name)
            model = self.accelerator.unwrap_model(self.model)
            for stage in range(model.num_stages):
                for col, metric_suffix in ((1, "boundary_rate"), (2, "mean_prob")):
                    name = f"hnet/stage_{stage}/{metric_suffix}"
                    RunningAverage(output_transform=lambda output, s=stage, c=col: output["hnet_stats"][s, c]).attach(
                        self.trainer, name
                    )
                    self.trainer_metric_names.append(name)

        # Shared transform: flatten and filter out ignored positions for both metrics
        def transform_fn(output):
            return _flatten(output, ignore_index=self.ignore_index)

        # Evaluate language modeling with cross-entropy; chunking ratio loss is a training regularizer.
        eval_criterion = self.criterion.cross_entropy if self.requires_hnet_info else self.criterion
        metrics = {}
        for prefix, evaluator in [
            ("train", self.train_evaluator),
            ("val", self.val_evaluator),
            ("test", self.test_evaluator),
        ]:
            loss = Loss(eval_criterion, output_transform=transform_fn, device=self.device)
            bpb = BitsPerByte(ignore_index=self.ignore_index, device=self.device)
            token_acc = Accuracy(output_transform=transform_fn, device=self.device)

            loss.attach(evaluator, "loss")
            bpb.attach(evaluator, "bpb")
            token_acc.attach(evaluator, "token_accuracy")
            perplexity = Perplexity(output_transform=transform_fn, device=self.device, ignore_index=self.ignore_index)
            perplexity.attach(evaluator, "perplexity")

            metrics[f"{prefix}_loss"] = loss
            metrics[f"{prefix}_bpb"] = bpb
            metrics[f"{prefix}_token_accuracy"] = token_acc
            metrics[f"{prefix}_perplexity"] = perplexity

        return metrics

    def attach_inference_logger(self) -> None:
        """Register the qualitative inference handler to run every N epochs.

        ``Events.EPOCH_COMPLETED(every=N)`` is Ignite's event-filter syntax: it fires
        the handler only on epochs that are a multiple of N, rather than every epoch.
        The handler runs ``_log_inference`` on both the training and validation loaders
        so you can compare model outputs on seen and unseen samples side by side.
        """
        for loader, name in ((self.train_loader, "Train"), (self.val_loader, "Val")):
            self.trainer.add_event_handler(
                Events.EPOCH_COMPLETED(every=self.inference_every_epochs),
                self._log_inference,
                loader,
                name,
            )

    def _log_text(self, tag: str, text: str, step: int) -> None:
        if self.exp_logger is None:
            return
        # Both backends escape HTML/text in the caller; clearml uses report_text, TB uses markdown.
        if self.config.logger == "clearml":
            self.exp_logger.report_text(f"[{tag}] Step {step}:\n{text}")
        else:
            self.exp_logger.writer.add_text(tag, text, global_step=step)

    def _log_inference(self, engine: Engine, loader: DataLoader, name: str) -> None:
        if not self.accelerator.is_main_process:
            return
        self.logger.info(f"Epoch {engine.state.epoch}: Running inference on {name} samples...")

        dataset = loader.dataset
        total_samples = len(dataset)  # type: ignore
        num_samples = min(self.inference_num_samples, total_samples)

        # Read generation prompts straight off the DatapointModel contract.
        prompt_ids_list: list[torch.Tensor] = []
        targets: list[str] = []
        sources: list[str] = []
        for i in range(num_samples):
            item = dataset[i]
            source = item.source
            target = item.target

            input_ids = item.eval_input_ids
            prompt_ids_list.append(input_ids)
            targets.append(target)
            sources.append(source)
        self.model.eval()

        # NOTE: this is safe for the default model because it uses rotary
        # (relative) positions, where shifting the whole prompt right by the
        # pad width preserves the distances between real tokens and the padding
        # is masked out of attention. If you swap in a model with absolute or
        # sinusoidal position embeddings indexed by slot, left-padding will
        # offset every real token's position and silently degrade generation --
        # you would then need to right-pad, or derive position_ids from the
        # attention mask instead of using the raw slot index.
        decoded_strs = self._generate_text(prompt_ids_list, self.max_inference_new_tokens)

        for idx, (source, target, prediction) in enumerate(zip(sources, targets, decoded_strs), 1):
            self.logger.info(
                "    Sample %d | Prompt: %r | Target: %r | Prediction: %r",
                idx,
                source,
                target,
                prediction,
            )

        lines = []
        for idx, (source, target, prediction) in enumerate(zip(sources, targets, decoded_strs), 1):
            lines.append(f"Sample {idx}")
            for key, val in [("Prompt", source), ("Target", target), ("Prediction", prediction)]:
                # Escape markup so TB markdown / clearml console don't swallow <, >, & in outputs.
                val = html.escape(val.strip() or "(empty)", quote=False)
                lines.append(f"  {key}:     {val}")
            lines.append("")
        name_map = {"Train": "training", "Val": "validation", "Test": "testing"}
        tag = f"inference/{name_map.get(name, name.lower())}"
        self._log_text(tag, "\n".join(lines), engine.state.iteration)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Generate text token IDs from prompt input_ids.

        Expects a pre-padded tensor (B, S). The caller is responsible for
        left-padding and providing an attention mask before calling this method.

        Args:
            input_ids: Prompt token IDs of shape (batch, seq_len).
            max_new_tokens: Maximum number of new tokens to generate.
            attention_mask: Optional attention mask of shape (batch, seq_len).
        Returns:
            Tensor containing the full token IDs (prompt + newly generated tokens)
            of shape (batch, prompt_len + new_tokens).
        """
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.eval()

        eos_id = self.tokenizer.eos_token_id

        device = self.device
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            with self.accelerator.autocast():
                logits = unwrapped_model(generated, attention_mask=attention_mask)
            # Take the logits at the last position — this is the prediction for the next token
            next_token_logits = logits[:, -1, :]
            # Greedy decoding: pick the highest-probability token at each step
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            if eos_id is not None:
                # If a sequence already ended (last token is EOS), keep emitting EOS
                # so the sequence stays frozen while other sequences in the batch finish
                eos_mask = generated[:, -1:].eq(eos_id)
                next_token = torch.where(eos_mask, torch.tensor(eos_id, device=device), next_token)
            generated = torch.cat([generated, next_token], dim=-1)

            # Extend the attention mask by one column for the newly appended token
            next_mask = torch.ones(
                (attention_mask.shape[0], 1),
                dtype=attention_mask.dtype,
                device=device,
            )

            # Once a sequence has emitted EOS we keep re-emitting it (above) and
            # mask the appended token out of attention, so a finished sequence
            # stays frozen while the rest of the batch keeps generating.
            if eos_id is not None:
                already_ended = generated[:, -2:-1].eq(eos_id)
                next_mask = torch.where(
                    already_ended,
                    torch.tensor(0, dtype=attention_mask.dtype, device=device),
                    next_mask,
                )
            attention_mask = torch.cat([attention_mask, next_mask], dim=-1)

            # Stop early if every sequence in the batch has produced EOS
            if eos_id is not None and generated[:, -1].eq(eos_id).all():
                break

        return generated
