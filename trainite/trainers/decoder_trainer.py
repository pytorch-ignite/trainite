import html
import logging
from typing import Any

from accelerate import Accelerator
import torch
from ignite.engine import Engine, Events
from ignite.handlers import DiskSaver
from ignite.handlers.clearml_logger import ClearMLSaver
from ignite.handlers.logger_utils import setup_clearml_logging, setup_tb_logging
from ignite.metrics import Accuracy, Loss, Metric, RunningAverage
from ignite.utils import setup_logger
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from trainite.config.base import ProjectConfig, TrainerConfig

from trainite.shared.utils import (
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
    return logits[mask], targets[mask]


class Trainer:
    """High-level training orchestrator for decoder-only language models.

    This class wires together PyTorch-Ignite engines with Hugging Face Accelerate
    for scalable, hardware-agnostic training:

    * **Hardware & Distributed (Accelerate)** – handles device placement (CUDA/MPS/CPU),
      multi-GPU Distributed Data Parallel (DDP), and Automatic Mixed Precision (AMP:
      ``float32``, ``fp16``, ``bf16``) without boilerplate.
    * **Engines (Ignite)** – ``self.trainer`` runs the training loop; ``self.train_evaluator``,
      ``self.val_evaluator``, and ``self.test_evaluator`` run evaluation.
    * **Metrics** – loss and token-accuracy are attached to each evaluator.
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

        self.criterion = instantiate(config.loss)
        self.ignore_index: int = getattr(self.criterion, "ignore_index", -100)
        self.requires_router_info = getattr(self.criterion, "requires_router_info", False)
        self.train_forward_kwargs = {"return_router_info": True} if self.requires_router_info else {}

        # Build tokenizer and train/val/test DataLoaders from config
        self.tokenizer = instantiate(config.preprocessor)
        train_loader, train_eval_loader, val_loader, test_loader = build_dataloaders(
            config.data,
            self.tokenizer,
            config.seed,
            collate_config=self.trainer_config.collate_fn,
            ignore_index=self.ignore_index,
        )
        self.model = build_model(
            config.model, self.device, vocab_size=self.tokenizer.vocab_size, pad_token_id=self.tokenizer.pad_token_id
        )
        self.optimizer = instantiate(config.optimizer, params=self.model.parameters())
        self.epochs: int = self.trainer_config.epochs
        self.grad_clip_norm: float | None = self.trainer_config.grad_clip_norm
        (
            self.inference_every_epochs,
            self.inference_num_samples,
            self.max_inference_new_tokens,
            self.inference_temperature,
        ) = self._read_inference_config()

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
            "trainer_metric_names": ["batch_loss"],
            "evaluator_metric_names": ["loss", "token_accuracy"],
        }
        self.exp_logger = None
        if self.accelerator.is_main_process:
            if config.logger == "clearml":
                self.exp_logger = setup_clearml_logging(
                    **logging_kwargs,
                    project_name=config.project_name,
                    task_name=self.run_dir.name,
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
        if (doc_mask := batch.get("doc_mask")) is not None:
            forward_kwargs["doc_mask"] = doc_mask.to(self.device)
        outputs = self.model(inputs, attention_mask=attention_mask, **forward_kwargs)
        logits = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
        loss = self.criterion(outputs, targets)

        self.accelerator.backward(loss)

        if self.grad_clip_norm is not None:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

        self.optimizer.step()
        return {
            "loss": loss.detach(),
            "logits": logits.detach(),
            "targets": targets.detach(),
        }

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
        logits = self.model(inputs, attention_mask=attention_mask)

        # Pad across processes along sequence dimension (dim=1) if variable lengths exist across ranks
        if self.accelerator.use_distributed:
            logits = self.accelerator.pad_across_processes(logits, dim=1, pad_index=0)
            targets = self.accelerator.pad_across_processes(targets, dim=1, pad_index=self.ignore_index)

        # Gather across all ranks and drop duplicated padding samples on the last batch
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
            "epoch=%s train_loss=%.4f train_token_acc=%.4f val_loss=%.4f val_token_acc=%.4f",
            epoch,
            train_metrics["loss"],
            train_metrics["token_accuracy"],
            val_metrics["loss"],
            val_metrics["token_accuracy"],
        )

    def run(self) -> None:
        self.logger.info("starting run in %s", self.run_dir)
        try:
            self.trainer.run(self.train_loader, max_epochs=self.epochs)

            if self.test_loader:
                self.test()
        finally:
            if self.exp_logger is not None:
                self.exp_logger.close()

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
            "Test results: loss=%.4f token_acc=%.4f",
            metrics["loss"],
            metrics["token_accuracy"],
        )

    def _attach_metrics(self) -> dict[str, Metric]:
        """Create and attach Ignite metrics to the trainer and evaluator engines.

        Metrics are attached once and updated automatically by Ignite after each
        iteration/epoch.  Three evaluators share the same metric definitions so
        results are stored under separate keys (``train_*``, ``val_*``, ``test_*``).

        ``RunningAverage`` computes a smoothed per-iteration loss for the training
        engine so that fluctuations between batches are dampened in the logs.

        ``Loss`` and ``Accuracy`` are epoch-level metrics computed over the full
        evaluation set.  Both use ``_flatten`` as their ``output_transform`` so they
        see only the non-ignored token positions.

        See: https://docs.pytorch.org/ignite/metrics.html
        """
        # Running average loss tracked per training iteration (logged in console)
        RunningAverage(output_transform=lambda output: output["loss"]).attach(self.trainer, "batch_loss")

        # Shared transform: flatten and filter out ignored positions for both metrics
        def transform_fn(output):
            return _flatten(output, ignore_index=self.ignore_index)

        # Evaluate language modeling with cross-entropy; router balancing is a training regularizer.
        eval_criterion = self.criterion.cross_entropy if self.requires_router_info else self.criterion
        metrics = {}
        for prefix, evaluator in [
            ("train", self.train_evaluator),
            ("val", self.val_evaluator),
            ("test", self.test_evaluator),
        ]:
            loss = Loss(eval_criterion, output_transform=transform_fn, device=self.device)
            token_acc = Accuracy(output_transform=transform_fn, device=self.device)

            loss.attach(evaluator, "loss")
            token_acc.attach(evaluator, "token_accuracy")

            metrics[f"{prefix}_loss"] = loss
            metrics[f"{prefix}_token_accuracy"] = token_acc

        return metrics

    def _read_inference_config(self) -> tuple[int | None, int, int, float | None]:
        """Validate and extract required decoder-specific inference fields from trainer config."""
        cfg = self.trainer_config
        fields = (
            "inference_every_epochs",
            "inference_num_samples",
            "max_inference_new_tokens",
            "inference_temperature",
        )
        if unknown := sorted(set(cfg.model_extra or {}) - set(fields)):
            raise ValueError(f"Unknown trainer config field(s): {', '.join(unknown)}")
        if missing := [name for name in fields if not hasattr(cfg, name)]:
            raise ValueError(f"Missing required decoder trainer config field(s): {', '.join(missing)}")

        every_epochs, num_samples, max_new_tokens, temperature = (getattr(cfg, name) for name in fields)
        for name, val in (
            ("inference_every_epochs", every_epochs),
            ("inference_num_samples", num_samples),
            ("max_inference_new_tokens", max_new_tokens),
        ):
            if (val is None and name != "inference_every_epochs") or (
                val is not None and (isinstance(val, bool) or not isinstance(val, int) or val <= 0)
            ):
                raise ValueError(f"'{name}' must be a positive integer, got {val!r}.")
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0
        ):
            raise ValueError(f"'inference_temperature' must be greater than 0, got {temperature!r}.")
        return every_epochs, num_samples, max_new_tokens, temperature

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

        sequences = self.generate(
            prompt_ids_list,
            max_new_tokens=self.max_inference_new_tokens,
            temperature=self.inference_temperature,
        )
        # Left-padding puts every generated token after the longest prompt
        new_tokens = sequences[:, max(t.numel() for t in prompt_ids_list) :]
        decoded_strs = [self.tokenizer.decode(tokens.tolist(), skip_special_tokens=True) for tokens in new_tokens]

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
        prompts: list[torch.Tensor],
        max_new_tokens: int,
        temperature: float | None = None,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Generate text token IDs from variable-length prompts.

        Left-pads ``prompts`` and builds the attention mask internally so every
        sequence in the batch ends at the same position and the newly generated
        tokens line up in a single column.

        Args:
            prompts: Prompt token ID tensors, each of shape ``(seq_len,)``.
            max_new_tokens: Maximum number of new tokens to generate.
            temperature: ``None`` for greedy decoding (argmax), or a positive
                value to sample from ``softmax(logits / temperature)``.
            num_samples: Sequences to generate per prompt. Rows are
                prompt-major: row ``i * num_samples + j`` is sample ``j`` of
                prompt ``i``. Samples only differ when ``temperature`` is set.
        Returns:
            Tensor containing the full token IDs (prompt + newly generated tokens)
            of shape (batch * num_samples, padded_prompt_len + new_tokens).
        """
        if temperature is not None and temperature <= 0:
            raise ValueError("temperature must be greater than 0")
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.eval()

        eos_id = self.tokenizer.eos_token_id
        pad_token_id = getattr(self.tokenizer, "pad_token_id", 0)

        # Left-pad so every row ends in the same column. Safe only for rotary
        # positions: absolute/sinusoidal embeddings indexed by slot need
        # right-padding or position_ids derived from the mask instead of slot index.
        expanded = [t for t in prompts for _ in range(num_samples)]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            expanded, batch_first=True, padding_value=pad_token_id, padding_side="left"
        ).to(self.device)
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [torch.ones_like(t, dtype=torch.long) for t in expanded],
            batch_first=True,
            padding_value=0,
            padding_side="left",
        ).to(self.device)

        device = self.device
        generated = input_ids

        for _ in range(max_new_tokens):
            logits = unwrapped_model(generated, attention_mask=attention_mask)
            # Take the logits at the last position — this is the prediction for the next token
            next_token_logits = logits[:, -1, :]
            # None -> greedy argmax; else sample from softmax(logits / temperature)
            if temperature is None:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token = torch.multinomial(torch.softmax(next_token_logits / temperature, dim=-1), num_samples=1)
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


class CausalLMCrossEntropyLoss(nn.CrossEntropyLoss):
    """Cross-entropy for logits with vocabulary in the last dimension."""

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return super().forward(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


class CausalLMCollateFn:
    """Collate causal-LM items with optional First-Fit Decreasing sequence packing.

    Contract:
        - ``pack=False``: left-pads ``input_ids``, ``attention_mask``, ``labels``.
        - ``pack=True``: bin-packs items up to ``max_seq_len`` (right-padded) and
          adds ``position_ids`` resetting from ``0`` per packed sequence plus a
          ``doc_mask`` (B, S, S) isolating attention within each sequence.
    """

    def __init__(
        self,
        tokenizer: Any,
        pack: bool = False,
        max_seq_len: int | None = None,
        ignore_index: int = -100,
    ) -> None:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = pad_id if pad_id is not None else 0
        self.ignore_index = ignore_index
        self.pack = pack
        self.max_seq_len = max_seq_len

    def __call__(self, batch: list[Any]) -> dict[str, torch.Tensor]:
        if not self.pack:
            return {
                "input_ids": pad_sequence(
                    [x.train_input_ids for x in batch],
                    batch_first=True,
                    padding_value=self.pad_token_id,
                    padding_side="left",
                ),
                "attention_mask": pad_sequence(
                    [x.attention_mask for x in batch],
                    batch_first=True,
                    padding_value=0,
                    padding_side="left",
                ),
                "labels": pad_sequence(
                    [x.train_label_ids for x in batch],
                    batch_first=True,
                    padding_value=self.ignore_index,
                    padding_side="left",
                ),
            }

        max_item_len = max(len(x.train_input_ids) for x in batch)
        if self.max_seq_len is not None and max_item_len > self.max_seq_len:
            raise ValueError(f"Item length {max_item_len} exceeds pack max_seq_len={self.max_seq_len}.")
        cap = self.max_seq_len if self.max_seq_len is not None else max_item_len

        bins: list[list[Any]] = []
        bin_lens: list[int] = []
        for item in sorted(batch, key=lambda x: len(x.train_input_ids), reverse=True):
            n = len(item.train_input_ids)
            for idx, used in enumerate(bin_lens):
                if used + n <= cap:
                    bins[idx].append(item)
                    bin_lens[idx] += n
                    break
            else:
                bins.append([item])
                bin_lens.append(n)

        pos_range = torch.arange(max_item_len, dtype=torch.long)
        position_ids = pad_sequence(
            [torch.cat([pos_range[: len(x.train_input_ids)] for x in b]) for b in bins],
            batch_first=True,
            padding_value=0,
        )
        # Documents start wherever position_ids resets, so this is the single mask derivation.
        doc_ids = (torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1).cumsum(-1)
        return {
            "input_ids": pad_sequence(
                [torch.cat([x.train_input_ids for x in b]) for b in bins],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [torch.cat([x.attention_mask for x in b]) for b in bins],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [torch.cat([x.train_label_ids for x in b]) for b in bins],
                batch_first=True,
                padding_value=self.ignore_index,
            ),
            "position_ids": position_ids,
            "doc_mask": doc_ids[:, :, None] == doc_ids[:, None, :],
        }
