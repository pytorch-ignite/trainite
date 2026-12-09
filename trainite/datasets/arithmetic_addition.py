from __future__ import annotations

import random
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict
from torch.utils.data import Dataset


class ArithmeticAdditionDataset(Dataset):
    def __init__(
        self,
        size: int = 10000,
        min_digits: int = 2,
        max_digits: int = 4,
        seed: int = 42,
        reverse_digits: bool = False,
        pad_to_width: bool = False,
        allow_duplicates: bool = False,
    ):
        if min_digits <= 0 or max_digits < min_digits:
            raise ValueError("Invalid operand digit range")
        if pad_to_width and reverse_digits:
            raise ValueError("pad_to_width and reverse_digits are separate formats; pick one")
        if size <= 0:
            raise ValueError("size must be positive")

        self.size = size
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.seed = seed
        self.reverse_digits = reverse_digits
        self.pad_to_width = pad_to_width
        self.allow_duplicates = allow_duplicates
        self.samples = self._generate_samples(size, seed)

    def _generate_samples(self, count: int, seed: int) -> list[dict[str, object]]:
        rng = random.Random(seed)
        samples: list[dict[str, object]] = []
        seen_sources: set[str] = set()

        digit_choices = list(range(self.min_digits, self.max_digits + 1))
        # Exact count of integers for each digit length (10**(d-1)..10**d - 1).
        digit_weights = [9 * 10 ** (d - 1) for d in digit_choices]
        possible_values = sum(digit_weights)
        if not self.allow_duplicates and count > possible_values**2:
            raise ValueError(
                f"Cannot generate {count} unique problems with "
                f"{self.min_digits}-{self.max_digits} digits; only "
                f"{possible_values**2} pairs exist."
            )

        max_attempts = max(10_000, count * 100)
        attempts = 0
        while len(samples) < count:
            attempts += 1
            if not self.allow_duplicates and attempts > max_attempts:
                raise RuntimeError(
                    f"Gave up after {max_attempts} attempts with {len(samples)}/{count} unique problems."
                )

            digits_a, digits_b = rng.choices(digit_choices, weights=digit_weights, k=2)

            a = rng.randint(10 ** (digits_a - 1), 10**digits_a - 1)
            b = rng.randint(10 ** (digits_b - 1), 10**digits_b - 1)

            original_source = f"{a}+{b}"
            original_target = str(a + b)
            if self.pad_to_width:
                # Zero-pad experiment: every operand gets the same number of
                # columns, and the answer gets one extra column for the carry.
                width = self.max_digits
                source = f"{str(a).zfill(width)}+{str(b).zfill(width)}"
                target = original_target.zfill(width + 1)
                digit_order = "msd_first"
            elif self.reverse_digits:
                source = f"{str(a)[::-1]}+{str(b)[::-1]}"
                target = original_target[::-1]
                digit_order = "lsd_first"
            else:
                source = original_source
                target = original_target
                digit_order = "msd_first"

            if not self.allow_duplicates:
                if source in seen_sources:
                    continue
                seen_sources.add(source)

            samples.append(
                {
                    "source": source,
                    "target": target,
                    "original_source": original_source,
                    "original_target": original_target,
                    "operand_lengths": (digits_a, digits_b),
                    "digit_order": digit_order,
                }
            )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self.samples[index]


class DatapointModel(BaseModel):
    """Contract for a causal-LM transformed item: training tensors + eval prompt."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source: str
    target: str
    train_input_ids: torch.Tensor
    train_label_ids: torch.Tensor
    attention_mask: torch.Tensor
    eval_input_ids: torch.Tensor

    # Optional metadata used by evaluation and readable logging.  They are not
    # needed by the model or the training loop.
    original_source: str | None = None
    original_target: str | None = None
    operand_lengths: tuple[int, int] | None = None
    digit_order: str = "msd_first"


class PromptCompletionTransform:
    """Convert a raw arithmetic sample into training tensors.

    The model is trained with next-token prediction on the target string and is
    evaluated by generating the target from the prompt alone.  All prompt
    positions (including the trailing SEP) are masked out of the loss, so only
    target digits and EOS contribute.
    """

    def __init__(self, tokenizer: Any, ignore_index: int = -100) -> None:
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self._bos_token_id = self._validate_token_id(tokenizer, "bos_token_id")
        self._sep_token_id = self._validate_token_id(tokenizer, "sep_token_id")
        self._eos_token_id = self._validate_token_id(tokenizer, "eos_token_id")

    @staticmethod
    def _validate_token_id(tokenizer: Any, attr: str) -> int:
        token_id = getattr(tokenizer, attr, None)
        if token_id is None:
            raise ValueError(f"Tokenizer must define a non-None {attr}")
        return token_id

    def build_prompt(self, sample: dict[str, Any]) -> list[int]:
        """Token ids for the generation prompt: [BOS] + source + [SEP]."""
        source_tokens = self.tokenizer(sample["source"], add_special_tokens=False)["input_ids"]
        return [self._bos_token_id] + source_tokens + [self._sep_token_id]

    def __call__(self, sample: dict[str, Any]) -> DatapointModel:
        source = sample["source"]
        target = sample["target"]

        prompt_ids = self.build_prompt(sample)
        target_tokens = self.tokenizer(target, add_special_tokens=False)["input_ids"]

        # Full sequence: prompt + target tokens + EOS.  input_ids is the sequence
        # shifted right by one and labels are shifted left by one, so position t
        # predicts token t+1.
        combined_input_ids = prompt_ids + target_tokens + [self._eos_token_id]
        input_ids = torch.tensor(combined_input_ids[:-1], dtype=torch.long)
        labels = torch.tensor(combined_input_ids[1:], dtype=torch.long)

        # labels = combined[1:]; the prompt spans len(prompt_ids) - 1 positions.
        labels[: len(prompt_ids) - 1] = self.ignore_index
        attention_mask = torch.ones(len(input_ids), dtype=torch.long)

        raw_lengths = sample["operand_lengths"]
        if len(raw_lengths) != 2:
            raise ValueError(f"Expected operand_lengths of length 2, got {raw_lengths!r}")
        operand_lengths: tuple[int, int] = (int(raw_lengths[0]), int(raw_lengths[1]))

        return DatapointModel(
            source=source,
            target=target,
            train_input_ids=input_ids,
            train_label_ids=labels,
            attention_mask=attention_mask,
            eval_input_ids=torch.tensor(prompt_ids, dtype=torch.long),
            original_source=sample["original_source"],
            original_target=sample["original_target"],
            operand_lengths=operand_lengths,
            digit_order=sample["digit_order"],
        )
