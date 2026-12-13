import pytest
import torch
from trainite.datasets.arithmetic_addition import (
    ArithmeticAdditionDataset,
    PromptCompletionTransform,
)
from trainite.preprocessors.char_tokenizer import CharTokenizer


def _make_dataset(
    *,
    size: int = 100,
    min_digits: int = 2,
    max_digits: int = 4,
    reverse_digits: bool = False,
    pad_to_width: bool = False,
    allow_duplicates: bool = False,
    seed: int = 42,
) -> ArithmeticAdditionDataset:
    return ArithmeticAdditionDataset(
        size=size,
        min_digits=min_digits,
        max_digits=max_digits,
        reverse_digits=reverse_digits,
        pad_to_width=pad_to_width,
        allow_duplicates=allow_duplicates,
        seed=seed,
    )


def test_pool_size_and_uniqueness():
    dataset = _make_dataset(size=500)

    assert len(dataset) == 500
    assert len({item["source"] for item in dataset}) == 500


def test_sample_format():
    dataset = _make_dataset(size=100)
    item = dataset[0]

    assert set(item) == {"source", "target"}
    a, b = item["source"].split("+")
    assert item["target"] == str(int(a) + int(b))


def test_reverse_digits_format():
    msd = _make_dataset(size=100, seed=42, reverse_digits=False)
    lsd = _make_dataset(size=100, seed=42, reverse_digits=True)
    msd_item = msd[0]
    lsd_item = lsd[0]

    a_lsd, b_lsd = lsd_item["source"].split("+")
    a_msd, b_msd = msd_item["source"].split("+")
    assert a_lsd == a_msd[::-1]
    assert b_lsd == b_msd[::-1]
    assert lsd_item["target"] == msd_item["target"][::-1]


def test_pad_to_width_format():
    dataset = _make_dataset(size=100, min_digits=2, max_digits=4, pad_to_width=True)
    item = dataset[0]

    a, b = item["source"].split("+")
    assert len(a) == len(b) == 4
    assert len(item["target"]) == 5
    assert int(a) + int(b) == int(item["target"])


def test_pad_to_width_and_reverse_digits_are_exclusive():
    with pytest.raises(ValueError, match="separate formats"):
        _make_dataset(size=10, reverse_digits=True, pad_to_width=True)


def test_digit_range_respected():
    dataset = _make_dataset(size=200, min_digits=3, max_digits=5)

    for item in dataset:
        a, b = item["source"].split("+")
        assert 3 <= len(a) <= 5
        assert 3 <= len(b) <= 5


def test_same_seed_is_reproducible():
    a = _make_dataset(size=200, seed=7)
    b = _make_dataset(size=200, seed=7)

    assert [item["source"] for item in a] == [item["source"] for item in b]


def test_different_seed_gives_different_pool():
    a = _make_dataset(size=200, seed=1)
    b = _make_dataset(size=200, seed=2)

    assert [item["source"] for item in a] != [item["source"] for item in b]


def test_impossible_request_raises_instead_of_hanging():
    # 2-digit operands give only 90 * 90 = 8100 unique problems.
    with pytest.raises(ValueError, match="only 8100 pairs exist"):
        _make_dataset(size=10_000, min_digits=2, max_digits=2)


def test_allow_duplicates_permits_exceeding_unique_space():
    # 1-digit operands (1..9) have only 9 * 9 = 81 unique pairs.
    dataset = _make_dataset(size=200, min_digits=1, max_digits=1, allow_duplicates=True)

    assert len(dataset) == 200
    assert len({item["source"] for item in dataset}) < 200


def test_digit_sampling_weights_favor_longer_digits():
    dataset = _make_dataset(size=1000, min_digits=1, max_digits=3, seed=42)
    counts = {1: 0, 2: 0, 3: 0}
    for item in dataset:
        a, b = item["source"].split("+")
        counts[len(a)] += 1
        counts[len(b)] += 1

    assert counts[3] > counts[2] > counts[1]


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="Invalid operand digit range"):
        _make_dataset(size=10, min_digits=5, max_digits=3)
    with pytest.raises(ValueError, match="size must be positive"):
        _make_dataset(size=0)


@pytest.mark.parametrize(
    "missing_arg",
    ["size", "min_digits", "max_digits", "reverse_digits", "pad_to_width", "allow_duplicates"],
)
def test_missing_required_arg_raises_type_error(missing_arg):
    kwargs = {
        "size": 10,
        "min_digits": 2,
        "max_digits": 4,
        "reverse_digits": False,
        "pad_to_width": False,
        "allow_duplicates": False,
    }
    del kwargs[missing_arg]

    with pytest.raises(TypeError, match=missing_arg):
        ArithmeticAdditionDataset(**kwargs)  # type: ignore[call-arg]


def test_prompt_completion_transform():
    tokenizer = CharTokenizer()
    transform = PromptCompletionTransform(tokenizer=tokenizer, ignore_index=-100)

    dataset = _make_dataset(size=1, reverse_digits=True)
    raw = dataset[0]
    item = transform(raw)

    assert item.source == raw["source"]
    assert item.target == raw["target"]
    assert item.train_input_ids.dtype == torch.long
    assert len(item.train_input_ids) == len(item.train_label_ids)
    assert item.train_input_ids[0].item() == tokenizer.bos_token_id
    assert item.train_label_ids[-1].item() == tokenizer.eos_token_id
    # Only the target digits and EOS contribute to the loss.
    assert (item.train_label_ids == -100).sum().item() == len(item.eval_input_ids) - 1


@pytest.mark.parametrize("missing_attr", ["bos_token_id", "sep_token_id", "eos_token_id"])
def test_transform_raises_when_special_token_id_is_none(missing_attr):
    class _BrokenTokenizer:
        bos_token_id: int | None = 1
        sep_token_id: int | None = 2
        eos_token_id: int | None = 3

    tok = _BrokenTokenizer()
    setattr(tok, missing_attr, None)

    with pytest.raises(ValueError, match=missing_attr):
        PromptCompletionTransform(tokenizer=tok)


def _raw_dataset(loader):
    dataset = loader.dataset
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


def test_library_config_uses_separate_ood_test():
    """Defaults mirror the example: train/val from one pool, OOD test from another."""
    from trainite.config.datasets import ArithmeticAdditionDataConfig
    from trainite.shared.utils import build_dataloaders

    config = ArithmeticAdditionDataConfig()
    train_loader, _, val_loader, test_loader = build_dataloaders(config, CharTokenizer(), seed=config.dataset.seed)

    train, val, test = train_loader.dataset, val_loader.dataset, test_loader.dataset
    # Train and val share one pool and are disjoint.
    assert train.dataset is val.dataset
    assert set(train.indices).isdisjoint(val.indices)
    assert (len(train), len(val)) == (9000, 1000)
    # Test is a separate out-of-distribution pool with longer operands.
    assert test.dataset is not train.dataset
    assert len(test) == 1000
    assert _raw_dataset(train_loader).max_digits == 4
    assert _raw_dataset(test_loader).min_digits == 5
    assert _raw_dataset(test_loader).max_digits == 5


def test_library_config_can_omit_test():
    """Setting test=None runs train/val auto-split without a test loader."""
    from trainite.config.datasets import ArithmeticAdditionDataConfig
    from trainite.shared.utils import build_dataloaders

    config = ArithmeticAdditionDataConfig(test=None)
    train_loader, _, val_loader, test_loader = build_dataloaders(config, CharTokenizer(), seed=config.dataset.seed)

    train, val = train_loader.dataset, val_loader.dataset
    assert train.dataset is val.dataset
    assert set(train.indices).isdisjoint(val.indices)
    assert (len(train), len(val)) == (9000, 1000)
    assert test_loader is None
