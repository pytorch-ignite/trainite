import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset

from config import ProjectConfig
from dataset_impl.python_edu import PythonEduTransform
from models.gemma4_dense import CausalLMCollateFn, Gemma4DenseModel
from models.gemma4_hnet import Gemma4HNetCausalLMLoss, Gemma4HNetModel
from preprocessors.utf8_bytes import load_utf8_byte_tokenizer
from trainer import BitsPerByte, Trainer
from utils import build_model, load_grid_configs


class _NoopAccel:
    def unwrap_model(self, m):
        return m

    def autocast(self):
        return nullcontext()


class HNetExperimentTests(unittest.TestCase):
    def _small_hnet(self, num_stages: int = 1, block_type: str = "gemma4") -> Gemma4HNetModel:
        stage0: dict[str, object] = {
            "block_type": block_type,
            "hidden_size": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "target_compression": 4.0,
        }
        if block_type == "mamba2":
            stage0 |= {"head_dim": 16, "mamba_expand": 2, "mamba_state_size": 16, "mamba_chunk_size": 16}
        else:
            stage0 |= {
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "dense_intermediate_size": 64,
                "head_dim": 16,
                "layer_pattern": "s",
                "sliding_window": 16,
            }
        stages = [stage0]
        if num_stages == 2:
            stages.append(
                {
                    "hidden_size": 32,
                    "encoder_layers": 1,
                    "decoder_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "dense_intermediate_size": 64,
                    "head_dim": 16,
                    "layer_pattern": "s",
                    "sliding_window": 16,
                    "target_compression": 2.0,
                }
            )
        return Gemma4HNetModel(
            vocab_size=258,
            hidden_size=32,
            pad_token_id=257,
            stages=stages,
            main_hidden_size=32,
            main_num_layers=2,
            main_num_attention_heads=2,
            main_num_key_value_heads=1,
            main_dense_intermediate_size=64,
            main_head_dim=16,
            main_layer_pattern="sg",
            main_sliding_window=32,
            global_num_key_value_heads=1,
            global_head_dim=16,
        )

    def test_utf8_tokenizer_roundtrip_and_invalid_bytes(self) -> None:
        tok = load_utf8_byte_tokenizer()
        self.assertEqual(len(tok), 258)
        sample = "def greet(name):\n    return f'π: {name}'\n"
        ids = tok.encode(sample, add_special_tokens=False)
        self.assertEqual(tok.decode(ids), sample)

        with_special = [tok.pad_token_id, *ids, tok.eos_token_id]
        self.assertEqual(tok.decode(with_special, skip_special_tokens=True), sample)
        self.assertIn("<eos>", tok.decode(with_special, skip_special_tokens=False))
        # Early checkpoints can emit invalid UTF-8 sequences; decode must not raise.
        self.assertEqual(tok.decode([0xFF, 0xFE, 65]), "\ufffd\ufffdA")

    def test_configs_parse_and_match_param_budget(self) -> None:
        root = Path(__file__).resolve().parents[1]
        counts = {}
        for name, vocab_size, pad_id in (
            ("dense.yaml", 8193, 8192),
            ("hnet_1stage.yaml", 258, 257),
            ("hnet_1stage_mamba.yaml", 258, 257),
            ("hnet_2stage.yaml", 258, 257),
        ):
            configs = load_grid_configs(root / "configs" / name, ProjectConfig)
            self.assertEqual(len(configs), 1)
            cfg = configs[0][0]
            model = build_model(cfg.model, "cpu", vocab_size=vocab_size, pad_token_id=pad_id)
            counts[name] = sum(p.numel() for p in model.parameters())
            self.assertGreater(counts[name], 12_900_000, msg=name)
            self.assertLess(counts[name], 13_200_000, msg=name)

    def test_causality_and_left_padding_invariance(self) -> None:
        torch.manual_seed(0)
        for num_stages, block_type in ((1, "gemma4"), (2, "gemma4"), (1, "mamba2")):
            model = self._small_hnet(num_stages=num_stages, block_type=block_type)
            model.eval()

            seq_a = torch.randint(0, 256, (1, 20))
            seq_b = seq_a.clone()
            seq_b[:, 12:] = torch.randint(0, 256, (1, 8))

            with torch.no_grad():
                logits_a = model(seq_a)
                logits_b = model(seq_b)
            self.assertLess((logits_a[:, :12] - logits_b[:, :12]).abs().max().item(), 1e-5)

            padded = torch.cat([torch.full((1, 5), 257), seq_a], dim=1)
            mask = torch.cat([torch.zeros((1, 5), dtype=torch.long), torch.ones((1, 20), dtype=torch.long)], dim=1)
            with torch.no_grad():
                logits_padded = model(padded, attention_mask=mask)
            self.assertLess((logits_a - logits_padded[:, 5:]).abs().max().item(), 1e-5)

    def test_sequence_packing_isolates_documents(self) -> None:
        torch.manual_seed(7)
        tok = load_utf8_byte_tokenizer()
        tf = PythonEduTransform(tok, max_length=256)
        items = [
            tf({"prompt": "def add(a, b):\n", "completion": "    return a + b\n"}),
            tf({"prompt": "def mul(x, y):\n", "completion": "    return x * y\n"}),
        ]
        packed = CausalLMCollateFn(tok, pack=True, max_seq_len=128)(items)
        self.assertEqual(packed["input_ids"].shape[0], 1)
        self.assertIn("position_ids", packed)

        len0 = len(items[0].train_input_ids)
        len1 = len(items[1].train_input_ids)
        unpacked0 = items[0].train_input_ids.unsqueeze(0)
        unpacked1 = items[1].train_input_ids.unsqueeze(0)

        dense = Gemma4DenseModel(
            vocab_size=258,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            dense_intermediate_size=64,
            head_dim=16,
            layer_pattern="sg",
            sliding_window=32,
            global_num_key_value_heads=1,
            global_head_dim=16,
            pad_token_id=257,
        )
        for model in (dense, self._small_hnet(num_stages=1), self._small_hnet(num_stages=2)):
            model.eval()
            with torch.no_grad():
                packed_logits = model(
                    packed["input_ids"],
                    attention_mask=packed["attention_mask"],
                    position_ids=packed["position_ids"],
                )
                logits0 = model(unpacked0)
                logits1 = model(unpacked1)
            # Items are sorted longest-first during packing; match each slice by length.
            first_len, second_len = (len0, len1) if len0 >= len1 else (len1, len0)
            first_ref, second_ref = (logits0, logits1) if len0 >= len1 else (logits1, logits0)
            self.assertLess((packed_logits[:, :first_len] - first_ref).abs().max().item(), 1e-5)
            self.assertLess(
                (packed_logits[:, first_len : first_len + second_len] - second_ref).abs().max().item(), 1e-5
            )

        with self.assertRaises(ValueError):
            self._small_hnet(num_stages=1, block_type="mamba2")(
                packed["input_ids"],
                attention_mask=packed["attention_mask"],
                position_ids=packed["position_ids"],
            )

    def test_mamba2_weights_initialized_and_zero_pad_safe(self) -> None:
        model = self._small_hnet(num_stages=1, block_type="mamba2")
        mixer = model.hnet.encoder[0].block.mixer
        self.assertIsNone(mixer.conv1d.bias)
        self.assertTrue(torch.equal(mixer.D, torch.ones_like(mixer.D)))
        expected_a = torch.log(torch.arange(1, mixer.num_heads + 1, dtype=torch.float32))
        self.assertTrue(torch.allclose(mixer.A_log, expected_a))
        dt = torch.nn.functional.softplus(mixer.dt_bias)
        self.assertTrue(((dt >= 0.001) & (dt <= 0.1 + 1e-6)).all().item())

        # Training mode must keep left-padding states strictly zero before the first real token.
        model.train()
        padded = torch.full((1, 8), 257, dtype=torch.long)
        padded[:, 4:] = 65
        mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
        x = model.token_embedding(padded) * model.embedding_scale
        out = model.hnet.encoder[0](x, attention_mask=mask)
        self.assertEqual(out[:, :4].abs().max().item(), 0.0)

        # Fast einsum Mamba2 path must match transformers' reference Mamba2Block in forward and backward.
        ref_x = x.detach().clone().requires_grad_(True)
        fast_x = x.detach().clone().requires_grad_(True)
        ref_out = model.hnet.encoder[0].block(ref_x, attention_mask=mask)
        fast_out = model.hnet.encoder[0](fast_x, attention_mask=mask)
        self.assertLess((ref_out - fast_out).abs().max().item(), 1e-4)
        ref_out.sum().backward()
        fast_out.sum().backward()
        self.assertLess((ref_x.grad - fast_x.grad).abs().max().item(), 1e-4)

    def test_gradients_flow_through_routing_and_backbone(self) -> None:
        torch.manual_seed(1)
        for num_stages, block_type in ((1, "gemma4"), (2, "gemma4"), (1, "mamba2")):
            model = self._small_hnet(num_stages=num_stages, block_type=block_type)
            criterion = Gemma4HNetCausalLMLoss(ratio_loss_coef=0.03)
            model.train()

            input_ids = torch.randint(0, 256, (2, 24))
            input_ids[0, :6] = 257
            mask = torch.ones_like(input_ids)
            mask[0, :6] = 0
            labels = input_ids.clone()
            labels[0, :6] = -100

            outputs = model(input_ids, attention_mask=mask, return_routing_info=True)
            loss = criterion(outputs, labels)
            loss.backward()

            self.assertTrue(torch.isfinite(loss).item())
            self.assertIsNotNone(model.token_embedding.weight.grad)
            stage0 = model.hnet
            self.assertIsNotNone(stage0.routing.q_proj.weight.grad)
            self.assertIsNotNone(stage0.routing.k_proj.weight.grad)
            self.assertGreater(stage0.routing.q_proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(stage0.residual_proj.weight.grad.abs().sum().item(), 0.0)

    def test_bits_per_byte_metric_matches_manual_nll(self) -> None:
        metric = BitsPerByte(ignore_index=-100)
        logits = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]])
        targets = torch.tensor([[-100, 1, 2]])
        target_bytes = torch.tensor([4])
        metric.update(({"logits": logits, "targets": targets}, target_bytes))
        expected_nll = 2.0 * torch.nn.functional.cross_entropy(logits[0, 1:], targets[0, 1:]).item()
        expected_bpb = expected_nll / (4.0 * torch.log(torch.tensor(2.0)).item())
        self.assertAlmostEqual(metric.compute(), expected_bpb, places=5)

    def test_batched_inference_matches_single_and_generates_valid_python(self) -> None:
        torch.manual_seed(42)
        tok = load_utf8_byte_tokenizer()
        tf = PythonEduTransform(tok, max_length=256)
        collate = CausalLMCollateFn(tok)
        rows = [
            {"prompt": "def add(a, b):\n", "completion": "    return a + b\n"},
            {
                "prompt": "def very_long_function_name(first_arg, second_arg):\n",
                "completion": "    return first_arg * second_arg\n",
            },
            {"prompt": "def sq(x):\n", "completion": "    return x * x\n"},
        ]
        items = [tf(r) for r in rows]
        batch = collate(items)
        self.assertEqual(batch["target_bytes"].tolist(), [len(it.target.encode("utf-8")) for it in items])

        for num_stages, block_type in ((1, "gemma4"), (2, "gemma4"), (1, "mamba2")):
            model = self._small_hnet(num_stages=num_stages, block_type=block_type)
            criterion = Gemma4HNetCausalLMLoss(ratio_loss_coef=0.03)
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
            model.train()
            for _ in range(250):
                optimizer.zero_grad()
                out = model(batch["input_ids"], attention_mask=batch["attention_mask"], return_routing_info=True)
                loss = criterion(out, batch["labels"])
                loss.backward()
                optimizer.step()

            trainer_obj = object.__new__(Trainer)
            trainer_obj.tokenizer = tok
            trainer_obj.device = torch.device("cpu")
            trainer_obj.model = model
            trainer_obj.accelerator = _NoopAccel()

            prompts = [it.eval_input_ids for it in items]
            batched = trainer_obj._generate_text(prompts, max_new_tokens=48)
            singles = [trainer_obj._generate_text([p], max_new_tokens=48)[0] for p in prompts]
            for row, b_out, s_out in zip(rows, batched, singles):
                self.assertEqual(b_out, s_out, msg=f"stage={num_stages}")
                self.assertEqual(b_out, row["completion"], msg=f"stage={num_stages}")

    def test_full_trainer_run_smoke(self) -> None:
        rows = [
            {"prompt": "def add(a, b):\n", "completion": "    return a + b\n"},
            {"prompt": "def mul(a, b):\n", "completion": "    return a * b\n"},
            {"prompt": "def sub(a, b):\n", "completion": "    return a - b\n"},
            {"prompt": "def div(a, b):\n", "completion": "    return a / b\n"},
            {"prompt": "def sq(x):\n", "completion": "    return x * x\n"},
            {"prompt": "def cube(x):\n", "completion": "    return x * x * x\n"},
            {"prompt": "def neg(x):\n", "completion": "    return -x\n"},
            {"prompt": "def pos(x):\n", "completion": "    return +x\n"},
            {"prompt": "def inc(x):\n", "completion": "    return x + 1\n"},
            {"prompt": "def dec(x):\n", "completion": "    return x - 1\n"},
        ]
        synthetic_ds = Dataset.from_list(rows)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ProjectConfig.model_validate(
                {
                    "project_name": "test-hnet",
                    "preprocessor": {"_target_": "preprocessors.utf8_bytes.load_utf8_byte_tokenizer"},
                    "model": {
                        "_target_": "models.gemma4_hnet.Gemma4HNetModel",
                        "collate_fn_target": "models.gemma4_dense.CausalLMCollateFn",
                        "hidden_size": 32,
                        "stages": [
                            {
                                "hidden_size": 32,
                                "encoder_layers": 1,
                                "decoder_layers": 1,
                                "num_attention_heads": 2,
                                "num_key_value_heads": 1,
                                "dense_intermediate_size": 64,
                                "head_dim": 16,
                                "layer_pattern": "s",
                                "sliding_window": 16,
                                "target_compression": 4.0,
                            }
                        ],
                        "main_hidden_size": 32,
                        "main_num_layers": 2,
                        "main_num_attention_heads": 2,
                        "main_num_key_value_heads": 1,
                        "main_dense_intermediate_size": 64,
                        "main_head_dim": 16,
                        "main_layer_pattern": "sg",
                        "main_sliding_window": 32,
                        "global_num_key_value_heads": 1,
                        "global_head_dim": 16,
                    },
                    "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1e-3},
                    "loss": {"_target_": "models.gemma4_hnet.Gemma4HNetCausalLMLoss", "ratio_loss_coef": 0.03},
                    "data": {
                        "dataset": {
                            "_target_": "dataset_impl.python_edu.load_function_dataset",
                            "path": "synthetic/python-edu",
                            "max_length": 256,
                            "require_docstring": False,
                        },
                        "transform": {"_target_": "dataset_impl.python_edu.PythonEduTransform", "max_length": 256},
                        "dataloader": {"batch_size": 2, "shuffle": True, "num_workers": 0},
                        "test_ratio": 0.2,
                        "val_ratio": 0.2,
                    },
                    "trainer": {
                        "epochs": 2,
                        "precision": "float32",
                        "log_every_steps": 1,
                        "early_stopping_patience": None,
                        "inference_every_epochs": 1,
                        "inference_num_samples": 1,
                        "max_inference_new_tokens": 8,
                        "benchmark_every_epochs": 1,
                        "benchmark_num_samples": 1,
                        "max_benchmark_new_tokens": 8,
                        "humaneval_enabled": False,
                        "grad_clip_norm": 1.0,
                        "pack": True,
                        "pack_max_seq_len": 128,
                    },
                    "output": {"root": tmpdir, "run_name": "smoke"},
                    "logger": "tensorboard",
                    "seed": 42,
                    "device": "cpu",
                }
            )
            with patch("dataset_impl.python_edu.load_function_dataset", return_value=synthetic_ds):
                trainer = Trainer(cfg)
                trainer.run()
            self.assertIn("bpb", trainer.val_evaluator.state.metrics)
            self.assertIn("bpb", trainer.test_evaluator.state.metrics)
            self.assertIn("ratio_loss", trainer.trainer.state.metrics)
            self.assertIn("hnet/stage_0/boundary_rate", trainer.trainer.state.metrics)
            self.assertTrue((trainer.run_dir / "best.pt").exists())
            self.assertTrue((trainer.run_dir / "last.pt").exists())


if __name__ == "__main__":
    unittest.main()
