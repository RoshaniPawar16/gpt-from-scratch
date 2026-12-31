"""
Fast CPU unit tests for Stage 6 decoder blocks (model.py).

Uses stdlib unittest so tests run with either ``python -m unittest`` or ``pytest``:
- Causal mask prevents future tokens from affecting earlier logits
- KV-cache decode matches full-sequence forward pass numerically
- GQA reduces KV-cache memory proportionally to KV head count
- RoPE extrapolates beyond training block_size without index errors
- Both AdamW and Muon reduce loss on a small synthetic batch
"""

import unittest
import torch

from src.model import ModelConfig, ModernGPT, build_optimizers
from src.posttrain_grpo import compute_sft_batch, group_advantages, verifiable_reward
from src.quantize_bench import Int8Linear, model_weight_bytes, quantize_model_int8


def _tiny_cfg(**overrides) -> ModelConfig:
    defaults = dict(
        vocab_size=32,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_kv_head=2,
        n_layer=2,
        dropout=0.0,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


class TestModernGPT(unittest.TestCase):
    def test_causal_mask_blocks_future_tokens(self):
        torch.manual_seed(0)
        model = ModernGPT(_tiny_cfg()).eval()
        x1 = torch.randint(0, 32, (1, 10))
        x2 = x1.clone()
        x2[0, 5:] = (x2[0, 5:] + 1) % 32

        with torch.inference_mode():
            logits1, _ = model(x1)
            logits2, _ = model(x2)

        diff_prefix = (logits1[:, :5, :] - logits2[:, :5, :]).abs().max().item()
        diff_suffix = (logits1[:, 5:, :] - logits2[:, 5:, :]).abs().max().item()
        self.assertLess(diff_prefix, 1e-5)
        self.assertGreater(diff_suffix, 1e-3)

    def test_kv_cache_matches_full_forward(self):
        configs = [
            dict(n_kv_head=4, use_rope=False, use_rmsnorm=False, use_swiglu=False, use_qk_norm=False),
            dict(n_kv_head=2, use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True),
        ]
        for cfg_kwargs in configs:
            with self.subTest(cfg=cfg_kwargs):
                torch.manual_seed(1)
                model = ModernGPT(_tiny_cfg(**cfg_kwargs)).eval()
                x = torch.randint(0, 32, (1, 12))

                with torch.inference_mode():
                    full_logits, _ = model(x)
                    prefill, _, kvs, _ = model(x[:, :8], use_cache=True)
                    chunks = [prefill]
                    for t in range(8, 12):
                        step_logits, _, kvs, _ = model(x[:, t : t + 1], past_kvs=kvs, use_cache=True)
                        chunks.append(step_logits)
                    cached_logits = torch.cat(chunks, dim=1)

                max_diff = (full_logits - cached_logits).abs().max().item()
                self.assertLess(max_diff, 1e-4)

    def test_gqa_reduces_kv_cache_bytes(self):
        mha = ModernGPT(_tiny_cfg(n_head=8, n_kv_head=8, n_embd=64))
        gqa = ModernGPT(_tiny_cfg(n_head=8, n_kv_head=2, n_embd=64))
        self.assertEqual(
            mha.kv_cache_bytes_per_token(bytes_per_elem=2),
            4 * gqa.kv_cache_bytes_per_token(bytes_per_elem=2),
        )

    def test_rope_extrapolates_past_block_size(self):
        model = ModernGPT(_tiny_cfg(block_size=16, use_rope=True)).eval()
        x = torch.randint(0, 32, (1, 32))
        with torch.inference_mode():
            logits, _ = model(x)
        self.assertEqual(tuple(logits.shape), (1, 32, 32))

    def test_optimizers_reduce_loss_on_toy_batch(self):
        for use_muon in (False, True):
            with self.subTest(use_muon=use_muon):
                torch.manual_seed(42)
                model = ModernGPT(_tiny_cfg())
                optimizers = build_optimizers(model, use_muon=use_muon, adam_lr=3e-3, muon_lr=0.05)

                x = torch.randint(0, 32, (4, 15))
                y = torch.roll(x, shifts=-1, dims=1)

                _, initial_loss = model(x, y)
                for _ in range(15):
                    _, loss = model(x, y)
                    for opt in optimizers:
                        opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    for opt in optimizers:
                        opt.step()

                _, final_loss = model(x, y)
                self.assertLess(final_loss.item(), initial_loss.item() - 0.5)

    def test_sft_masks_prompt_tokens_and_grpo_advantages_are_zero_mean(self):
        x, y = compute_sft_batch([("42+19=", "61"), ("10-50=", "-40")], torch.device("cpu"))
        # Prompt "42+19=" is 6 chars; indices 0..4 predict prompt chars and must be masked (-100)
        self.assertTrue((y[:, :5] == -100).all().item())
        self.assertTrue((y[:, 5] != -100).all().item())

        self.assertEqual(verifiable_reward("61.", "61"), 1.0)
        self.assertEqual(verifiable_reward("62.", "61"), 0.1)
        self.assertEqual(verifiable_reward("abc", "61"), 0.0)

        rewards = torch.tensor([[1.0, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]])
        adv = group_advantages(rewards)
        self.assertAlmostEqual(adv[0].mean().item(), 0.0, places=5)
        self.assertGreater(adv[0, 0].item(), 0.0)
        # Constant-reward group must produce exact zero advantages
        self.assertTrue((adv[1] == 0.0).all().item())

    def test_int8_quantization_reduces_bytes_and_preserves_logits(self):
        torch.manual_seed(7)
        model = ModernGPT(_tiny_cfg(n_embd=64, n_head=4, n_kv_head=2)).eval()
        q_model = quantize_model_int8(model).eval()

        self.assertTrue(isinstance(q_model.blocks[0].attn.q_proj, Int8Linear))
        self.assertLess(model_weight_bytes(q_model), model_weight_bytes(model) * 0.5)

        x = torch.randint(0, 32, (2, 10))
        with torch.inference_mode():
            logits_fp, _ = model(x)
            logits_q, _ = q_model(x)
        max_diff = (logits_fp - logits_q).abs().max().item()
        self.assertLess(max_diff, 0.05)


if __name__ == "__main__":
    unittest.main()
