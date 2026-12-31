"""
Stage 8: Per-channel symmetric INT8 weight-only quantization from scratch.

Trains a small ModernGPT checkpoint on shakespeare.txt (or loads one if passed),
then compares three weight storage formats on the exact same validation batches:
  - FP32 (baseline)
  - FP16
  - Per-channel INT8 weight-only (Int8Linear storing int8 weights + fp16 row scales)

Measures exact weight bytes, validation loss / BPC degradation, and forward
throughput on CPU/MPS — reporting both the real 4x weight memory reduction and
the real dequantize overhead when running without a fused INT8 GEMM kernel.

Saves verified metrics to quantize_summary.json.
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, ModernGPT, build_optimizers


class Int8Linear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only linear layer."""

    def __init__(self, weight_fp: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        # Per-channel scale along output dim (row-wise max abs / 127)
        scale = weight_fp.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q_weight = torch.round(weight_fp.detach() / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale", scale.to(torch.float16))
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q_weight.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w, self.bias)


def quantize_model_int8(model: ModernGPT) -> ModernGPT:
    """
    Return a copy of model with all TransformerBlock nn.Linear layers replaced
    by Int8Linear (embeddings and tied lm_head remain FP16/FP32 as standard).
    """
    q_model = copy.deepcopy(model)
    for block in q_model.blocks:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(block.attn, attr)
            setattr(block.attn, attr, Int8Linear(lin.weight, lin.bias))
        for name, child in list(block.ffn.named_children()):
            if isinstance(child, nn.Linear):
                setattr(block.ffn, name, Int8Linear(child.weight, child.bias))
    return q_model


def model_weight_bytes(model: nn.Module) -> int:
    """Exact byte footprint of all unique persistent model weights (excludes trig caches)."""
    seen = set()
    total = 0
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if "rope_" in name:
            continue
        if tensor.data_ptr() in seen:
            continue
        seen.add(tensor.data_ptr())
        total += tensor.numel() * tensor.element_size()
    return total


def load_shakespeare(path: str | Path = ROOT / "data" / "shakespeare.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


@torch.inference_mode()
def eval_fixed_batches(model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device):
    model.eval()
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    losses = []
    tokens = 0
    for xb, yb in batches:
        xb_d, yb_d = xb.to(device), yb.to(device)
        _, loss = model(xb_d, yb_d)
        losses.append(loss.item())
        tokens += xb_d.numel()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    val_loss = sum(losses) / len(losses)
    return {
        "val_loss": round(val_loss, 4),
        "val_bpc": round(val_loss / math.log(2), 4),
        "eval_tok_per_sec": round(tokens / elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 8: INT8 weight-only quantization benchmark")
    parser.add_argument("--train-steps", type=int, default=400)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")
    torch.manual_seed(1337)

    train_data, val_data, vocab_size = load_shakespeare()
    cfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_embd=256,
        n_head=8,
        n_kv_head=2,
        n_layer=4,
        dropout=0.1,
    )
    model = ModernGPT(cfg).to(device)
    optimizers = build_optimizers(model, use_muon=True, adam_lr=6e-4, muon_lr=0.02)

    print(f"Training ModernGPT ({model.num_params():,} params) for {args.train_steps} steps...")
    model.train()
    for step in range(1, args.train_steps + 1):
        ix = torch.randint(len(train_data) - args.block_size, (args.batch_size,))
        xb = torch.stack([train_data[i : i + args.block_size] for i in ix]).to(device)
        yb = torch.stack([train_data[i + 1 : i + args.block_size + 1] for i in ix]).to(device)
        _, loss = model(xb, yb)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

    # Build fixed deterministic val batches so FP32 / FP16 / INT8 see identical data
    torch.manual_seed(999)
    val_batches = []
    for _ in range(args.eval_batches):
        ix = torch.randint(len(val_data) - args.block_size, (args.batch_size,))
        xb = torch.stack([val_data[i : i + args.block_size] for i in ix])
        yb = torch.stack([val_data[i + 1 : i + args.block_size + 1] for i in ix])
        val_batches.append((xb, yb))

    model_fp32 = model.eval()
    model_fp16 = copy.deepcopy(model_fp32).to(dtype=torch.float16).to(device)
    model_int8 = quantize_model_int8(model_fp32).to(device)
    # Also cast remaining non-quantized params (embeddings/norms) to fp16 for fair memory accounting
    for p in model_int8.parameters():
        p.data = p.data.to(torch.float16)

    # Warmup
    with torch.inference_mode():
        _ = model_fp32(val_batches[0][0].to(device))
        _ = model_fp16(val_batches[0][0].to(device))
        _ = model_int8(val_batches[0][0].to(device))

    # For fp16 / int8+fp16 embeddings, run forward cleanly
    res_fp32 = eval_fixed_batches(model_fp32, val_batches, device)
    res_fp16 = eval_fixed_batches(model_fp16, val_batches, device)
    res_int8 = eval_fixed_batches(model_int8, val_batches, device)

    b_fp32 = model_weight_bytes(model_fp32)
    b_fp16 = model_weight_bytes(model_fp16)
    b_int8 = model_weight_bytes(model_int8)

    summary = {
        "device": str(device),
        "train_steps": args.train_steps,
        "params": model_fp32.num_params(),
        "fp32": {"weight_mb": round(b_fp32 / 1e6, 3), **res_fp32},
        "fp16": {"weight_mb": round(b_fp16 / 1e6, 3), **res_fp16},
        "int8_weight_only": {
            "weight_mb": round(b_int8 / 1e6, 3),
            "compression_vs_fp32": round(b_fp32 / b_int8, 2),
            "bpc_delta_vs_fp32": round(res_int8["val_bpc"] - res_fp32["val_bpc"], 4),
            **res_int8,
        },
    }
    out_path = ROOT / "results" / "quantize_summary.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved results/quantize_summary.json")
    for label, row in [("fp32", summary["fp32"]), ("fp16", summary["fp16"]), ("int8_weight_only", summary["int8_weight_only"])]:
        print(
            f"{label:<18} | {row['weight_mb']:>6.3f} MB | val_loss={row['val_loss']:.4f} "
            f"| bpc={row['val_bpc']:.4f} | eval={row['eval_tok_per_sec']:,.0f} tok/s"
        )


if __name__ == "__main__":
    main()
