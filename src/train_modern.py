"""
Stage 6: Controlled ablation benchmark on Shakespeare.

Compares three setups with identical batch size, context window, step budget,
warmup + cosine LR schedule, and gradient clipping:
  1. baseline_gpt2   : LayerNorm, learned abs pos, ReLU MLP, MHA (8Q/8KV), AdamW
  2. modern_gqa_adamw: RMSNorm, RoPE, SwiGLU, GQA (8Q/2KV), QK-Norm, weight tying, AdamW
  3. modern_gqa_muon : Same modern architecture with Muon on 2D block weights + AdamW on rest

Also measures:
  - KV-cache vs no-cache decode speed (tok/s) for 200 generated tokens
  - Attention sink check: mean weight on position 0 and attention entropy (baseline vs QK-Norm)

Outputs:
  - modern_benchmark.csv
  - modern_summary.json
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, ModernGPT, build_optimizers


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def cosine_factor(step: int, warmup_steps: int, max_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_ratio
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def load_shakespeare(path: str | Path = ROOT / "data" / "shakespeare.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], stoi, itos


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.inference_mode()
def estimate_loss(model: ModernGPT, train_data, val_data, batch_size: int, block_size: int, eval_iters: int, device):
    model.eval()
    out = {}
    for split, split_data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


@torch.inference_mode()
def measure_attention_sink(model: ModernGPT, prompt_ids: list[int], device: torch.device) -> dict:
    """Measure average attention mass placed on token 0 and mean head entropy."""
    model.eval()
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    _, _, _, all_attn = model(idx, return_attn=True)
    # Each element in all_attn: (1, n_head, T, T)
    pos0_weights = []
    entropies = []
    for attn in all_attn:
        w = attn[0]  # (H, T, T)
        # Exclude query position 0 (it has no choice but to put 1.0 on pos 0)
        w_after_0 = w[:, 1:, :]
        pos0_weights.append(w_after_0[:, :, 0].mean().item())
        p = w_after_0.clamp_min(1e-9)
        ent = -(p * p.log()).sum(dim=-1).mean().item()
        entropies.append(ent)
    return {
        "mean_pos0_attn": round(sum(pos0_weights) / len(pos0_weights), 4),
        "mean_entropy_nats": round(sum(entropies) / len(entropies), 4),
        "per_layer_pos0": [round(x, 4) for x in pos0_weights],
    }


def benchmark_generation(model: ModernGPT, seed_id: int, max_new_tokens: int, device: torch.device) -> dict:
    seed = torch.tensor([[seed_id]], dtype=torch.long, device=device)
    # Warmup call so MPS kernel compile time is excluded
    _ = model.generate(seed, max_new_tokens=16, use_kv_cache=True)
    _ = model.generate(seed, max_new_tokens=16, use_kv_cache=False)
    sync_device(device)

    t0 = time.perf_counter()
    _ = model.generate(seed, max_new_tokens=max_new_tokens, use_kv_cache=False)
    sync_device(device)
    no_cache_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = model.generate(seed, max_new_tokens=max_new_tokens, use_kv_cache=True)
    sync_device(device)
    cache_s = time.perf_counter() - t0

    return {
        "tokens": max_new_tokens,
        "no_cache_tok_s": round(max_new_tokens / no_cache_s, 1),
        "kv_cache_tok_s": round(max_new_tokens / cache_s, 1),
        "speedup": round(no_cache_s / cache_s, 2),
    }


def run_config(
    name: str,
    cfg: ModelConfig,
    use_muon: bool,
    train_data,
    val_data,
    stoi: dict,
    max_iters: int,
    eval_interval: int,
    eval_iters: int,
    batch_size: int,
    device: torch.device,
):
    torch.manual_seed(1337)
    model = ModernGPT(cfg).to(device)
    n_params = model.num_params()
    kv_bytes = model.kv_cache_bytes_per_token(bytes_per_elem=2)

    adam_lr = 6e-4
    muon_lr = 0.02
    optimizers = build_optimizers(model, use_muon=use_muon, adam_lr=adam_lr, muon_lr=muon_lr, weight_decay=0.1)
    base_lrs = [opt.param_groups[0]["lr"] for opt in optimizers]
    warmup_steps = max(20, max_iters // 10)

    print(f"\n=== {name} | params={n_params:,} | kv_cache={kv_bytes} B/tok (fp16) | muon={use_muon} ===")
    rows = []
    step_times = []
    t_start = time.perf_counter()

    for step in range(max_iters + 1):
        if step % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, batch_size, cfg.block_size, eval_iters, device)
            val_bpc = losses["val"] / math.log(2)
            tok_s = (batch_size * cfg.block_size) / (sum(step_times) / len(step_times)) if step_times else 0.0
            elapsed = time.perf_counter() - t_start
            print(
                f"  step {step:4d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| bpc {val_bpc:.4f} | {tok_s:,.0f} tok/s"
            )
            rows.append({
                "config": name,
                "params": n_params,
                "kv_bytes_per_tok": kv_bytes,
                "step": step,
                "train_loss": round(losses["train"], 4),
                "val_loss": round(losses["val"], 4),
                "val_bpc": round(val_bpc, 4),
                "tok_per_sec": round(tok_s, 1),
                "elapsed_s": round(elapsed, 2),
            })
            step_times = []

        if step == max_iters:
            break

        factor = cosine_factor(step, warmup_steps, max_iters)
        for opt, base_lr in zip(optimizers, base_lrs):
            for group in opt.param_groups:
                group["lr"] = base_lr * factor

        sync_device(device)
        t0 = time.perf_counter()

        xb, yb = get_batch(train_data, batch_size, cfg.block_size, device)
        _, loss = model(xb, yb)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

        sync_device(device)
        step_times.append(time.perf_counter() - t0)

    prompt = "Hear me, people!"
    prompt_ids = [stoi[c] for c in prompt]
    sink_stats = measure_attention_sink(model, prompt_ids, device)
    gen_stats = benchmark_generation(model, stoi["\n"], max_new_tokens=200, device=device)

    summary = {
        "config": name,
        "params": n_params,
        "kv_bytes_per_tok_fp16": kv_bytes,
        "final_train_loss": rows[-1]["train_loss"],
        "final_val_loss": rows[-1]["val_loss"],
        "final_val_bpc": rows[-1]["val_bpc"],
        "train_tok_per_sec": rows[-1]["tok_per_sec"],
        "total_train_s": rows[-1]["elapsed_s"],
        "generation": gen_stats,
        "attention_sink_probe": sink_stats,
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Stage 6 modern transformer ablation")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    train_data, val_data, stoi, _ = load_shakespeare()
    vocab_size = len(stoi)

    configs = [
        (
            "baseline_gpt2",
            ModelConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_embd=256,
                n_head=8,
                n_kv_head=8,
                n_layer=4,
                dropout=0.1,
                use_rope=False,
                use_rmsnorm=False,
                use_swiglu=False,
                use_qk_norm=False,
                tie_weights=False,
            ),
            False,
        ),
        (
            "modern_gqa_adamw",
            ModelConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_embd=256,
                n_head=8,
                n_kv_head=2,
                n_layer=4,
                dropout=0.1,
                use_rope=True,
                use_rmsnorm=True,
                use_swiglu=True,
                use_qk_norm=True,
                tie_weights=True,
            ),
            False,
        ),
        (
            "modern_gqa_muon",
            ModelConfig(
                vocab_size=vocab_size,
                block_size=args.block_size,
                n_embd=256,
                n_head=8,
                n_kv_head=2,
                n_layer=4,
                dropout=0.1,
                use_rope=True,
                use_rmsnorm=True,
                use_swiglu=True,
                use_qk_norm=True,
                tie_weights=True,
            ),
            True,
        ),
    ]

    all_rows = []
    summaries = []
    for name, cfg, use_muon in configs:
        rows, summary = run_config(
            name=name,
            cfg=cfg,
            use_muon=use_muon,
            train_data=train_data,
            val_data=val_data,
            stoi=stoi,
            max_iters=args.steps,
            eval_interval=args.eval_interval,
            eval_iters=args.eval_iters,
            batch_size=args.batch_size,
            device=device,
        )
        all_rows.extend(rows)
        summaries.append(summary)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "modern_benchmark.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with open(results_dir / "modern_summary.json", "w") as f:
        json.dump({"device": str(device), "steps": args.steps, "results": summaries}, f, indent=2)

    print("\nSaved results/modern_benchmark.csv and results/modern_summary.json")
    for s in summaries:
        g = s["generation"]
        a = s["attention_sink_probe"]
        print(
            f"{s['config']:<18} | params={s['params']:>9,} | val_loss={s['final_val_loss']:.4f} "
            f"| bpc={s['final_val_bpc']:.4f} | kv={s['kv_bytes_per_tok_fp16']:>5} B/tok "
            f"| gen={g['no_cache_tok_s']:>6.1f}->{g['kv_cache_tok_s']:>6.1f} tok/s ({g['speedup']}x) "
            f"| pos0={a['mean_pos0_attn']:.3f}"
        )


if __name__ == "__main__":
    main()
