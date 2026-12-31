"""
Stage 7: Minimal verifiable post-training from scratch (SFT -> GRPO).

Uses ModernGPT (model.py) on a deterministic 2-digit arithmetic task
(addition and subtraction, a,b in [10..99]) with strict train/test split:
  1. SFT phase: prompt tokens masked with -100 so cross-entropy trains only
     on the answer + EOS tokens. Stopped early so the base policy has real
     headroom on held-out pairs.
  2. GRPO phase (Group Relative Policy Optimization): samples G completions
     per training prompt, scores each with a programmatic exact-match reward,
     normalizes rewards within each group, and updates the policy with a
     KL penalty against the frozen SFT reference model.

Saves verified metrics to posttrain_summary.json.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, ModernGPT, build_optimizers


VOCAB = list("0123456789+-=.")  # '.' acts as EOS token
STOI = {ch: i for i, ch in enumerate(VOCAB)}
ITOS = {i: ch for i, ch in enumerate(VOCAB)}
EOS_ID = STOI["."]
PAD_ID = STOI["."]


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids: list[int]) -> str:
    return "".join(ITOS[i] for i in ids)


def build_arithmetic_dataset(seed: int = 1337, test_size: int = 500):
    """All 2-digit addition and subtraction problems, split without overlap."""
    problems = []
    for a in range(10, 100):
        for b in range(10, 100):
            problems.append((f"{a}+{b}=", str(a + b)))
            problems.append((f"{a}-{b}=", str(a - b)))
    rng = random.Random(seed)
    rng.shuffle(problems)
    test = problems[:test_size]
    train = problems[test_size:]
    return train, test


def compute_sft_batch(
    pairs: list[tuple[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build padded (x, y) batch with prompt tokens masked to -100 in y so loss
    is computed strictly on answer + EOS tokens.
    """
    seqs = []
    prompt_lens = []
    for prompt, ans in pairs:
        p_ids = encode(prompt)
        a_ids = encode(ans + ".")
        seqs.append(p_ids + a_ids)
        prompt_lens.append(len(p_ids))

    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    x = torch.full((B, max_len - 1), PAD_ID, dtype=torch.long)
    y = torch.full((B, max_len - 1), -100, dtype=torch.long)

    for i, (seq, p_len) in enumerate(zip(seqs, prompt_lens)):
        L = len(seq)
        x[i, : L - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        # Position t in x predicts seq[t+1]. Prompt ends at index p_len - 1,
        # so the first answer token is seq[p_len], predicted at t = p_len - 1.
        y[i, p_len - 1 : L - 1] = torch.tensor(seq[p_len:], dtype=torch.long)

    return x.to(device), y.to(device)


def verifiable_reward(completion: str, expected: str) -> float:
    """
    Exact programmatic reward (no reward model):
      1.0 : exact numeric match followed by EOS '.'
      0.1 : valid integer ending in '.' but wrong value
      0.0 : malformed output
    """
    if "." not in completion:
        return 0.0
    pred = completion.split(".", 1)[0]
    if pred == expected:
        return 1.0
    if pred and (pred.isdigit() or (pred[0] == "-" and pred[1:].isdigit())):
        return 0.1
    return 0.0


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Normalize rewards within each prompt group: (r - mean) / (std + eps)."""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    adv = (rewards - mean) / (std + 1e-8)
    # Zero out groups where every rollout got the exact same reward
    adv = torch.where(std < 1e-6, torch.zeros_like(adv), adv)
    return adv


@torch.no_grad()
def sample_completions(
    model: ModernGPT,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 5,
    temperature: float = 0.8,
) -> torch.Tensor:
    """Batched autoregressive sampling for equal-length prompt_ids (B, P)."""
    was_training = model.training
    model.eval()
    try:
        out = prompt_ids
        finished = torch.zeros(out.size(0), dtype=torch.bool, device=out.device)
        for _ in range(max_new_tokens):
            logits, _ = model(out)
            last = logits[:, -1, :]
            if temperature <= 0.0:
                next_tok = last.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(last / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, EOS_ID), next_tok)
            out = torch.cat([out, next_tok], dim=1)
            finished = finished | (next_tok.squeeze(-1) == EOS_ID)
        return out
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def evaluate_accuracy(
    model: ModernGPT,
    test_pairs: list[tuple[str, str]],
    device: torch.device,
    batch_size: int = 128,
) -> dict:
    """Greedy exact-match and format accuracy on held-out problems."""
    model.eval()
    exact = 0
    valid_fmt = 0
    for i in range(0, len(test_pairs), batch_size):
        chunk = test_pairs[i : i + batch_size]
        prompts = torch.tensor([encode(p) for p, _ in chunk], dtype=torch.long, device=device)
        full = sample_completions(model, prompts, max_new_tokens=5, temperature=0.0)
        p_len = prompts.size(1)
        for row, (_, expected) in zip(full.tolist(), chunk):
            comp = decode(row[p_len:])
            r = verifiable_reward(comp, expected)
            if r == 1.0:
                exact += 1
                valid_fmt += 1
            elif r > 0.0:
                valid_fmt += 1
    n = len(test_pairs)
    return {
        "n_test": n,
        "exact_match": round(exact / n, 4),
        "valid_format": round(valid_fmt / n, 4),
        "exact_count": exact,
    }


def sequence_token_logprobs(model: ModernGPT, seqs: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Log-probabilities of completion tokens seqs[:, prompt_len:]."""
    logits, _ = model(seqs[:, :-1])
    log_probs = F.log_softmax(logits, dim=-1)
    target = seqs[:, 1:]
    tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_lp[:, prompt_len - 1 :]


def completion_mask(completions: torch.Tensor) -> torch.Tensor:
    """Binary mask covering completion tokens up to and including the first EOS."""
    is_eos = completions == EOS_ID
    prior_eos = torch.cumsum(is_eos.long(), dim=1) - is_eos.long()
    return (prior_eos == 0).float()


def main():
    parser = argparse.ArgumentParser(description="Stage 7: SFT -> GRPO on verifiable arithmetic")
    parser.add_argument("--sft-steps", type=int, default=1000)
    parser.add_argument("--grpo-steps", type=int, default=400)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--grpo-prompts", type=int, default=32)
    parser.add_argument("--kl-beta", type=float, default=0.05)
    parser.add_argument("--grpo-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    train_pairs, test_pairs = build_arithmetic_dataset(seed=args.seed, test_size=500)
    # Use a small SFT slice (1,500 problems) so SFT learns the format + partial arithmetic,
    # then run GRPO on the remaining 14,200 training prompts (test 500 stays strictly held out).
    sft_pool = train_pairs[:1500]
    grpo_pool = train_pairs[1500:]

    cfg = ModelConfig(
        vocab_size=len(VOCAB),
        block_size=32,
        n_embd=128,
        n_head=4,
        n_kv_head=2,
        n_layer=3,
        dropout=0.0,
        use_rope=True,
        use_rmsnorm=True,
        use_swiglu=True,
        use_qk_norm=True,
        tie_weights=True,
    )
    model = ModernGPT(cfg).to(device)
    n_params = model.num_params()
    print(f"Model: ModernGPT ({n_params:,} params) | train={len(train_pairs)} | held-out test={len(test_pairs)}")

    # ---- Phase 1: SFT with prompt-token loss masking ----
    t0 = time.perf_counter()
    sft_opt = build_optimizers(model, use_muon=False, adam_lr=1.5e-3, weight_decay=0.01)[0]
    model.train()
    for step in range(1, args.sft_steps + 1):
        batch = rng.sample(sft_pool, 64)
        xb, yb = compute_sft_batch(batch, device)
        _, loss = model(xb, yb)
        sft_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        sft_opt.step()
        if step % 100 == 0 or step == args.sft_steps:
            print(f"  [SFT step {step:3d}/{args.sft_steps}] loss={loss.item():.4f}")

    sft_time = round(time.perf_counter() - t0, 2)
    sft_eval = evaluate_accuracy(model, test_pairs, device)
    print(f"After SFT ({sft_time}s): held-out exact_match={sft_eval['exact_match']*100:.1f}% ({sft_eval['exact_count']}/{sft_eval['n_test']})")

    # Freeze reference policy for KL regularization
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # ---- Phase 2: GRPO with verifiable exact-match reward ----
    t1 = time.perf_counter()
    grpo_opt = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, betas=(0.9, 0.95), weight_decay=0.0)
    G = args.group_size
    reward_history = []
    kl_history = []

    for step in range(1, args.grpo_steps + 1):
        chosen = rng.sample(grpo_pool, args.grpo_prompts)
        # All 2-digit prompts have identical length 6 ("42+19="), batch cleanly
        prompt_ids = torch.tensor([encode(p) for p, _ in chosen], dtype=torch.long, device=device)
        prompt_len = prompt_ids.size(1)

        # Repeat each prompt G times -> (P * G, prompt_len)
        rep_prompts = prompt_ids.repeat_interleave(G, dim=0)
        seqs = sample_completions(model, rep_prompts, max_new_tokens=5, temperature=0.7)

        # Score each rollout with programmatic verifier
        comp_tokens = seqs[:, prompt_len:]
        rewards_list = []
        for idx, row in enumerate(comp_tokens.tolist()):
            expected = chosen[idx // G][1]
            rewards_list.append(verifiable_reward(decode(row), expected))
        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device).view(args.grpo_prompts, G)
        adv = group_advantages(rewards).view(-1)  # (P * G,)

        mask = completion_mask(comp_tokens)  # (P * G, T_comp)
        tok_counts = mask.sum(dim=1).clamp_min(1.0)

        model.train()
        policy_lp = sequence_token_logprobs(model, seqs, prompt_len)
        with torch.no_grad():
            ref_lp = sequence_token_logprobs(ref_model, seqs, prompt_len)

        # Per-token Schulman approximate KL: exp(ref - pol) - (ref - pol) - 1
        log_ratio = ref_lp - policy_lp
        approx_kl = (torch.exp(log_ratio) - log_ratio - 1.0) * mask
        mean_kl = (approx_kl.sum(dim=1) / tok_counts).mean()

        # Sequence-level REINFORCE / GRPO objective (single update per rollout batch)
        seq_lp = (policy_lp * mask).sum(dim=1) / tok_counts
        pg_loss = -(adv.detach() * seq_lp).mean()
        loss = pg_loss + args.kl_beta * mean_kl

        grpo_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grpo_opt.step()

        mean_r = rewards.mean().item()
        reward_history.append(mean_r)
        kl_history.append(mean_kl.item())

        if step % 60 == 0 or step == args.grpo_steps:
            ev = evaluate_accuracy(model, test_pairs, device)
            print(
                f"  [GRPO step {step:3d}/{args.grpo_steps}] mean_reward={mean_r:.3f} "
                f"kl={mean_kl.item():.4f} held_out_exact={ev['exact_match']*100:.1f}%"
            )

    grpo_time = round(time.perf_counter() - t1, 2)
    grpo_eval = evaluate_accuracy(model, test_pairs, device)
    gain_pp = round((grpo_eval["exact_match"] - sft_eval["exact_match"]) * 100.0, 2)

    summary = {
        "device": str(device),
        "task": "2-digit addition and subtraction (a,b in 10..99)",
        "model_params": n_params,
        "sft_pool_size": len(sft_pool),
        "grpo_pool_size": len(grpo_pool),
        "test_size": len(test_pairs),
        "sft": {
            "steps": args.sft_steps,
            "time_s": sft_time,
            **sft_eval,
        },
        "grpo": {
            "steps": args.grpo_steps,
            "group_size": args.group_size,
            "prompts_per_step": args.grpo_prompts,
            "kl_beta": args.kl_beta,
            "time_s": grpo_time,
            "final_mean_reward": round(reward_history[-1], 4),
            "final_kl": round(kl_history[-1], 4),
            **grpo_eval,
        },
        "exact_match_gain_pp": gain_pp,
    }
    out_path = ROOT / "results" / "posttrain_summary.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved results/posttrain_summary.json")
    print(
        f"Summary: SFT {sft_eval['exact_match']*100:.1f}% -> GRPO {grpo_eval['exact_match']*100:.1f}% "
        f"({gain_pp:+.1f} pp on {len(test_pairs)} unseen test problems)"
    )


if __name__ == "__main__":
    main()
