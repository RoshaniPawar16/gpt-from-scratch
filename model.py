"""
Stage 6: Modern decoder-only transformer building blocks.

Shared module for comparing 2019 GPT-2 choices (LayerNorm, absolute positions,
ReLU MLP, MHA, AdamW) against current decoder defaults (RMSNorm, RoPE, SwiGLU,
GQA, QK-Norm, batched SDPA, KV-cache, Muon).
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 65
    block_size: int = 128
    n_embd: int = 256
    n_head: int = 8
    n_kv_head: int = 2
    n_layer: int = 4
    dropout: float = 0.1
    use_rope: bool = True
    use_rmsnorm: bool = True
    use_swiglu: bool = True
    use_qk_norm: bool = True
    tie_weights: bool = True
    rope_theta: float = 10000.0

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, "n_embd must divide by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must divide by n_kv_head"

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean centering, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


def make_norm(dim: int, use_rmsnorm: bool) -> nn.Module:
    return RMSNorm(dim) if use_rmsnorm else nn.LayerNorm(dim)


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued cos/sin tables for rotary embeddings (MPS-safe)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary embedding to x of shape (B, H, T, D).
    cos, sin have shape (T, D // 2).
    """
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    cos = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, T, D // 2)
    sin = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """
    Batched multi-head / grouped-query causal self-attention with optional
    QK-Norm, RoPE, F.scaled_dot_product_attention, and KV-cache.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.use_rope = cfg.use_rope
        self.use_qk_norm = cfg.use_qk_norm
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None

        # Expand KV heads to match Q heads when using GQA
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        attn_weights = None
        if return_attn:
            # Explicit path for attention weight inspection
            scale = self.head_dim ** -0.5
            scores = torch.matmul(q, k_attn.transpose(-2, -1)) * scale
            S = k_attn.size(2)
            if T > 1:
                mask = torch.ones((T, S), device=x.device, dtype=torch.bool).tril(diagonal=S - T)
                scores = scores.masked_fill(~mask, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            y = torch.matmul(attn_weights, v_attn)
        else:
            drop_p = self.dropout if self.training else 0.0
            # During single-token KV-cached decode, the single query attends to all past keys
            is_causal = past_kv is None and T > 1
            if past_kv is not None and T > 1:
                S = k_attn.size(2)
                attn_mask = torch.ones((T, S), device=x.device, dtype=torch.bool).tril(diagonal=S - T)
                y = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, dropout_p=drop_p)
            else:
                y = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal, dropout_p=drop_p)

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        y = self.resid_drop(self.o_proj(y))
        return y, present_kv, attn_weights


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block with 8/3 hidden width (rounded to 64)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        raw_hidden = int((8 * cfg.n_embd) / 3)
        hidden = ((raw_hidden + 63) // 64) * 64
        self.w_gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ReLUMLP(nn.Module):
    """Standard 4x ReLU feed-forward block (baseline for ablations)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.relu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = make_norm(cfg.n_embd, cfg.use_rmsnorm)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = make_norm(cfg.n_embd, cfg.use_rmsnorm)
        self.ffn = SwiGLU(cfg) if cfg.use_swiglu else ReLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_attn: bool = False,
    ):
        attn_out, present_kv, attn_weights = self.attn(
            self.norm1(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            past_kv=past_kv,
            use_cache=use_cache,
            return_attn=return_attn,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, present_kv, attn_weights


class ModernGPT(nn.Module):
    """Configurable decoder-only LM supporting both GPT-2 baseline and modern blocks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_embedding = None if cfg.use_rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = make_norm(cfg.n_embd, cfg.use_rmsnorm)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        if cfg.use_rope:
            cos, sin = precompute_rope_cache(cfg.block_size * 4, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layer)
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            if isinstance(block.ffn, SwiGLU):
                nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)
            else:
                nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2) -> int:
        """Total KV-cache memory in bytes per cached token across all layers."""
        # 2 tensors (K and V) * n_layer * n_kv_head * head_dim * dtype_bytes
        return 2 * self.cfg.n_layer * self.cfg.n_kv_head * self.cfg.head_dim * bytes_per_elem

    def _get_rope(self, start_pos: int, seq_len: int, device: torch.device):
        if not self.cfg.use_rope:
            return None, None
        needed = start_pos + seq_len
        if self.rope_cos is None or needed > self.rope_cos.size(0):
            cos, sin = precompute_rope_cache(needed, self.cfg.head_dim, self.cfg.rope_theta, device=device)
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos[start_pos:needed], self.rope_sin[start_pos:needed]

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        return_attn: bool = False,
    ):
        B, T = idx.shape
        start_pos = past_kvs[0][0].size(2) if past_kvs is not None else 0

        x = self.token_embedding(idx)
        if self.pos_embedding is not None:
            pos = torch.arange(start_pos, start_pos + T, device=idx.device)
            x = x + self.pos_embedding(pos)

        rope_cos, rope_sin = self._get_rope(start_pos, T, idx.device)

        new_kvs = [] if use_cache else None
        all_attn = [] if return_attn else None

        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv, attn_w = block(
                x,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                past_kv=layer_past,
                use_cache=use_cache,
                return_attn=return_attn,
            )
            if use_cache:
                new_kvs.append(present_kv)
            if return_attn:
                all_attn.append(attn_w)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        if use_cache or return_attn:
            return logits, loss, new_kvs, all_attn
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float | None = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            past_kvs = None
            out = idx

            for step in range(max_new_tokens):
                if use_kv_cache:
                    if step == 0:
                        # Prefill: truncate only if absolute positions cap context
                        inp = out[:, -self.cfg.block_size:] if not self.cfg.use_rope else out
                    else:
                        if not self.cfg.use_rope and past_kvs is not None and past_kvs[0][0].size(2) >= self.cfg.block_size:
                            # Absolute pos embeddings cannot exceed block_size; drop cache and re-window
                            past_kvs = None
                            inp = out[:, -self.cfg.block_size:]
                        else:
                            inp = out[:, -1:]
                    logits, _, past_kvs, _ = self(inp, past_kvs=past_kvs, use_cache=True)
                else:
                    inp = out[:, -self.cfg.block_size:]
                    logits, _ = self(inp)

                logits_last = logits[:, -1, :] / max(temperature, 1e-5)
                probs = F.softmax(logits_last, dim=-1)

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = (cum_probs - sorted_probs) > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    next_rel = torch.multinomial(sorted_probs, num_samples=1)
                    next_tok = sorted_idx.gather(-1, next_rel)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)

                out = torch.cat([out, next_tok], dim=1)

            return out
        finally:
            if was_training:
                self.train()


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Approximate orthogonalization of a 2D gradient matrix via 5 Newton-Schulz
    iterations (Jordan et al., Muon optimizer). Runs in float32 on MPS for stability.
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """
    Muon optimizer for 2D hidden weight matrices.
    Uses Nesterov momentum followed by Newton-Schulz orthogonalization.
    Embeddings, lm_head, and 1D norm weights should use AdamW instead.
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.01, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)
                # Nesterov lookahead
                update = g.add(buf, alpha=mu)
                orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Aspect-ratio scaling keeps RMS update magnitude consistent across matrix shapes
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)

        return loss


def build_optimizers(
    model: ModernGPT,
    use_muon: bool = False,
    adam_lr: float = 3e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
) -> list[torch.optim.Optimizer]:
    """
    Build decoupled optimizers:
    - Weight decay only on 2D projection weights (never on norms, biases, or embeddings).
    - When use_muon=True, 2D hidden block weights use Muon; embeddings/head/1D params use AdamW.
    """
    muon_params = []
    decay_params = []
    nodecay_params = []

    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))

        is_embed_or_head = "embedding" in name or "lm_head" in name
        if p.ndim == 2 and not is_embed_or_head:
            if use_muon:
                muon_params.append(p)
            else:
                decay_params.append(p)
        else:
            nodecay_params.append(p)

    optimizers: list[torch.optim.Optimizer] = []
    adam_groups = []
    if decay_params:
        adam_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if nodecay_params:
        adam_groups.append({"params": nodecay_params, "weight_decay": 0.0})
    if adam_groups:
        optimizers.append(torch.optim.AdamW(adam_groups, lr=adam_lr, betas=(0.9, 0.95)))
    if muon_params:
        optimizers.append(Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=0.01))
    return optimizers
