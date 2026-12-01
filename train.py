"""
train.py -- byte-level GPT with Muon, RoPE, and a causal word-prefix embedding.

Final stdout line:
  RESULT {"val_bpb": ..., "train_steps": ..., "train_seconds": ...,
          "peak_vram_mb": ..., "params_m": ..., "tokens_seen": ...}
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import prepare


@dataclass
class GPTConfig:
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    seq_len: int = 512
    dropout: float = 0.0
    vocab_size: int = 256
    bias: bool = False
    mlp_hidden: int = 1024


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (without mean subtraction)."""
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _rotate_half(x):
    """Negate-and-swap halves. Paired with cos/sin of full head dim, not D/2."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, use_v_residual: bool = False):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout_p = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Value residual (ResFormer): layers > 0 mix in layer 0's values.
        # g = sigmoid(v_gate), initialized at 0.0 -> g = 0.5.
        self.use_v_residual = use_v_residual
        if use_v_residual:
            self.v_gate = nn.Parameter(torch.zeros(1))
        head_dim = cfg.n_embd // cfg.n_head
        assert head_dim % 2 == 0, "RoPE requires even head dim"
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(cfg.seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        # Cat to full head dim. e146 crashed multiplying (..., 64) by (..., 32).
        emb = torch.cat((freqs, freqs), dim=-1)
        assert emb.size(-1) == head_dim
        self.register_buffer("rope_cos", emb.cos(), persistent=True)
        self.register_buffer("rope_sin", emb.sin(), persistent=True)

    def _apply_rotary(self, q, k):
        # q, k: (B, H, T, D); cached cos/sin: (seq_len, D) -> (1, 1, T, D).
        t = q.size(2)
        cos = self.rope_cos[:t].to(dtype=q.dtype)[None, None, :, :]
        sin = self.rope_sin[:t].to(dtype=q.dtype)[None, None, :, :]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        return q, k

    def forward(self, x, v0=None):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.use_v_residual and v0 is not None:
            g = torch.sigmoid(self.v_gate).to(v.dtype)
            v = (1.0 - g) * v + g * v0.to(v.dtype)
        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        q, k = self._apply_rotary(q, k)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), v


class MLP(nn.Module):
    """SwiGLU MLP."""
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.mlp_hidden
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.c_gate = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, use_v_residual: bool = False):
        super().__init__()
        self.ln_1 = RMSNorm(cfg.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(cfg, use_v_residual=use_v_residual)
        self.ln_2 = RMSNorm(cfg.n_embd, eps=1e-5)
        self.mlp = MLP(cfg)

    def forward(self, x, v0=None):
        a, v = self.attn(self.ln_1(x), v0)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, v


def word_prefix_keys(idx):
    """Hash the last <=12 letters of the current word, using only idx[:, :t+1].

    For chronological folded bytes c0,...,cn, the hash is
    (...((c0 * 31 + c1) * 31 + c2)... + cn) mod 16381.
    A non-letter terminates the backward scan. Sequence starts are boundaries.
    """
    T = idx.size(1)
    folded = torch.where((idx >= 65) & (idx <= 90), idx + 32, idx)
    letters = (folded >= 97) & (folded <= 122)
    alive = letters
    keys = torch.zeros_like(idx)
    power = 1
    for offset in range(min(12, T)):
        if offset == 0:
            previous = folded
        else:
            previous = F.pad(folded[:, :T - offset], (offset, 0), value=0)
        alive = alive & (previous >= 97) & (previous <= 122)
        keys = (keys + torch.where(alive, previous, 0) * power) % 16381
        power = (power * 31) % 16381
    return keys, letters


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
                drop=nn.Dropout(cfg.dropout),
                h=nn.ModuleList(
                    [Block(cfg, use_v_residual=(i > 0)) for i in range(cfg.n_layer)]
                ),
                ln_f=RMSNorm(cfg.n_embd, eps=1e-5),
            )
        )
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        self.wword = nn.Embedding(16381, cfg.n_embd)
        nn.init.zeros_(self.wword.weight)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.cfg.seq_len, f"sequence length {T} exceeds block size {self.cfg.seq_len}"
        tok_emb = self.transformer.wte(idx)
        keys, letters = word_prefix_keys(idx)
        word_emb = self.wword(keys) * letters.unsqueeze(-1)
        x = self.transformer.drop(tok_emb + word_emb)
        v0 = None
        for block in self.transformer.h:
            x, v = block(x, v0)
            if v0 is None:
                v0 = v
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), reduction="mean"
            )
        return logits, loss

    def configure_optimizers(self, weight_decay, lr, betas, muon_lr, muon_momentum=0.95):
        """Muon for block matrices; AdamW for embeddings and 1D parameters."""
        muon_params, emb_params, no_decay = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() == 2 and name.startswith("transformer.h."):
                muon_params.append(p)
            elif p.dim() >= 2:
                emb_params.append(p)
            else:
                no_decay.append(p)
        groups = [
            {"params": emb_params, "weight_decay": weight_decay, "lr_mult": 1.0},
            {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
        ]
        adamw = torch.optim.AdamW(groups, lr=lr, betas=betas)
        muon = Muon(muon_params, lr=muon_lr, momentum=muon_momentum, ns_steps=5)
        for g in muon.param_groups:
            g["lr_mult"] = muon_lr / lr
        return [adamw, muon]


@torch.no_grad()
def check_causality(model):
    """Synthetic-only, eager CPU float32 audit before compilation and training."""
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(90210)
            nn.init.normal_(model.wword.weight, mean=0.0, std=0.02)
            T = min(32, model.cfg.seq_len)
            random_bytes = torch.randint(0, 256, (2, T))
            # Also exercise long letter runs, mixed case, and word boundaries.
            letter_bytes = torch.randint(97, 123, (2, T))
            letter_bytes[:, ::3] -= 32
            letter_bytes[0, 16] = 32
            for idx in (random_bytes, letter_bytes):
                keys, mask = word_prefix_keys(idx)
                logits, _ = model(idx)
                for t0 in (1, 7, 13, 23, T - 1):
                    if not 0 < t0 < T:
                        continue
                    changed = idx.clone()
                    suffix = changed[:, t0:]
                    changed[:, t0:] = (suffix + torch.randint(1, 256, suffix.shape)) % 256
                    new_keys, new_mask = word_prefix_keys(changed)
                    assert torch.equal(keys[:, :t0], new_keys[:, :t0]), "Noncausal hash keys"
                    assert torch.equal(mask[:, :t0], new_mask[:, :t0]), "Noncausal letter mask"
                    new_logits, _ = model(changed)
                    error = (logits[:, :t0] - new_logits[:, :t0]).abs().max().item()
                    assert error < 1e-4, f"Noncausal logits: t0={t0}, max_error={error}"
    finally:
        nn.init.zeros_(model.wword.weight)
        model.train(was_training)
    print("CAUSALITY_CHECK PASS", flush=True)


def zeropower_ns(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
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
    return X


class Muon(torch.optim.Optimizer):
    """Nesterov momentum + Newton-Schulz orthogonalized updates, no weight decay."""
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            m = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(m).add_(g)
                g = g.add(buf, alpha=m)
                o = zeropower_ns(g, group["ns_steps"])
                o = o * max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(o.to(p.dtype), alpha=-lr)


def lr_at_step(step, warmup_steps, total_steps_estimate, max_lr, min_lr_ratio=0.1):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if total_steps_estimate <= warmup_steps:
        return max_lr
    progress = (step - warmup_steps) / max(1, (total_steps_estimate - warmup_steps))
    progress = min(progress, 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = max_lr * min_lr_ratio
    return min_lr + coeff * (max_lr - min_lr)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def train(args):
    device = get_device()
    torch.manual_seed(1337)
    np.random.seed(1337)
    smoke = args.smoke
    if smoke:
        n_layer, n_embd, n_head = 2, 64, 2
        seq_len = 64
        batch_size = 8
        time_budget = min(20.0, float(os.environ.get("TIME_BUDGET_S", 20.0)))
        eval_max_batches = 4
        eval_batch_size = 8
        mlp_hidden = 128
    else:
        n_layer, n_embd, n_head = 6, 384, 6
        seq_len = 1024
        batch_size = 32
        time_budget = float(os.environ.get("TIME_BUDGET_S", prepare.TIME_BUDGET))
        eval_max_batches = 200
        eval_batch_size = 32
        mlp_hidden = 1024

    cfg = GPTConfig(
        n_layer=n_layer, n_head=n_head, n_embd=n_embd,
        seq_len=seq_len, dropout=0.0, vocab_size=256, mlp_hidden=mlp_hidden,
    )
    prepare.prepare(smoke=smoke)
    model = GPT(cfg)
    check_causality(model)
    model = model.to(device)
    params_m = model.num_params() / 1e6
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16
    try:
        compiled_model = torch.compile(model)
        run_model = compiled_model
    except Exception as e:
        print(f"[train] torch.compile unavailable ({e}); running eager", flush=True)
        run_model = model

    max_lr = 1.2e-3
    optimizers = model.configure_optimizers(
        weight_decay=0.1, lr=max_lr, betas=(0.9, 0.95), muon_lr=0.02, muon_momentum=0.95
    )
    warmup_steps = 100
    total_steps_estimate = 4100
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Warmup / compile step, excluded from the wall-clock training budget.
    x, y = prepare.get_batch("train", batch_size, seq_len, device)
    with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
        _, loss = run_model(x, y)
    loss.backward()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()

    step = 0
    tokens_seen = 0
    t_start = time.time()
    last_log_t = t_start
    last_log_tokens = 0
    while True:
        elapsed = time.time() - t_start
        if elapsed >= time_budget:
            break
        lr = lr_at_step(step, warmup_steps, total_steps_estimate, max_lr)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)
        x, y = prepare.get_batch("train", batch_size, seq_len, device)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
            _, loss = run_model(x, y)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()
        step += 1
        tokens_seen += batch_size * seq_len
        if step % 50 == 0:
            now = time.time()
            dt = now - last_log_t
            dtok = tokens_seen - last_log_tokens
            toks_per_sec = dtok / dt if dt > 0 else 0.0
            print(
                f"[train] step={step} loss={loss.item():.4f} tok/s={toks_per_sec:.0f} "
                f"elapsed={elapsed:.1f}s/{time_budget:.0f}s",
                flush=True,
            )
            last_log_t = now
            last_log_tokens = tokens_seen

    train_seconds = time.time() - t_start
    peak_vram_mb = 0.0
    if device == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    val_bpb = prepare.evaluate_bpb(
        model, batch_size=eval_batch_size, max_batches=eval_max_batches,
        seq_len=seq_len, device=device,
    )
    result = {
        "val_bpb": float(val_bpb),
        "train_steps": int(step),
        "train_seconds": float(train_seconds),
        "peak_vram_mb": float(peak_vram_mb),
        "params_m": float(params_m),
        "tokens_seen": int(tokens_seen),
    }
    print("RESULT " + json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny config, fast CPU smoke test")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
