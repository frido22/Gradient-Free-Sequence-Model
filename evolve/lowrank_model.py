import math
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LowRankConfig:
    vocab_size: int
    seq_len: int
    d_model: int = 192
    n_layers: int = 2
    n_heads: int = 2
    rank: int = 8  # low-rank for projections and head
    rope: bool = False  # keep simple: sinusoidal abs pos by default
    tanh_scale: float = 0.7  # scale on low-rank factors after tanh
    evolve_embed: bool = False  # optionally evolve token embeddings
    emb_rank: int = 0  # if 0, use rank


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # no grads; but keep as autograd-disabled parameters
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * norm_x


def sinusoidal_positions(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    pe = torch.zeros(seq_len, d_model, device=device)
    position = torch.arange(0, seq_len, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, device=device) * (-math.log(10_000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class LowRankAttentionModel(nn.Module):
    """
    Two-layer transformer-style attention-only model with low-rank Q/K/V/O and low-rank classifier head.
    All parameters are set by a flat genome via set_genome(); the module itself has no trainable params.
    """

    def __init__(self, cfg: LowRankConfig, device: torch.device):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.device = device

        # Fixed non-evolved parts
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        with torch.no_grad():
            nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
            if self.token_embed.padding_idx is not None:
                self.token_embed.weight[self.token_embed.padding_idx].zero_()

        self.pos_cache = sinusoidal_positions(cfg.seq_len, cfg.d_model, device)
        self.norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(cfg.n_layers)])

        # Storage for evolved factors per layer: (U_q,V_q,U_k,V_k,U_v,V_v,U_o,V_o)
        self.factors: List[torch.Tensor] = []  # populated by set_genome
        # Classifier head low-rank factors
        self.head_factors: Tuple[torch.Tensor, torch.Tensor] = (torch.empty(0), torch.empty(0))

        # Register buffers for causal mask
        causal = torch.triu(torch.ones(cfg.seq_len, cfg.seq_len, device=device), diagonal=1).bool()
        self.register_buffer("causal_mask", causal, persistent=False)

        # move entire module to target device before disabling grads (important for MPS/Embedding)
        self.to(self.device)

        # disable gradients
        for p in self.parameters():
            p.requires_grad_(False)

    def genome_size(self) -> int:
        d = self.cfg.d_model
        r = self.cfg.rank
        L = self.cfg.n_layers
        # per projection: U (d x r) + V (d x r) -> 2*d*r
        per_proj = 2 * d * r
        per_layer = 4 * per_proj  # q,k,v,o
        layers_total = L * per_layer
        # head low-rank: U (d x r) + V (vocab x r)
        head = d * r + self.cfg.vocab_size * r
        total = layers_total + head
        if self.cfg.evolve_embed:
            re = self.cfg.emb_rank if self.cfg.emb_rank > 0 else r
            total += self.cfg.vocab_size * re + d * re
        return total

    def set_genome(self, z: torch.Tensor):
        """Slice flat vector z into low-rank factors and cache them on device.
        We apply tanh then scale to stabilize (tanh_scale).
        """
        cfg = self.cfg
        d, r, L = cfg.d_model, cfg.rank, cfg.n_layers
        s = cfg.tanh_scale
        expected = self.genome_size()
        assert z.numel() == expected, f"Genome size {z.numel()} != expected {expected}"

        idx = 0
        # Optional: evolve embeddings first
        if cfg.evolve_embed:
            re = cfg.emb_rank if cfg.emb_rank > 0 else r
            Ue = z[idx : idx + self.cfg.vocab_size * re].view(self.cfg.vocab_size, re)
            idx += self.cfg.vocab_size * re
            Ve = z[idx : idx + d * re].view(d, re)
            idx += d * re
            Ue = s * torch.tanh(Ue).to(self.device)
            Ve = s * torch.tanh(Ve).to(self.device)
            with torch.no_grad():
                self.token_embed.weight.data.copy_(Ue @ Ve.t())
        factors: List[torch.Tensor] = []
        for _ in range(L):
            layer_f = []
            for _name in ("q", "k", "v", "o"):
                # U (d x r)
                U = z[idx : idx + d * r].view(d, r)
                idx += d * r
                # V (d x r)
                V = z[idx : idx + d * r].view(d, r)
                idx += d * r
                # stabilize
                U = s * torch.tanh(U)
                V = s * torch.tanh(V)
                layer_f.extend([U.to(self.device), V.to(self.device)])
            factors.append(layer_f)
        # head factors
        U_h = z[idx : idx + d * r].view(d, r)
        idx += d * r
        V_h = z[idx : idx + self.cfg.vocab_size * r].view(self.cfg.vocab_size, r)
        idx += self.cfg.vocab_size * r
        U_h = s * torch.tanh(U_h)
        V_h = s * torch.tanh(V_h)
        self.factors = factors
        self.head_factors = (U_h.to(self.device), V_h.to(self.device))
        assert idx == expected

    def _proj(self, x: torch.Tensor, U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d), U:(d,r), V:(d,r)
        # W = U @ V.T, compute x @ W without materializing: x @ (U @ V.T) = (x @ U) @ V.T
        return (x @ U) @ V.t()

    def _mh_attention(self, x: torch.Tensor, layer_factors: List[torch.Tensor]) -> torch.Tensor:
        B, T, D = x.shape
        H = self.cfg.n_heads
        Hd = D // H
        Uq, Vq, Uk, Vk, Uv, Vv, Uo, Vo = layer_factors
        q = self._proj(x, Uq, Vq).view(B, T, H, Hd)
        k = self._proj(x, Uk, Vk).view(B, T, H, Hd)
        v = self._proj(x, Uv, Vv).view(B, T, H, Hd)

        # scaled dot-product attention with causal mask
        q = q.transpose(1, 2)  # (B, H, T, Hd)
        k = k.transpose(1, 2)  # (B, H, T, Hd)
        v = v.transpose(1, 2)  # (B, H, T, Hd)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(Hd)
        att.masked_fill_(self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0), float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v  # (B, H, T, Hd)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        # output projection
        y = self._proj(y, Uo, Vo)
        return y

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, T) int64
        B, T = tokens.shape
        assert T <= self.cfg.seq_len
        x = self.token_embed(tokens.to(self.device))  # (B, T, D)
        # add sinusoidal positions (broadcast)
        x = x + self.pos_cache[:T].unsqueeze(0)

        for l in range(self.cfg.n_layers):
            x = x + self._mh_attention(self.norms[l](x), self.factors[l])

        # classifier head low-rank: logits = x @ (U_h @ V_h.T)
        U_h, V_h = self.head_factors
        logits = (x @ U_h) @ V_h.t()  # (B, T, vocab)
        return logits
