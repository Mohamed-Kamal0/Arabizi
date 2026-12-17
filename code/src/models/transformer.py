"""Shared encoder and decoder for the character CNN Transformer.

Architectural highlights:
- Pre-Norm (RMSNorm) Transformer blocks for rock-solid deep gradient flow.
- SwiGLU (or GELU) feed-forward layers.
- Rotary Positional Embeddings (RoPE) on encoder & decoder self-attention + subtle sinusoidal PE
  for cross-attention positional anchoring.
- Learnable Soft Diagonal Cross-Attention Bias encouraging monotonic phonetic alignment.
- Weight-tied target embeddings and output projection.
- Optional Auxiliary CTC encoder loss (zero inference cost) for sharper phonetic alignment.
- Exact KV-cached incremental decoding for fast greedy and batched beam search.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from ..data.tokenizer import CharacterTokenizer, PAD_ID
from .layers import (
    PreNormDecoderLayer,
    PreNormEncoderLayer,
    SinusoidalPositionalEncoding,
    SoftDiagonalBias,
    make_norm,
)


class CharacterTransformerSeq2Seq(nn.Module):
    """Transformer backbone. The CNN subclass supplies the source embeddings."""

    arch_name = "char_transformer"

    def __init__(self, config: Dict[str, Any], tokenizer: CharacterTokenizer) -> None:
        super().__init__()
        self.config = dict(config)
        d = int(config.get("d_model", 384))
        nhead = int(config.get("nhead", 8))
        enc_layers = int(config.get("enc_layers", 6))
        dec_layers = int(config.get("dec_layers", 6))
        ffn_dim = int(config.get("ffn_dim", 4 * d))
        dropout = float(config.get("dropout", 0.1))
        activation = str(config.get("activation", "swiglu"))
        norm_type = str(config.get("norm_type", "rmsnorm"))
        use_rope = bool(config.get("use_rope", True))
        max_len = int(config.get("max_pos_len", 768))

        self.d_model = d
        self.nhead = nhead
        self.use_rope = use_rope
        self.use_diagonal_bias = bool(config.get("use_diagonal_bias", True))
        self.use_ctc = bool(config.get("ctc_weight", 0.0) > 0.0)

        self.src_emb = nn.Embedding(tokenizer.src_vocab_size, d, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tokenizer.tgt_vocab_size, d, padding_idx=PAD_ID)
        self.pos_enc = SinusoidalPositionalEncoding(d, max_len=max_len)
        self.emb_drop = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList(
            [
                PreNormEncoderLayer(
                    d, nhead, ffn_dim, dropout,
                    activation=activation, norm_type=norm_type, use_rope=use_rope, max_len=max_len,
                )
                for _ in range(enc_layers)
            ]
        )
        self.encoder_norm = make_norm(d, norm_type)

        self.decoder_layers = nn.ModuleList(
            [
                PreNormDecoderLayer(
                    d, nhead, ffn_dim, dropout,
                    activation=activation, norm_type=norm_type, use_rope=use_rope, max_len=max_len,
                )
                for _ in range(dec_layers)
            ]
        )
        self.decoder_norm = make_norm(d, norm_type)

        self.diag_bias = (
            SoftDiagonalBias(nhead, init_strength=float(config.get("diag_bias_init", 0.25)))
            if self.use_diagonal_bias
            else None
        )

        self.out_proj = nn.Linear(d, tokenizer.tgt_vocab_size, bias=False)
        self.out_proj.weight = self.tgt_emb.weight  # weight tying

        self.ctc_head = nn.Linear(d, tokenizer.tgt_vocab_size) if self.use_ctc else None
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.src_emb.weight, std=self.d_model ** -0.5)
        nn.init.normal_(self.tgt_emb.weight, std=self.d_model ** -0.5)
        with torch.no_grad():
            self.src_emb.weight[PAD_ID].zero_()
            self.tgt_emb.weight[PAD_ID].zero_()

    def _embed_source(
        self,
        src_ids: torch.Tensor,
        src_pad_mask: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.src_emb(src_ids) * math.sqrt(self.d_model)
        # Always add sinusoidal PE so cross-attention (which doesn't use RoPE) has explicit absolute coordinates
        x = self.pos_enc(x, offset=0)
        return self.emb_drop(x)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids.eq(PAD_ID)
        x = self._embed_source(src_ids, src_pad_mask, src_boundaries, src_word_groups)
        src_bias = torch.zeros_like(src_pad_mask, dtype=x.dtype).masked_fill(src_pad_mask, float("-inf"))[:, None, None, :]
        for layer in self.encoder_layers:
            x = layer(x, src_bias=src_bias)
        memory = self.encoder_norm(x)
        return memory, src_pad_mask

    def _cross_bias(
        self,
        src_pad_mask: torch.Tensor,
        tgt_positions: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        pad_bias = torch.zeros_like(src_pad_mask, dtype=dtype).masked_fill(src_pad_mask, float("-inf"))[:, None, None, :]
        if self.diag_bias is None:
            return pad_bias
        src_lens = (~src_pad_mask).sum(dim=1)
        return pad_bias + self.diag_bias(tgt_positions, src_pad_mask.size(1), src_lens, dtype=dtype)

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        y = self.emb_drop(self.pos_enc(self.tgt_emb(tgt_in) * math.sqrt(self.d_model), offset=0))
        tgt_positions = torch.arange(tgt_in.size(1), device=tgt_in.device)
        cross_bias = self._cross_bias(src_pad_mask, tgt_positions, dtype=y.dtype)
        for layer in self.decoder_layers:
            y, _ = layer(y, memory, self_bias=None, cross_bias=cross_bias, is_causal=True, rope_offset=0)
        return self.out_proj(self.decoder_norm(y))

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
        return_ctc: bool = False,
    ) -> Any:
        memory, src_pad_mask = self.encode(src_ids, src_boundaries, src_word_groups)
        logits = self.decode(tgt_in, memory, src_pad_mask)
        if return_ctc and self.ctc_head is not None:
            return logits, self.ctc_head(memory)
        return logits

    # ------------------------------------------------------------------
    # Exact KV-cached incremental decoding interface (greedy & beam)
    # ------------------------------------------------------------------
    def init_decoder_state(self, memory: torch.Tensor, src_pad_mask: torch.Tensor, max_steps: int = 384) -> Dict[str, Any]:
        cross_kv = [layer.cross_attn.project_kv(memory) for layer in self.decoder_layers]
        b = memory.size(0)
        head_dim = self.d_model // self.nhead
        cap = max(64, int(max_steps))
        self_kv: List[Tuple[torch.Tensor, torch.Tensor, int]] = [
            (
                torch.empty((b, self.nhead, cap, head_dim), device=memory.device, dtype=memory.dtype),
                torch.empty((b, self.nhead, cap, head_dim), device=memory.device, dtype=memory.dtype),
                0,
            )
            for _ in self.decoder_layers
        ]
        pad_bias = torch.zeros_like(src_pad_mask, dtype=memory.dtype).masked_fill(src_pad_mask, float("-inf"))[:, None, None, :]
        state: Dict[str, Any] = {
            "memory": memory,
            "src_pad_mask": src_pad_mask,
            "cross_kv": cross_kv,
            "self_kv": self_kv,
            "pad_bias": pad_bias,
            "diag_j": None,
            "diag_inv_sigma": None,
            "diag_strength": None,
        }
        if self.diag_bias is not None:
            src_lens = (~src_pad_mask).sum(dim=1)
            state["diag_j"] = torch.arange(src_pad_mask.size(1), device=memory.device, dtype=torch.float32)
            state["diag_inv_sigma"] = 1.0 / (5.0 + 0.08 * src_lens.float()).clamp_min(4.0)
            state["diag_strength"] = torch.nn.functional.softplus(self.diag_bias.raw_strength)
        return state

    def decode_step(
        self,
        token: torch.Tensor,  # [B]
        step: int,
        state: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        y = self.pos_enc(self.tgt_emb(token.unsqueeze(1)) * math.sqrt(self.d_model), offset=step)
        pad_bias = state["pad_bias"]
        if pad_bias.dtype != y.dtype:
            pad_bias = pad_bias.to(y.dtype)
        if self.diag_bias is not None and state.get("diag_j") is not None:
            delta = state["diag_j"] - (self.diag_bias.expected_src_per_tgt * float(step))
            penalty = (-0.5 * (delta[None, :] * state["diag_inv_sigma"][:, None]).square()).clamp_min(-8.0)
            cross_bias = pad_bias + (state["diag_strength"] * penalty[:, None, None, :]).to(y.dtype)
        else:
            cross_bias = pad_bias
        new_self_kv: List[Any] = []
        for i, layer in enumerate(self.decoder_layers):
            y, kv = layer(
                y,
                state["memory"],
                self_bias=None,
                cross_bias=cross_bias,
                is_causal=False,
                self_past_kv=state["self_kv"][i],
                cross_cached_kv=state["cross_kv"][i],
                rope_offset=step,
            )
            new_self_kv.append(kv)
        logits = self.out_proj(self.decoder_norm(y)).squeeze(1)  # [B, V]
        new_state = {
            "memory": state["memory"],
            "src_pad_mask": state["src_pad_mask"],
            "cross_kv": state["cross_kv"],
            "self_kv": new_self_kv,
            "pad_bias": state["pad_bias"],
            "diag_j": state["diag_j"],
            "diag_inv_sigma": state["diag_inv_sigma"],
            "diag_strength": state["diag_strength"],
        }
        return logits, new_state

    def reorder_state(self, state: Dict[str, Any], indices: torch.Tensor) -> Dict[str, Any]:
        reordered_self = []
        for kv in state["self_kv"]:
            if kv is None:
                reordered_self.append(None)
            elif len(kv) == 3:
                # In place: only the filled prefix is gathered, and no second full-capacity cache is
                # allocated per step (that doubled peak memory and thrashed the allocator on small GPUs).
                k_buf, v_buf, cur_len = kv
                if cur_len > 0:
                    k_buf[:, :, :cur_len, :] = k_buf[:, :, :cur_len, :].index_select(0, indices)
                    v_buf[:, :, :cur_len, :] = v_buf[:, :, :cur_len, :].index_select(0, indices)
                reordered_self.append((k_buf, v_buf, cur_len))
            else:
                reordered_self.append((kv[0].index_select(0, indices), kv[1].index_select(0, indices)))
        return {
            "memory": state["memory"],
            "src_pad_mask": state["src_pad_mask"],
            "cross_kv": state["cross_kv"],
            "self_kv": reordered_self,
            "pad_bias": state["pad_bias"],
            "diag_j": state["diag_j"],
            "diag_inv_sigma": state["diag_inv_sigma"],
            "diag_strength": state["diag_strength"],
        }
