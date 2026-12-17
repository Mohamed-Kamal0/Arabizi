"""Unified model factory, parameter accounting, and architecture summary utilities."""
from __future__ import annotations

from typing import Any, Dict

from torch import nn

from ..data.tokenizer import CharacterTokenizer
from .hybrid import HybridCNNTransformerSeq2Seq

MODEL_REGISTRY = {"char_cnn_transformer": HybridCNNTransformerSeq2Seq}


def build_model(model_config: Dict[str, Any], tokenizer: CharacterTokenizer) -> nn.Module:
    arch = model_config.get("arch")
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Expected a character CNN Transformer checkpoint, received {arch!r}")
    return MODEL_REGISTRY[arch](dict(model_config), tokenizer)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def model_summary_str(model: nn.Module) -> str:
    counts = count_parameters(model)
    arch = getattr(model, "arch_name", model.__class__.__name__)
    cfg = getattr(model, "config", {})
    return (
        f"Architecture: {arch}\n"
        f"Total parameters:     {counts['total_params']:,}\n"
        f"Trainable parameters: {counts['trainable_params']:,}\n"
        f"Config: {cfg}"
    )
