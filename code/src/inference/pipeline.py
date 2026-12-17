"""One inference entry point used by predict.py, evaluate_panel.py, the demo and the notebooks.

A checkpoint stores its own decoding settings (``decoding_config``); explicit arguments override
them. Decoding never needs references.

Example
-------
>>> from src.inference.pipeline import Transliterator
>>> t = Transliterator.load(["best_model.pt"])
>>> t.translate(["ana 3ayez aroo7 el gam3a bokra"])
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.data.statistical_phonetics import StatisticalPhoneticModel
from src.inference.decoder import amp_is_safe, translate_documents
from src.training.checkpoint import load_portable_model


@dataclass
class DecodingSettings:
    beam_size: int = 1
    length_penalty: float = 0.6
    phonetic_rerank_weight: float = 0.0
    max_chunk_chars: int = 240
    pack_context: bool = False
    context_rescore: bool = False
    # Task is strictly Franco -> Arabic, so copy_arabic_lines defaults to False (can still be
    # explicitly enabled via --copy-arabic 1 for mixed-script inputs).
    copy_arabic_lines: bool = False
    batch_size: int = 32
    use_amp: bool = True
    # Output is Arabic script only (English words are transliterated phonetically: book -> بوك).
    # No-op on models whose target vocabulary contains no Latin/non-Arabic letters.
    arabic_only: bool = True
    weights: Optional[List[float]] = None

    @classmethod
    def from_checkpoint(cls, payload: Dict[str, Any]) -> "DecodingSettings":
        dec = payload.get("decoding_config") or {}
        s = cls()
        s.beam_size = int(dec.get("beam_size", s.beam_size))
        s.length_penalty = float(dec.get("length_penalty", s.length_penalty))
        s.phonetic_rerank_weight = float(dec.get("phonetic_rerank_weight", s.phonetic_rerank_weight))
        s.max_chunk_chars = int(dec.get("max_chunk_chars", s.max_chunk_chars))
        s.pack_context = bool(dec.get("pack_context", False))
        s.context_rescore = bool(dec.get("context_rescore", False))
        s.copy_arabic_lines = bool(dec.get("copy_arabic_lines_default", False))
        s.arabic_only = bool(dec.get("arabic_only_output", True))
        return s


@dataclass
class Transliterator:
    models: List[torch.nn.Module]
    tokenizer: Any
    payload: Dict[str, Any]
    device: torch.device
    settings: DecodingSettings = field(default_factory=DecodingSettings)
    phonetic_model: Optional[StatisticalPhoneticModel] = None
    model_tgt_sizes: Optional[List[int]] = None

    @classmethod
    def load(
        cls,
        checkpoints: Sequence[Path | str],
        device: Optional[torch.device] = None,
        phonetic_stats_path: Optional[Path | str] = None,
        **overrides: Any,
    ) -> "Transliterator":
        if isinstance(checkpoints, (str, Path)):
            checkpoints = [checkpoints]
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models, toks, payloads = [], [], []
        phon_dict = None
        for path in checkpoints:
            model, t, payload = load_portable_model(path, device)
            if phon_dict is None and payload.get("phonetic_stats"):
                phon_dict = payload["phonetic_stats"]
            models.append(model)
            toks.append(t)
            payloads.append(payload)
        first = payloads[0]
        tok = max(toks, key=lambda tk: tk.tgt_vocab_size)
        for p, t in zip(checkpoints, toks):
            if (t.kind != tok.kind or t.lowercase_source != tok.lowercase_source
                    or t.src_tokens != tok.src_tokens
                    or t.tgt_tokens != tok.tgt_tokens[: t.tgt_vocab_size]):
                raise ValueError(f"Ensemble members must share a prefix-compatible tokenizer: {checkpoints[0]} vs {p}")
        tgt_sizes = [t.tgt_vocab_size for t in toks]
        settings = DecodingSettings.from_checkpoint(first)
        for key, value in overrides.items():
            if value is not None:
                if not hasattr(settings, key):
                    raise TypeError(f"Unknown decoding setting {key!r}")
                if key == "weights":
                    settings.weights = [float(x) for x in value]
                else:
                    setattr(settings, key, type(getattr(settings, key))(value))
        if device.type != "cuda" or not amp_is_safe(device):
            settings.use_amp = False
        phon_model: Optional[StatisticalPhoneticModel] = None
        if phonetic_stats_path and Path(phonetic_stats_path).is_file():
            phon_model = StatisticalPhoneticModel.load(phonetic_stats_path)
        elif phon_dict:
            phon_model = StatisticalPhoneticModel.from_dict(phon_dict)
        return cls(models, tok, first, device, settings, phon_model, tgt_sizes)

    def describe(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.payload.get("experiment_id"),
            "arch": (self.payload.get("model_config") or {}).get("arch"),
            "ensemble_size": len(self.models),
            "device": str(self.device),
            "has_phonetic_model": self.phonetic_model is not None,
            "decoding": asdict(self.settings),
        }

    @torch.inference_mode()
    def translate(self, sources: Sequence[str], progress: bool = False) -> List[str]:
        s = self.settings
        if s.context_rescore:
            from .context_rescore import alternatives, apply_changes, log_scores
            if len(self.models) != 1:
                raise ValueError("Context rescoring requires a single checkpoint")
            base_engine = replace(self, settings=replace(s, context_rescore=False))
            quick_engine = replace(self, settings=replace(
                s, context_rescore=False, pack_context=True, beam_size=1,
                max_chunk_chars=160, phonetic_rerank_weight=0.0))
            output = []
            for start in range(0, len(sources), 192):
                block = [" ".join(x.split()) for x in sources[start:start+192]]
                primary = base_engine.translate(block, progress)
                second = quick_engine.translate(block, progress)
                pairs, changes = alternatives(block, primary, second)
                scores = log_scores(self, pairs, min(32, s.batch_size))
                output.extend(apply_changes(primary, changes, scores))
            return output
        preds = translate_documents(
            self.models if len(self.models) > 1 else self.models[0], self.tokenizer, list(sources), self.device,
            batch_size=s.batch_size, beam_size=s.beam_size, length_penalty=s.length_penalty,
            phonetic_rerank_weight=s.phonetic_rerank_weight, phonetic_model=self.phonetic_model,
            max_chunk_chars=s.max_chunk_chars, copy_arabic_lines=s.copy_arabic_lines,
            use_amp=s.use_amp, progress=progress, arabic_only=s.arabic_only,
            weights=s.weights, model_tgt_sizes=self.model_tgt_sizes,
            pack_context=s.pack_context,
        )
        # Official scorer strips leading/trailing whitespace; do the same so outputs are canonical.
        return [p.strip() for p in preds]
