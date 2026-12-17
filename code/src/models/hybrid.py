"""The character CNN front end used by all three checkpoints."""
import math
from typing import Optional

import torch

from .layers import MultiScaleConvFrontend
from .transformer import CharacterTransformerSeq2Seq


class HybridCNNTransformerSeq2Seq(CharacterTransformerSeq2Seq):
    arch_name = "char_cnn_transformer"
    use_cnn = True
    use_phonetic_features = use_word_boundaries = use_word_pooling = False

    def __init__(self, config, tokenizer):
        if not config.get("use_cnn", True) or any(config.get(k, False) for k in
               ("use_word_pooling", "use_phonetic_features", "use_word_boundaries")):
            raise ValueError("Expected the character CNN configuration used in this project")
        super().__init__(config, tokenizer)
        self.cnn_frontend = MultiScaleConvFrontend(
            self.d_model, kernels=tuple(config.get("cnn_kernels", (2, 3, 4, 5))),
            dropout=float(config.get("dropout", 0.1)),
        )

    def _embed_source(
        self, src_ids: torch.Tensor, src_pad_mask: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.src_emb(src_ids) * math.sqrt(self.d_model)
        x = self.cnn_frontend(x, src_pad_mask)
        return self.emb_drop(self.pos_enc(x, offset=0))
