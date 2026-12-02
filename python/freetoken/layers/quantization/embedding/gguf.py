"""GGUF tables: packed ggml rows, decoded per looked-up row; a tied head runs the GGUF linear kernel on the same rows."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from ..ggml_types import Segment, pad_rows, row_bytes
from ..linear.gguf import GgmlLinearKernel
from ..registry import LayerKind, register_method
from ..scheme import QuantKind, gguf_types
from .base import EmbeddingConfig, EmbeddingKernel, EmbeddingMethod


class GgmlEmbeddingKernel(EmbeddingKernel):
    name = "ggml"

    def unusable_reason(self, cfg: EmbeddingConfig) -> str | None:
        # llama.cpp reads no token_embd scale and refuses a tied NVFP4 head that has one
        return "GGUF tables with a weight scale are not supported" if cfg.scheme.weight.scale is not None else None

    def embed(self, layer: Any, ids: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel import ggml

        cfg = layer.quant_method.cfg
        (ggml_type,) = gguf_types(cfg.scheme)
        flat = ids.reshape(-1).to(torch.int32)
        if layer.tp_size > 1:
            start, length = layer.vocab_range
            local = flat - start
            mask = (local >= 0) & (local < length)
            rows = ggml.get_rows(
                layer.weight, ggml_type, cfg.embedding_dim,
                local.clamp(0, max(0, length - 1)), cfg.dtype,
            )
            rows.masked_fill_(~mask.unsqueeze(-1), 0)
        else:
            rows = ggml.get_rows(layer.weight, ggml_type, cfg.embedding_dim, flat, cfg.dtype)
        return rows.view(*ids.shape, cfg.embedding_dim)

    def logits(self, layer: Any, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        cfg = layer.quant_method.cfg
        (ggml_type,) = gguf_types(cfg.scheme)
        table = SimpleNamespace(_ggml_segments=[Segment(ggml_type, 0, 1, 0, cfg.num_embeddings)], weight=layer.weight, bias=bias)
        return GgmlLinearKernel().apply(table, x)


@register_method(QuantKind.GGUF, LayerKind.EMBEDDING)
class GGUFEmbeddingMethod(EmbeddingMethod):
    candidates = (GgmlEmbeddingKernel,)

    def create_weights(self, layer: Any) -> None:
        (ggml_type,) = gguf_types(self.cfg.scheme)
        h = self.cfg.embedding_dim
        layer.weight = torch.empty(self.cfg.num_embeddings + pad_rows(ggml_type, h), row_bytes(ggml_type, h), dtype=torch.uint8)
