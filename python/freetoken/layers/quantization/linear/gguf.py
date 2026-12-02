"""GGUF Linear: packed ggml rows multiplied by llama.cpp's MMVQ / MMQ kernels; a fused module runs one GEMM per ggml type, float parts as plain bf16 rows."""

from __future__ import annotations

from typing import Any

import torch

from ..ggml_types import Q8_0, is_quantized, pad_rows, row_bytes, segment_param, segments
from ..registry import LayerKind, register_method
from ..scheme import QuantKind, gguf_types
from .base import LinearConfig, LinearKernel, LinearMethod



class GgmlLinearKernel(LinearKernel):
    name = "ggml"

    def unusable_reason(self, cfg: LinearConfig) -> str | None:
        return None

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel import ggml

        x2 = x.reshape(-1, x.shape[-1])
        segs = layer._ggml_segments
        m, k = x2.shape
        y = torch.empty(m, sum(s.rows for s in segs), dtype=x.dtype, device=x.device)
        # every segment reads the same x: quantize it once for all the vector-kernel segments
        # (direct Q8_0 x bf16 reads bf16 without q8_1 at M=1, M=2..4 with N<=4096, or skinny M=5..8)
        bf16_aligned = x2.dtype == torch.bfloat16 and x2.is_contiguous() and (k % 32 == 0)

        def _is_direct_q8_0(seg) -> bool:
            if not (bf16_aligned and seg.ggml_type == Q8_0):
                return False
            return m == 1 or (2 <= m <= 4 and seg.rows <= 4096) or (5 <= m <= 8 and seg.rows <= 512 and k >= 2048)

        xq = (
            ggml.quantize_q8_1(x2)
            if sum(
                is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, m) and not _is_direct_q8_0(s)
                for s in segs
            )
            > 1
            else None
        )
        for i, s in enumerate(segs):
            w = getattr(layer, segment_param(i))[: s.rows]
            out = y[:, s.out_start : s.out_start + s.rows]
            if is_quantized(s.ggml_type):
                # On compute-bound prefill shapes (excluding large vocab heads), dequantizing to BF16/FP16
                # and running cuBLAS Tensor Core GEMM beats ggml MMQ by 1.2-4.4x with no extra resident VRAM.
                if (
                    m >= 64
                    and x2.dtype in (torch.bfloat16, torch.float16)
                    and w.is_contiguous()
                    and not ggml.uses_mmvq(s.ggml_type, m)
                    and s.rows * k <= 32 * 1024 * 1024
                    and (s.rows <= 64 or (m >= 256 and min(s.rows, k) <= 640) or m >= 1024)
                ):
                    wf = ggml.dequantize(w, s.ggml_type, k, x2.dtype)
                    torch.mm(x2, wf.t(), out=out)
                else:
                    ggml.mul_mat(w, s.ggml_type, x2, out=out, xq=xq)
            else:
                torch.mm(x2, w.t(), out=out)
        # llama.cpp multiplies an NVFP4 result by the tensor's weight_scale_2 (build_lora_mm)
        if getattr(layer, "ggml_scale", None) is not None:
            y.mul_(layer.ggml_scale)
        if layer.bias is not None:
            y = y + layer.bias
        return y.reshape(*x.shape[:-1], y.shape[-1])


@register_method(QuantKind.GGUF, LayerKind.LINEAR)
class GGUFLinearMethod(LinearMethod):
    candidates = (GgmlLinearKernel,)

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        segs = segments(gguf_types(g.scheme), g.output_sizes)
        layer._ggml_segments = segs
        k = g.in_features
        for i, s in enumerate(segs):
            if is_quantized(s.ggml_type):
                setattr(layer, segment_param(i), torch.empty(s.rows + pad_rows(s.ggml_type, k), row_bytes(s.ggml_type, k), dtype=torch.uint8))
            else:
                setattr(layer, segment_param(i), torch.empty(s.rows, k))
        if g.scheme.weight.scale is not None:
            # one value per output row: each part's weight_scale_2, 1 for parts without one
            layer.ggml_scale = torch.empty(sum(s.rows for s in segs), dtype=torch.float32)
