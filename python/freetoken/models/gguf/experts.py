"""Routed-expert banks straight from a GGUF's ``blk.N.ffn_{gate,up,down}_exps`` tensors, in their packed ggml rows: pinned host banks for the offload cache, or device banks for resident experts.

Each layer keeps its own ggml types, so each layer gets its own bank shapes: ``gate_up`` [E, 2I, row_bytes] (expert e's gate rows, then its up rows) and ``down`` [E, H, row_bytes]; a layer whose gate_up and down are both float (BF16 / F16 / F32) loads and runs bf16 ([E, 2I, H] and [E, H, I], the fused MoE's dtype), while a mixed float/quant layer keeps the float half in the file's own dtype, as main does.
A GGUF that stores ``ffn_gate_up_exps`` (gemma4) already holds the gate_up rows in that order.
When NVFP4 experts carry per-expert ``.scale`` tensors, every layer also gets ``global`` [E, 4] fp32: the (gate, up, down, 1) weight_scale_2, 1 where a tensor has none.
gpt-oss files carry per-expert gate / up / down biases; every layer then also gets ``gate_up_bias`` [E, 2I] and ``down_bias`` [E, H] bf16 rows, so the bias follows the expert through the slot cache like its weights do."""

from __future__ import annotations

import contextlib
import os

import torch

from freetoken.layers.quantization import QuantKind
from freetoken.layers.quantization.ggml_types import float_dtype, has_expert_scales, mmq_tail_bytes, pad_rows, row_bytes, type_name
from freetoken.layers.quantization.moe.gguf import gguf_use_expert_parallel
from freetoken.utils import init_logger

from .reader import GgufTensorInfo, gguf_tensor_index
from .tensors import float_tensor, weight_scale

logger = init_logger(__name__)


def _expert_rows(info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] packed ggml rows, or an [E, rows, K] view in the file's float dtype; the
    bank allocation that copies decides bf16 (a whole-layer float layer) or the file's dtype (a mixed one)."""
    k, rows, experts = info.ne
    raw = torch.from_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


def _drop_page_cache(info: GgufTensorInfo) -> None:
    try:
        fd = os.open(info.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _device_bank(shape: tuple[int, ...], ggml_type: int, k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """An [E, rows, row] device bank; a zero row follows the last one when ggml's MMQ tiles read past it."""
    experts, rows, row = shape
    flat = torch.empty(experts * rows + pad_rows(ggml_type, k), row, dtype=dtype, device=device)
    flat[experts * rows :].zero_()
    return flat[: experts * rows].view(shape)


def resident_expert_bank(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """One stacked ``[E, rows, K]`` expert tensor as a resident device bank, in its packed ggml rows."""
    rows = _expert_rows(info)
    bank = _device_bank(tuple(rows.shape), info.ggml_type, info.ne[0], rows.dtype, device)
    bank.copy_(rows)
    return bank


def _expert_scales(gate_up: list[GgufTensorInfo], down: GgufTensorInfo, experts: int) -> torch.Tensor:
    """[E, 4] fp32 (gate, up, down, 1) weight_scale_2 of one layer's experts."""
    gate, up = gate_up if len(gate_up) == 2 else (gate_up[0], gate_up[0])
    out = torch.ones(experts, 4, dtype=torch.float32)
    for col, info in enumerate((gate, up, down)):
        s = weight_scale(info)
        if s is None:
            continue
        if s.numel() != experts:
            raise NotImplementedError(f"{info.name}: {s.numel()} scales for {experts} experts")
        out[:, col] = s
    return out


def load_gguf_expert_banks(model_path: str, num_layers: int, *, first_layer: int = 0, dummy: bool = False, device: torch.device | None = None, tp_rank: int = 0, tp_size: int = 1, pooled: bool = False):
    """``ExpertBanks`` with one bank per (layer, role): pinned host banks for the offload cache, filled from the file and pinned while later layers load, or resident banks on ``device``."""
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, HostPool, PinPipeline

    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    # gpt-oss: a bias tensor per expert and role; other families ship none
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()

    raw_layers = []
    for layer in range(num_layers):
        blk = f"blk.{first_layer + layer}"
        down = index[f"{blk}.ffn_down_exps.weight"]
        if f"{blk}.ffn_gate_up_exps.weight" in index:
            gate = index[f"{blk}.ffn_gate_up_exps.weight"]
            parts = [gate]
        else:
            gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
            if gate.ggml_type != up.ggml_type:
                raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
            parts = [gate, up]
        raw_layers.append((blk, gate, down, parts))

    inter_full = int(raw_layers[0][2].ne[0]) if raw_layers else 0
    use_ep = gguf_use_expert_parallel(
        (d.ggml_type for _, _, d, _ in raw_layers), inter_full, tp_size, has_bias=biased
    )
    tp_inter = tp_size > 1 and not use_ep

    layer_meta = []
    for blk, gate, down, parts in raw_layers:
        total_experts = parts[0].ne[2]
        if use_ep:
            if total_experts % tp_size != 0:
                raise ValueError(f"{blk}: {total_experts} experts not divisible by tp_size={tp_size}")
            local_e = total_experts // tp_size
            e0, e1 = tp_rank * local_e, (tp_rank + 1) * local_e
        else:
            local_e, e0, e1 = total_experts, 0, total_experts
        inter_l = int(down.ne[0])
        local_i = inter_l // tp_size if tp_inter else inter_l
        pure_float = float_dtype(gate.ggml_type) is not None and float_dtype(down.ggml_type) is not None
        gu_rows = 2 * local_i
        gu_k_dim = parts[0].nbytes // (total_experts * parts[0].ne[1])
        dn_k_dim = row_bytes(down.ggml_type, local_i) if float_dtype(down.ggml_type) is None else local_i
        gu_dt = float_dtype(gate.ggml_type)
        dn_dt = float_dtype(down.ggml_type)
        if pure_float:
            gu_dtype, down_dtype = torch.bfloat16, torch.bfloat16
            gu_shape = (local_e, gu_rows, parts[0].ne[0])
            dn_shape = (local_e, down.ne[1], local_i)
        else:
            gu_dtype = torch.uint8 if gu_dt is None else gu_dt
            down_dtype = torch.uint8 if dn_dt is None else dn_dt
            gu_shape = (local_e, gu_rows, parts[0].ne[0] if gu_dt is not None else gu_k_dim)
            dn_shape = (local_e, down.ne[1], local_i if dn_dt is not None else dn_k_dim)
        tag = ("ggml", type_name(gate.ggml_type), type_name(down.ggml_type))
        slot_b = (
            gu_shape[1] * gu_shape[2] * gu_dtype.itemsize
            + dn_shape[1] * dn_shape[2] * down_dtype.itemsize
            + (16 if scaled else 0)
            + ((gu_shape[1] + dn_shape[1]) * 2 if biased else 0)
        )
        lkey = (tag, ((gu_dtype, gu_shape[1:]), (down_dtype, dn_shape[1:])))
        layer_meta.append((blk, gate, down, parts, total_experts, local_e, e0, e1, local_i, pure_float, gu_shape, gu_dtype, dn_shape, down_dtype, tag, slot_b, lkey))

    pool_host_pools = None
    pool_map: dict[int, tuple[int, int]] = {}
    if pooled and device is None:
        from freetoken.moe.pool_policy import group_layers

        groups = group_layers("unified", [m[16] for m in layer_meta], [m[15] for m in layer_meta])
        pool_host_pools = []
        for p, layers_p in enumerate(groups):
            for loc, l in enumerate(layers_p):
                pool_map[l] = (p, loc)
            m0 = layer_meta[layers_p[0]]
            hp = {
                "gate_up": HostPool(len(layers_p), m0[10], m0[11], pad_to_page=True),
                "down": HostPool(len(layers_p), m0[12], m0[13], pad_to_page=True),
            }
            if scaled:
                hp["global"] = HostPool(len(layers_p), (m0[5], 4), torch.float32)
            if biased:
                hp["gate_up_bias"] = HostPool(len(layers_p), (m0[5], m0[10][1]), torch.bfloat16)
                hp["down_bias"] = HostPool(len(layers_p), (m0[5], m0[12][1]), torch.bfloat16)
            pool_host_pools.append(hp)

    sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags = []
    with PinPipeline() if device is None else contextlib.nullcontext() as pins:
        for layer, (blk, gate, down, parts, total_experts, experts, e0, e1, local_i, pure_float, gate_up_shape, gu_dtype, dn_shape, down_dtype, tag, _, _) in enumerate(layer_meta):
            tags.append(tag)
            tails["gate_up"].append(mmq_tail_bytes(gate.ggml_type, gate.ne[0]))
            tails["down"].append(mmq_tail_bytes(down.ggml_type, local_i))
            if scaled:
                tails["global"].append(0)
            if biased:
                tails["gate_up_bias"].append(0)
                tails["down_bias"].append(0)
            if tp_inter:
                i0, i1 = tp_rank * local_i, (tp_rank + 1) * local_i
                if len(parts) == 2:
                    rows = [_expert_rows(info)[:, i0:i1] for info in parts]
                else:
                    gu_raw = _expert_rows(parts[0])
                    inter_l = local_i * tp_size
                    rows = [gu_raw[:, i0:i1], gu_raw[:, inter_l + i0 : inter_l + i1]]
                d_raw = _expert_rows(down)
                if float_dtype(down.ggml_type) is None:
                    rb_loc = row_bytes(down.ggml_type, local_i)
                    d = d_raw[:, :, tp_rank * rb_loc : (tp_rank + 1) * rb_loc]
                else:
                    d = d_raw[:, :, i0:i1]
            else:
                rows = [_expert_rows(info)[e0:e1] for info in parts]
                d = _expert_rows(down)[e0:e1]
            if device is None:
                if pool_host_pools is not None:
                    p, loc = pool_map[layer]
                    host = {role: hp.layers[loc] for role, hp in pool_host_pools[p].items()}
                else:
                    host = {"gate_up": HostBank(gate_up_shape, gu_dtype), "down": HostBank(dn_shape, down_dtype)}
                    if scaled:
                        host["global"] = HostBank((experts, 4), torch.float32)
                banks = {role: bank.tensor for role, bank in host.items()}
            else:
                banks = {
                    "gate_up": _device_bank(gate_up_shape, gate.ggml_type, gate.ne[0], gu_dtype, device),
                    "down": _device_bank(dn_shape, down.ggml_type, local_i, down_dtype, device),
                }
                if scaled:
                    banks["global"] = torch.empty(experts, 4, dtype=torch.float32, device=device)
            if scaled:
                banks["global"].copy_(_expert_scales(parts, down, total_experts)[e0:e1])
            if biased:
                missing = [f"{blk}.ffn_{p}_exps.bias" for p in ("gate", "up", "down") if f"{blk}.ffn_{p}_exps.bias" not in index]
                if missing:
                    raise NotImplementedError(f"{model_path}: {', '.join(missing)}: the per-expert biases ship on every layer of a gpt-oss file")
                # gpt-oss per-expert biases: gate|up as one [E, 2I] row block, down as [E, H]
                gate_b, up_b, down_b = (
                    float_tensor(index[f"{blk}.ffn_{p}_exps.bias"])[e0:e1].to(torch.bfloat16) for p in ("gate", "up", "down")
                )
                gate_up_bias, down_bias = torch.cat([gate_b, up_b], dim=1), down_b
                for role, rows_bias in (("gate_up_bias", gate_up_bias), ("down_bias", down_bias)):
                    if rows_bias.shape[0] != experts:
                        raise NotImplementedError(f"{blk}.{role}: {tuple(rows_bias.shape)} for {experts} experts")
                    if device is None and pool_host_pools is None:
                        host[role] = HostBank(tuple(rows_bias.shape), torch.bfloat16)
                        banks[role] = host[role].tensor
                    elif device is not None:
                        banks[role] = torch.empty_like(rows_bias, device=device)
                    banks[role].copy_(rows_bias)
            if dummy:
                banks["gate_up"].zero_()
                banks["down"].zero_()
                if biased:
                    banks["gate_up_bias"].zero_()
                    banks["down_bias"].zero_()
            else:
                start = 0
                for r in rows:
                    banks["gate_up"][:, start : start + r.shape[1]].copy_(r)
                    start += r.shape[1]
                banks["down"].copy_(d)
                for info in (*parts, down):
                    _drop_page_cache(info)
            if device is None:
                pins(layer, host)
            for role, bank in banks.items():
                sources[role].append(bank)
    total = sum(t.numel() * t.element_size() for ts in sources.values() for t in ts)
    logger.info_rank0(f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB {'on ' + str(device) if device is not None else 'in host RAM'}")
    # the _bias formats are the gguf layouts plus the per-expert bias bank rows (_BANK_SCHEMAS)
    return ExpertBanks(("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else ""), sources, tp_sliced=(tp_size > 1), kind=QuantKind.GGUF, kernel="ggml", layout=None, host_pools=pool_host_pools, layer_tags=tags, row_tail_bytes=tails)


__all__ = ["load_gguf_expert_banks", "resident_expert_bank"]
