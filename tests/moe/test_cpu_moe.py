"""CPU MoE executor (``CpuMoeExecutor``) tests.

Part 1 -- numerical alignment: the CPU SwiGLU MoE GEMV vs FreeToken's production
GPU decode kernels (bf16/nvfp4/mxfp4/ds_fp4) on identical banks and routing across
batch sizes (fp32-accumulate, so the only spread is reduction order -> tight tol).

Part 2 -- CUDA-graph capture/replay: the cudaLaunchHostFunc submit/sync host nodes
end to end (eager decode, capture, replay with *new* data -> result tracks the new
routing, i.e. the dependency flows through the pinned buffers, not baked-in).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as Fn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _make_cache(L, E, H, I, scale=0.1):
    from freetoken.kernel.pinned import alloc_pinned_tensor

    gate_up = alloc_pinned_tensor(L * E, 2 * I, H, dtype=torch.bfloat16)
    down = alloc_pinned_tensor(L * E, H, I, dtype=torch.bfloat16)
    gate_up.copy_(torch.randn(L * E, 2 * I, H) * scale)
    down.copy_(torch.randn(L * E, H, I) * scale)
    return SimpleNamespace(
        quant_format="bf16",
        bank_sources={"gate_up": list(gate_up.split(E)), "down": list(down.split(E))},
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 2, 5, 16])
def test_cpu_decode_matches_gpu_decode_kernel(bs):
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused import fused_experts_decode_impl

    torch.manual_seed(bs)
    L, E, H, I, top_k = 4, 16, 1024, 512, 4
    layer = 2
    dev = torch.device("cuda")
    cache = _make_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    gate_up_layer = cache.bank_sources["gate_up"][layer].to(dev)
    down_layer = cache.bank_sources["down"][layer].to(dev)
    gpu_out = fused_experts_decode_impl(
        hidden, gate_up_layer, down_layer, w, ids.clone(), "silu", False
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 2e-2, f"bs={bs} rel err {rel.item()}"


def _pack_nvfp4(codes: torch.Tensor) -> torch.Tensor:
    """Pack an [..., IN] uint8 tensor of 4-bit codes to [..., IN//2], low nibble first."""
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    return (lo | (hi << 4)).contiguous().to(torch.uint8)


def _make_nvfp4_cache(L, E, H, I, seed=0):
    """Random but valid NVFP4 banks (native ModelOpt schema) for the cpu backend."""
    torch.manual_seed(seed)
    S = L * E

    def rows(OUT, IN):
        codes = torch.randint(0, 16, (S, OUT, IN), dtype=torch.uint8)
        packed = _pack_nvfp4(codes)  # [S, OUT, IN//2]
        # block scales in fp8-e4m3 (1 byte), ~[0.5, 1.5]; row globals in fp32, small.
        scale = (0.5 + torch.rand(S, OUT, IN // 16)).to(torch.float8_e4m3fn)
        glob = 0.02 + 0.01 * torch.rand(S, OUT)
        return packed, scale.contiguous(), glob.contiguous()

    gup, gus, gug = rows(2 * I, H)
    dnp, dns, dng = rows(H, I)
    return SimpleNamespace(
        quant_format="nvfp4",
        bank_sources={
            "gate_up_packed": list(gup.split(E)), "gate_up_scale": list(gus.split(E)),
            "gate_up_global": list(gug.split(E)), "down_packed": list(dnp.split(E)),
            "down_scale": list(dns.split(E)), "down_global": list(dng.split(E)),
        },
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


# FREETOKEN_CPU_MOE_ISA tier -> the tier the executor reports. A tier the CPU or the build lacks is capped to a lower one, which turns into a skip.
_NVFP4_TIERS = {"scalar": "scalar", "avx2": "avx2", "avx512": "avx512f"}


@pytest.mark.parametrize("isa", list(_NVFP4_TIERS))
@pytest.mark.parametrize("bs", [1, 3, 8])
def test_cpu_decode_nvfp4_matches_dequant_then_gpu(bs, isa, monkeypatch):
    """CPU NVFP4 GEMV vs. canonical dequant_nvfp4 + bf16 GPU decode, per ISA tier.

    Both paths read byte-identical quantized banks. The avx2 / avx512 tiers run W4A8 when the CPU has their VNNI, and the int8 activation rounding dominates the spread; the fp32 dots differ only by weight bf16-rounding + reduction order.
    """
    from freetoken.kernel.triton.nvfp4_dequant import dequant_nvfp4
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused import fused_experts_decode_impl

    torch.manual_seed(100 + bs)
    L, E, H, I, top_k = 3, 16, 1024, 752, 4  # 47 blocks of 16: the W4A8 down dots run their partial-chunk and scalar tails
    layer = 1
    dev = torch.device("cuda")
    cache = _make_nvfp4_cache(L, E, H, I)

    monkeypatch.setenv("FREETOKEN_CPU_MOE_ISA", isa)
    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
    )
    if ex.isa.split("+")[0] != _NVFP4_TIERS[isa]:
        pytest.skip(f"asked for {isa}, host/build selected {ex.isa}: not supported here")

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    slots = torch.arange(E, device=dev, dtype=torch.int32)  # layer-local expert rows
    gate_up_layer = dequant_nvfp4(
        b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
        b["gate_up_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    )  # [E, 2I, H]
    down_layer = dequant_nvfp4(
        b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
        b["down_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    )  # [E, H, I]
    gpu_out = fused_experts_decode_impl(
        hidden, gate_up_layer, down_layer, w, ids.clone(), "silu", False
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 3e-2, f"nvfp4 bs={bs} rel err {rel.item()}"


@pytest.mark.parametrize("bs", [1, 4])
def test_cpu_decode_nvfp4_swigluoai_matches_dequant_reference(bs):
    """MiniMax-M3's swigluoai routed experts on the CPU executor (ActKind 3 through
    the generic NVFP4 GEMV epilogue, with the layer's alpha/limit scalars) vs. a
    pure-torch dequant reference."""
    from freetoken.kernel.triton.nvfp4_dequant import dequant_nvfp4
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(300 + bs)
    L, E, H, I, top_k = 2, 16, 1024, 512, 4
    layer = 1
    alpha, limit = 1.702, 7.0
    dev = torch.device("cuda")
    cache = _make_nvfp4_cache(L, E, H, I, seed=17)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="swigluoai",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
        swiglu_alpha=alpha,
        swiglu_limit=limit,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    slots = torch.arange(E, device=dev, dtype=torch.int32)
    gate_up_layer = dequant_nvfp4(
        b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
        b["gate_up_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    ).float()  # [E, 2I, H]
    down_layer = dequant_nvfp4(
        b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
        b["down_global"][layer].to(dev), slots, dtype=torch.bfloat16,
    ).float()  # [E, H, I]

    ref = torch.zeros(bs, H, device=dev, dtype=torch.float32)
    x = hidden.float()
    for t in range(bs):
        for k in range(top_k):
            e = int(ids[t, k])
            h = gate_up_layer[e] @ x[t]
            gate = h[:I].clamp(max=limit)
            up = h[I:].clamp(-limit, limit)
            act = gate * torch.sigmoid(gate * alpha) * (up + 1.0)
            ref[t] += float(w[t, k]) * (down_layer[e] @ act)

    rel = (cpu_out - ref).abs().max() / (ref.abs().max() + 1e-6)
    assert rel < 3e-2, f"nvfp4 swigluoai bs={bs} rel err {rel.item()}"


@pytest.mark.parametrize("make_cache", [_make_cache, _make_nvfp4_cache], ids=["bf16", "nvfp4"])
def test_cpu_moe_gpu_routes_match_zero_weight_routes(make_cache):
    """A route the GPU computes (-1) adds what a zero-weight route adds, wherever the routes the CPU computes sit in the batch.

    Goes red if the work split indexes a route's scratch or a token's output by its place among the active ones,
    or leaves the output row of a token with no CPU route stale.
    """
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(7)
    L, E, H, I, top_k, bs = 2, 16, 256, 128, 4, 3
    ex = CpuMoeExecutor(make_cache(L, E, H, I), top_k=top_k, activation="silu", apply_router_weight_on_input=False,
                        num_threads=4, max_tokens=bs, device=torch.device("cuda"))
    io = ex._io
    io["x"].copy_(torch.randn(bs, H, dtype=torch.bfloat16) * 0.1)
    routes = torch.randint(0, E, (bs, top_k), dtype=torch.int32)
    w = torch.rand(bs, top_k, dtype=torch.float32)
    active = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.bool)

    def run(ids, weights):
        io["ids"].copy_(ids)
        io["w"].copy_(weights)
        io["y"].fill_(float("nan"))
        ex._ext.run(1, bs)
        return io["y"][:bs].to(torch.float32)

    run((routes + 1) % E, w)  # every route's scratch now holds some other expert's numbers
    actual = run(routes.masked_fill(~active, -1), w)
    expected = run(routes, w * active)
    assert torch.equal(actual, expected)
    assert actual[0].eq(0).all() and actual[1:].ne(0).any(dim=1).all()


def test_stale_extension_rejected_for_swigluoai(monkeypatch):
    """A prebuilt _cpu_moe.so from before ACT_SWIGLUOAI accepts act id 3 without
    error and silently computes the wrong activation in the generic epilogue.
    The executor probes the extension's `max_generic_act_id` marker -- absent on
    stale builds -- and must fail loudly with the rebuild instruction."""
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor, compiled_extension_supports

    # raising=False: on a GENUINELY stale extension the attribute is already
    # absent, and this test must still run (it is the test for that case).
    monkeypatch.delattr(_cpu_moe, "max_generic_act_id", raising=False)
    assert not compiled_extension_supports("swigluoai")
    assert compiled_extension_supports("silu")  # silu family predates the marker
    cache = _make_nvfp4_cache(1, 4, 256, 128)
    with pytest.raises(RuntimeError, match="rebuild"):
        CpuMoeExecutor(
            cache, top_k=2, activation="swigluoai",
            apply_router_weight_on_input=False, num_threads=0, max_tokens=1,
            device=torch.device("cuda"), swiglu_alpha=1.702, swiglu_limit=7.0,
        )
    # silu predates the marker and must keep working on a stale build.
    CpuMoeExecutor(
        cache, top_k=2, activation="silu",
        apply_router_weight_on_input=False, num_threads=0, max_tokens=1,
        device=torch.device("cuda"),
    )


def _pack_mxfp4_transposed(codes: torch.Tensor) -> torch.Tensor:
    """Pack [S, K, N] codes -> transposed blocks [S, K//2, N] (low nibble = even K)."""
    lo = codes[:, 0::2, :]
    hi = codes[:, 1::2, :]
    return (lo | (hi << 4)).contiguous().to(torch.uint8)


def _make_mxfp4_cache(L, E, H, I, seed=0):
    """Random gpt-oss ``mxfp4_triton`` banks (transposed split-K layout)."""
    torch.manual_seed(seed)
    S = L * E

    def gu_rows():  # gate_up: K=H, N=2I
        codes = torch.randint(0, 16, (S, H, 2 * I), dtype=torch.uint8)
        blocks = _pack_mxfp4_transposed(codes)  # [S, H//2, 2I]
        scales = torch.randint(122, 128, (S, H // 32, 2 * I), dtype=torch.uint8)
        bias = (0.01 * torch.randn(S, 2 * I)).to(torch.bfloat16)
        return blocks, scales, bias

    def dn_rows():  # down: K=I, N=H
        codes = torch.randint(0, 16, (S, I, H), dtype=torch.uint8)
        blocks = _pack_mxfp4_transposed(codes)  # [S, I//2, H]
        scales = torch.randint(122, 128, (S, I // 32, H), dtype=torch.uint8)
        bias = (0.01 * torch.randn(S, H)).to(torch.bfloat16)
        return blocks, scales, bias

    gub, gus, gob = gu_rows()
    dnb, dns, dob = dn_rows()
    return SimpleNamespace(
        quant_format="mxfp4_triton",
        bank_sources={
            "gate_up_blocks": list(gub.split(E)), "gate_up_scales": list(gus.split(E)),
            "gate_up_bias": list(gob.split(E)), "down_blocks": list(dnb.split(E)),
            "down_scales": list(dns.split(E)), "down_bias": list(dob.split(E)),
        },
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 4, 8])
def test_cpu_decode_mxfp4_matches_gpu_splitk(bs):
    """CPU mxfp4 N-accumulator GEMV vs. gpt-oss production split-K decode, on
    byte-identical transposed banks (same dequant, clamped swiglu, bias, router wt)."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_mxfp4 import run_mxfp4_splitk_decode_experts as _run_mxfp4_splitk_decode_experts

    torch.manual_seed(200 + bs)
    L, E, H, I, top_k = 2, 8, 256, 256, 2
    layer = 1
    alpha, limit = 1.702, 7.0
    dev = torch.device("cuda")
    cache = _make_mxfp4_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="gpt_oss_swiglu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
        swiglu_alpha=alpha,
        swiglu_limit=limit,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    gpu_out = _run_mxfp4_splitk_decode_experts(
        hidden, w, ids.clone(),
        b["gate_up_blocks"][layer].to(dev), b["gate_up_scales"][layer].to(dev), b["gate_up_bias"][layer].to(dev),
        b["down_blocks"][layer].to(dev), b["down_scales"][layer].to(dev), b["down_bias"][layer].to(dev),
        top_k=top_k, hidden_act_alpha=alpha, swiglu_limit=limit,
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 4e-2, f"mxfp4 bs={bs} rel err {rel.item()}"


def _make_dsfp4_cache(L, E, H, I, seed=0):
    """Random DeepSeek-V4 ``ds_fp4`` banks (row-major e2m1 + e8m0/32, no global)."""
    torch.manual_seed(seed)
    S = L * E

    def rows(OUT, IN):
        codes = torch.randint(0, 16, (S, OUT, IN), dtype=torch.uint8)
        packed = _pack_nvfp4(codes)  # [S, OUT, IN//2], low nibble = even K
        # e8m0 codes ~ 2^-5..2^0; stored as float8_e8m0fnu (raw byte == code).
        scale = torch.randint(122, 128, (S, OUT, IN // 32), dtype=torch.uint8)
        scale = scale.view(torch.float8_e8m0fnu).contiguous()
        return packed, scale

    gup, gus = rows(2 * I, H)
    dnp, dns = rows(H, I)
    return SimpleNamespace(
        quant_format="ds_fp4",
        bank_sources={
            "gate_up_packed": list(gup.split(E)), "gate_up_scale": list(gus.split(E)),
            "down_packed": list(dnp.split(E)), "down_scale": list(dns.split(E)),
        },
        num_layers=L,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )


@pytest.mark.parametrize("bs", [1, 3, 8])
def test_cpu_decode_dsfp4_matches_gpu(bs):
    """CPU ds_fp4 W4A8 GEMV vs. DeepSeek-V4 production ``routed_experts_fp4`` on
    byte-identical banks: same e2m1/e8m0 dequant, FP8-e4m3 activation round-trips
    (block 128), silu-swiglu with clamp, router weight on the down output."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

    torch.manual_seed(300 + bs)
    L, E, H, I, top_k = 2, 8, 256, 256, 4
    layer = 1
    swiglu_limit = 7.0
    dev = torch.device("cuda")
    cache = _make_dsfp4_cache(L, E, H, I)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=0,
        max_tokens=bs,
        device=dev,
        swiglu_limit=swiglu_limit,
        layer_formats=[("ds_fp4", {"act_block": 128})] * cache.num_layers,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    cpu_out = ex.decode(layer, hidden, w, ids).float()
    torch.cuda.synchronize()

    b = cache.bank_sources
    gpu_out = routed_experts_fp4(
        hidden, ids.clone(), w.contiguous(),
        b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
        b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
        swiglu_limit,
    ).float()

    rel = (cpu_out - gpu_out).abs().max() / (gpu_out.abs().max() + 1e-6)
    assert rel < 4e-2, f"ds_fp4 bs={bs} rel err {rel.item()}"


# mxfp4 and ds_fp4 apply the router weight on the output only
@pytest.mark.parametrize("make_cache, opts, apply_in", [
    (_make_cache, {}, False), (_make_cache, {}, True), (_make_nvfp4_cache, {}, False), (_make_nvfp4_cache, {}, True),
    (_make_mxfp4_cache, {}, False), (_make_dsfp4_cache, {"activation": "silu", "act_block": 128}, False),
], ids=["bf16-w-out", "bf16-w-in", "nvfp4-w-out", "nvfp4-w-in", "mxfp4-w-out", "ds_fp4-w-out"])
# 7 tokens on 3 threads split pass 2 into token groups of 4 and 3; 70 tokens on one thread share expert 0, so each of
# its pass 1 items runs 70 routes and one pass 2 item holds every token
@pytest.mark.parametrize("bs, threads", [(7, 3), (70, 1)], ids=["groups", "one-wide-group"])
def test_cpu_moe_tokens_sharing_experts_match_each_token_alone(make_cache, opts, apply_in, bs, threads):
    """Tokens of a batch that pick the same experts, as an MTP verify step's do, get bit for bit what each gets alone.

    Goes red if a work item grouped by expert reads another route's scratch, input or router weight,
    or a token block of pass 2 writes another token's row.
    """
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(11)
    L, E, H, I, top_k = 2, 8, 256, 256, 4
    opts = dict(opts)
    act = opts.pop("activation", "gpt_oss_swiglu" if make_cache is _make_mxfp4_cache else "silu")
    cache = make_cache(L, E, H, I)
    layer_formats = [(cache.quant_format, opts)] * L if opts else None
    ex = CpuMoeExecutor(cache, top_k=top_k, activation=act, apply_router_weight_on_input=apply_in, num_threads=threads,
                        max_tokens=bs, device=torch.device("cuda"), layer_formats=layer_formats)
    io = ex._io
    x = torch.randn(bs, H, dtype=torch.bfloat16) * 0.1
    w = torch.rand(bs, top_k, dtype=torch.float32)
    if bs == 7:
        # five experts over seven tokens: each expert serves several tokens, in different route slots; one GPU route (-1)
        ids = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2], [4, 2, 0, 1], [3, 4, 1, 0], [2, 3, 4, -1], [0, 4, 3, 1],
                            [1, 2, 4, 0]], dtype=torch.int32)
    else:
        # expert 0 in a different route slot per token, the other slots on distinct experts; some GPU routes (-1)
        ids = torch.stack([torch.cat([torch.zeros(1, dtype=torch.long), torch.randperm(E - 1)[: top_k - 1] + 1])
                           .roll(t % top_k) for t in range(bs)]).int()
        gpu = torch.arange(0, bs, 5)
        ids[gpu, (gpu + 1) % top_k] = -1

    def run(rows):
        n = len(rows)
        io["x"][:n].copy_(x[rows])
        io["ids"][:n].copy_(ids[rows])
        io["w"][:n].copy_(w[rows])
        io["y"].fill_(float("nan"))
        ex._ext.run(1, n)
        return io["y"][:n].clone()

    batch = run(list(range(bs)))
    alone = torch.cat([run([t]) for t in range(bs)])
    assert torch.equal(batch.view(torch.int16), alone.view(torch.int16))
    # a token alone has no shared expert, so its step is not grouped; the grouped step after it builds its groups anew
    assert torch.equal(run(list(range(bs))).view(torch.int16), batch.view(torch.int16))
    # y starts as NaN, so a row no item wrote is not finite
    assert batch.isfinite().all() and batch.ne(0).any(dim=1).all()


# --------------------------------------------------------------------------------
# Part 2: CUDA-graph capture/replay (cudaLaunchHostFunc submit/sync host nodes).
# --------------------------------------------------------------------------------


def _reference(cache, layer, hidden, ids, w, act="silu", apply_in=False):
    gu = cache.bank_sources["gate_up"][layer].float()
    dn = cache.bank_sources["down"][layer].float()
    I = gu.shape[1] // 2
    H = gu.shape[2]
    bs, top_k = ids.shape
    xf = hidden.float().cpu()
    out = torch.zeros(bs, H, dtype=torch.float32)
    for t in range(bs):
        for k in range(top_k):
            e = int(ids[t, k])
            if e < 0:
                continue
            wi = float(w[t, k]) if apply_in else 1.0
            wo = 1.0 if apply_in else float(w[t, k])
            gate = (gu[e, :I, :] @ xf[t]) * wi
            up = (gu[e, I : 2 * I, :] @ xf[t]) * wi
            g = (Fn.silu(gate) * up).bfloat16().float()
            out[t] += wo * (dn[e] @ g)
    return out


@pytest.fixture(scope="module")
def hip_probe_fault_library(tmp_path_factory):
    import importlib.util
    import os
    from pathlib import Path
    import shutil
    import subprocess

    if not torch.version.hip:
        pytest.skip("requires the HIP sync backend")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++ compiler for HIP fault injection")
    candidates = [Path(os.getenv("ROCM_HOME", "/opt/rocm")), Path("/opt/rocm")]
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec and spec.submodule_search_locations:
        candidates.append(Path(next(iter(spec.submodule_search_locations))))
    include = next((root / "include" for root in candidates if (root / "include/hip/hip_runtime.h").exists()), None)
    if include is None:
        pytest.skip("requires HIP SDK headers for fault injection")
    library = tmp_path_factory.mktemp("hip_probe") / "faults.so"
    command = [
        compiler, "-std=c++20", "-shared", "-fPIC", "-D__HIP_PLATFORM_AMD__=1",
        f"-I{include}", str(Path(__file__).with_name("hip_probe_faults.cpp")),
        "-ldl", "-o", str(library),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return library


@pytest.mark.parametrize("fault", ["dependency", "end-capture", "pending"])
def test_cpu_moe_hip_probe_error_recovery(hip_probe_fault_library, fault):
    """Rejected probes leave eager usable and preserve errors predating the probe."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import ctypes
        import os
        import runpy
        import sys

        import pytest
        import torch
        from freetoken.kernel import _cpu_moe
        from freetoken.moe.cpu_executor import CpuMoeExecutor

        shim = ctypes.CDLL(os.environ["LD_PRELOAD"])
        stream_ptr = torch.cuda.current_stream().cuda_stream
        fault = os.environ["FREETOKEN_TEST_HIP_PROBE_FAULT"]
        if fault == "pending":
            assert shim.probe_test_make_error() != 0
            pending = shim.probe_test_peek_error()
            with pytest.raises(RuntimeError, match="pending error before probe"):
                _cpu_moe.memops_probe(stream_ptr)
            assert shim.probe_test_peek_error() == pending
            assert shim.probe_test_begins() == 0
            sys.exit(0)

        helpers = runpy.run_path(sys.argv[1])
        torch.manual_seed(17)
        cache = helpers["_make_cache"](2, 8, 256, 128, scale=0.03)
        ex = CpuMoeExecutor(
            cache, top_k=4, activation="silu", apply_router_weight_on_input=False,
            num_threads=4, max_tokens=3, device=torch.device("cuda"),
        )
        assert not ex._flag_sync and not ex._graph_capture_safe
        assert shim.probe_test_injected() > 0
        assert shim.probe_test_begins() == shim.probe_test_ends()
        assert shim.probe_test_peek_error() == 0
        if fault == "dependency":
            assert shim.probe_test_removed_nodes() == 1
            assert shim.probe_test_last_end_rc() == 0
        else:
            assert shim.probe_test_last_end_rc() != 0

        for index in range(2):
            torch.manual_seed(23 + index)
            hidden = (torch.randn(3, 256) * 0.3).bfloat16().cuda()
            ids = torch.randint(0, 8, (3, 4), dtype=torch.int32).cuda()
            weights = torch.rand(3, 4).cuda()
            actual = ex.decode(1, hidden, weights, ids).float().cpu()
            expected = helpers["_reference"](cache, 1, hidden, ids.cpu(), weights.cpu())
            relative = (actual - expected).abs().max() / (expected.abs().max() + 1e-6)
            assert relative < 2e-2, relative

        stream = torch.cuda.Stream()
        with pytest.raises(RuntimeError, match="--cuda-graph-max-bs 0"):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
                ex.decode(1, hidden, weights, ids)
        assert torch.isfinite(ex.decode(1, hidden, weights, ids).cpu()).all()
    """)
    env = dict(os.environ, LD_PRELOAD=str(hip_probe_fault_library),
               FREETOKEN_TEST_HIP_PROBE_FAULT=fault, FREETOKEN_CPU_MOE_FLAG_SYNC="1")
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve())],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(torch.version.hip is None, reason="requires ROCm")
@pytest.mark.parametrize("fallback", ["handshake-probe", "graph-data"])
def test_cpu_moe_hip_unsafe_graph_keeps_eager_usable(monkeypatch, fallback):
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    if fallback == "handshake-probe":
        monkeypatch.setattr(_cpu_moe, "memops_probe", lambda stream: False)
    elif fallback == "graph-data":
        original = CpuMoeExecutor.decode_sync

        def corrupt_capture(self, *args, **kwargs):
            out = original(self, *args, **kwargs)
            return out + 1 if torch.cuda.is_current_stream_capturing() else out

        monkeypatch.setattr(CpuMoeExecutor, "decode_sync", corrupt_capture)

    cache = _make_cache(3, 8, 256, 128, scale=0.03)
    ex = CpuMoeExecutor(
        cache, top_k=4, activation="silu", apply_router_weight_on_input=False,
        num_threads=4, max_tokens=1, device=torch.device("cuda"),
    )
    dtype = torch.bfloat16
    assert not ex.graph_capture_safe(dtype)
    if fallback == "graph-data":
        assert ex._flag_sync and not ex._kernel_io
    hidden = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16).to(dtype)
    ids = torch.tensor([[0, 2, -1, 5]], device="cuda", dtype=torch.int32)
    weights = torch.tensor([[0.2, 0.3, 0.1, 0.4]], device="cuda")
    actual = ex.decode(1, hidden, weights, ids)
    expected = _reference(cache, 1, hidden, ids.cpu(), weights.cpu())
    assert actual.dtype == dtype
    relative = (actual.float().cpu() - expected).abs().max() / (expected.abs().max() + 1e-6)
    assert relative < 2e-2, relative
    with pytest.raises(RuntimeError, match="--cuda-graph-max-bs 0"):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream()):
            ex.decode(1, hidden, weights, ids)
    assert torch.isfinite(ex.decode(1, hidden, weights, ids).cpu()).all()


@pytest.mark.skipif(torch.version.hip is None, reason="requires ROCm")
def test_cpu_moe_hip_event_fallback_when_kernel_io_unavailable(monkeypatch):
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    monkeypatch.setattr(_cpu_moe, "kernel_io_probe", lambda stream: "mapped IO unavailable")
    cache = _make_cache(3, 8, 256, 128, scale=0.03)
    ex = CpuMoeExecutor(
        cache, top_k=4, activation="silu", apply_router_weight_on_input=False,
        num_threads=4, max_tokens=1, device=torch.device("cuda"),
    )
    assert ex._flag_sync and not ex._kernel_io
    assert ex.graph_capture_safe(torch.bfloat16)


@pytest.mark.skipif(torch.version.hip is None, reason="requires ROCm")
@pytest.mark.parametrize("graph_bs,max_bs", [(None, 0), ([], 4), (None, 1), ([1], 0), (None, None), (None, -1)])
def test_cpu_moe_hip_kernel_graph_mismatch_uses_event(monkeypatch, caplog, graph_bs, max_bs):
    from freetoken.engine.engine import Engine, logger
    from freetoken.engine.graph import _determine_cuda_graph_bs
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(0)
    graph_enabled = bool(_determine_cuda_graph_bs(graph_bs, max_bs, free_memory=1 << 30))
    monkeypatch.setattr(logger, "propagate", True)
    original = CpuMoeExecutor.decode_sync

    def corrupt_kernel_capture(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if self._kernel_io and torch.cuda.is_current_stream_capturing():
            return out + 1
        return out

    monkeypatch.setattr(CpuMoeExecutor, "decode_sync", corrupt_kernel_capture)
    cache = _make_cache(3, 8, 256, 128, scale=0.03)
    cache.set_cpu_executor = lambda executor: setattr(cache, "cpu_executor", executor)
    config = SimpleNamespace(
        max_running_req=1, decode_rows_per_req=1, moe_cpu_threads=4,
        cuda_graph_bs=graph_bs, cuda_graph_max_bs=max_bs, tp_info=SimpleNamespace(size=1),
    )
    layers = [SimpleNamespace(
        layer_id=i, top_k=4, activation="silu", apply_router_weight_on_input=False,
        alpha=1.702, limit=None, quant_method=SimpleNamespace(cpu_spec=lambda: ("bf16", {})),
    ) for i in range(3)]
    engine = SimpleNamespace(device=torch.device("cuda"), dtype=torch.bfloat16, tp_cpu_group=None)
    Engine._init_cpu_moe_executor(engine, config, cache, layers)
    ex = engine.cpu_moe_executor
    assert "not graph-safe" not in caplog.text
    assert bool(_determine_cuda_graph_bs(config.cuda_graph_bs, config.cuda_graph_max_bs, free_memory=1 << 30)) == graph_enabled
    assert ex._flag_sync and ex._kernel_io == (not graph_enabled)
    assert ex.graph_capture_safe(torch.bfloat16) == graph_enabled
    hidden = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2, -1, 5]], device="cuda", dtype=torch.int32)
    weights = torch.tensor([[0.2, 0.3, 0.1, 0.4]], device="cuda")
    if not graph_enabled:
        actual = ex.decode(1, hidden, weights, ids)
        expected = _reference(cache, 1, hidden, ids.cpu(), weights.cpu())
        relative = (actual.float().cpu() - expected).abs().max() / (expected.abs().max() + 1e-6)
        assert relative < 2e-2, relative
        return
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = ex.decode(1, hidden, weights, ids)
    for step in range(3):
        hidden.add_(0.125)
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference(cache, 1, hidden, ids.cpu(), weights.cpu())
        relative = (actual.float().cpu() - expected).abs().max() / (expected.abs().max() + 1e-6)
        assert relative < 2e-2, relative


@pytest.mark.skipif(torch.version.hip is None, reason="requires ROCm")
@pytest.mark.parametrize("kernel_only", [False, True])
@pytest.mark.parametrize("graph_enabled", [False, True])
def test_cpu_moe_hip_probe_rejects_common_eager_graph_error(monkeypatch, kernel_only, graph_enabled):
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    original = CpuMoeExecutor.decode_sync

    def corrupt(self, pending, add_to=None):
        out = original(self, pending, add_to=add_to)
        return out + 1 if not kernel_only or pending[2] else out

    monkeypatch.setattr(CpuMoeExecutor, "decode_sync", corrupt)
    cache = _make_cache(3, 8, 256, 128, scale=0.03)

    def make():
        return CpuMoeExecutor(cache, top_k=4, activation="silu", apply_router_weight_on_input=False,
                              num_threads=4, max_tokens=2, device=torch.device("cuda"), graph_enabled=graph_enabled)

    if kernel_only:
        ex = make()
        assert not ex._kernel_io
        assert ex.graph_capture_safe(torch.bfloat16) == graph_enabled
    else:
        with pytest.raises(RuntimeError, match="eager IO probe failed"):
            make()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("accumulate", [False, True])
def test_cpu_moe_graph_dtype_and_hybrid_accumulation(dtype, accumulate):
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    cache = _make_cache(3, 8, 256, 128, scale=0.03)
    ex = CpuMoeExecutor(cache, top_k=4, activation="silu", apply_router_weight_on_input=False,
                       num_threads=4, max_tokens=2, device=torch.device("cuda"), activation_dtype=dtype)
    assert ex.graph_capture_safe(dtype)
    hidden = torch.randn(2, 256, device="cuda", dtype=dtype)
    ids = torch.tensor([[0, 2, -1, 5], [-1, -1, -1, -1]], device="cuda", dtype=torch.int32)
    weights = torch.rand(2, 4, device="cuda")
    add = torch.randn_like(hidden)

    def forward():
        pending = ex.decode_submit(1, hidden, weights, ids)
        assert pending[2] == (ex._kernel_io and dtype == torch.bfloat16)
        return ex.decode_sync(pending, add_to=add.clone() if accumulate else None)

    forward()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = forward()
    for step in range(6):
        hidden.add_(0.125)
        ids.fill_(-1) if step % 2 else ids[0].copy_(torch.tensor([1, 3, -1, 7], device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        ex._io["x"][:2].copy_(hidden.cpu())
        ex._io["ids"][:2].copy_(ids.cpu())
        ex._io["w"][:2].copy_(weights.cpu())
        ex._ext.run(1, 2)
        expected = ex._io["y"][:2].to(dtype).clone()
        if accumulate:
            expected += add.cpu()
        assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("kernel_io", [False, True])
def test_cpu_moe_hip_event_record_failure_is_loud(hip_probe_fault_library, kernel_io):
    import os
    from pathlib import Path
    import subprocess
    import sys

    script = r"""
import ctypes, os, runpy, sys
import pytest
import torch
from freetoken.kernel import _cpu_moe
from freetoken.moe.cpu_executor import CpuMoeExecutor
helpers = runpy.run_path(sys.argv[1])
shim = ctypes.CDLL(sys.argv[2])
kernel_io = sys.argv[3] == 'True'
if not kernel_io:
    _cpu_moe.kernel_io_probe = lambda stream: 'forced memcpy fallback'
cache = helpers['_make_cache'](3, 8, 256, 128, scale=0.03)
def make_executor():
    return CpuMoeExecutor(cache, top_k=4, activation='silu', apply_router_weight_on_input=False,
        num_threads=4, max_tokens=1, device=torch.device('cuda'))
if kernel_io:
    ex = make_executor()
    assert ex._kernel_io and ex.graph_capture_safe(torch.bfloat16)
    hidden = torch.randn(1, 256, device='cuda', dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2, -1, 5]], device='cuda', dtype=torch.int32)
    weights = torch.tensor([[0.2, 0.3, 0.1, 0.4]], device='cuda')
    ex.decode(1, hidden, weights, ids)
    torch.cuda.synchronize()
    assert shim.probe_test_injected() == 0
    with pytest.raises(RuntimeError, match='publish input copies'):
        ex.decode(1, hidden.half(), weights, ids)
else:
    with pytest.raises(RuntimeError, match='publish input copies'):
        make_executor()
torch.cuda.synchronize()
assert shim.probe_test_injected() > 0
"""
    env = dict(os.environ, LD_PRELOAD=str(hip_probe_fault_library),
               FREETOKEN_TEST_HIP_PROBE_FAULT="publication-event", FREETOKEN_CPU_MOE_FLAG_SYNC="1")
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve()), str(hip_probe_fault_library), str(kernel_io)],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cpu_moe_decode_cuda_graph_replay():
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    torch.manual_seed(0)
    L, E, H, I, top_k = 3, 8, 512, 256, 2
    layer = 1
    bs = 4
    cache = _make_cache(L, E, H, I)

    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=8,
        max_tokens=bs,
        device=dev,
    )

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (bs, top_k), device=dev, dtype=torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    # Eager forward.
    out_eager = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()
    ref_eager = _reference(cache, layer, hidden, ids.cpu(), w.cpu())
    rel = (out_eager.float().cpu() - ref_eager).abs().max() / ref_eager.abs().max()
    assert rel < 2e-2, f"eager rel err {rel}"

    # Capture.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_cap = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()

    # Replay several times with NEW data; the captured host nodes must read the
    # freshly written pinned buffers, not the capture-time values.
    for it in range(3):
        torch.manual_seed(100 + it)
        new_hidden = torch.randn(bs, H, dtype=torch.bfloat16)
        new_ids = torch.randint(0, E, (bs, top_k), dtype=torch.int32)
        new_w = torch.rand(bs, top_k, dtype=torch.float32)
        hidden.copy_(new_hidden)
        ids.copy_(new_ids)
        w.copy_(new_w)
        g.replay()
        torch.cuda.synchronize()
        ref = _reference(cache, layer, new_hidden, new_ids, new_w)
        rel = (out_cap.float().cpu() - ref).abs().max() / ref.abs().max()
        assert rel < 2e-2, f"replay {it} rel err {rel}"

    # When the flag handshake is available (stream memops probed OK), the decodes above
    # must actually have exercised it -- guard against a silent fallback to the
    # host-func path making this test vacuous for the capture-embedded memops.
    if ex._flag_sync:
        assert ex._ext.flag_served() >= 4, "1 eager + 3 replay dispatches expected"
        assert not ex._ext.flag_pending(), "handshake at rest"
        assert not ex._unhealthy, "watchdog must not fire in normal operation"
        ex.raise_if_unhealthy()

    print("cpu moe cuda graph replay OK")



@pytest.mark.parametrize("w4a8", [False, True])
def test_staged_decode_fp32_with_joining_coordinator(w4a8):
    """The CPU-assisted decode's executor setup: explicit cpus (the coordinator computes too), fp32
    output and both nvfp4 GEMVs, driven by stage / signal / wait inside a CUDA graph; each replay
    computes the routes the pinned ids hold then (-1 = a GPU route, skipped)."""
    from freetoken.kernel.triton.nvfp4_dequant import dequant_nvfp4
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    L, E, H, I, top_k, layer = 2, 16, 1024, 256, 4, 1
    dev = torch.device("cuda")
    cache = _make_nvfp4_cache(L, E, H, I, seed=7)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    ex = CpuMoeExecutor(cache, top_k=top_k, activation="silu", apply_router_weight_on_input=False,
                        num_threads=3, max_tokens=1, device=dev, cpus=[1, 2, 3],
                        coordinator_joins=True, out_fp32=True, w4a8=w4a8)
    assert ("vnni" in ex.isa) == (w4a8 and "vnni" in ex._ext.isa_name())
    b = cache.bank_sources
    slots = torch.arange(E, device=dev, dtype=torch.int32)
    gu = dequant_nvfp4(b["gate_up_packed"][layer].to(dev), b["gate_up_scale"][layer].to(dev),
                       b["gate_up_global"][layer].to(dev), slots, dtype=torch.float32).cpu()
    dn = dequant_nvfp4(b["down_packed"][layer].to(dev), b["down_scale"][layer].to(dev),
                       b["down_global"][layer].to(dev), slots, dtype=torch.float32).cpu()

    def reference(x, ids, w):
        out = torch.zeros(H)
        for e, wk in zip(ids.tolist(), w.tolist()):
            if e >= 0:
                h = gu[e] @ x.float()
                out += wk * (dn[e] @ (Fn.silu(h[:I]) * h[I:]).bfloat16().float())
        return out

    io = ex.stage(layer, 1)
    out = torch.empty(1, H, device=dev)

    def step():
        ex.signal(layer, 1)
        out.copy_(ex.wait(layer, 1), non_blocking=True)

    def fill(seed):
        g = torch.Generator().manual_seed(seed)
        io["x"].copy_(torch.randn(1, H, generator=g).bfloat16())
        ids = torch.randperm(E, generator=g)[:top_k].to(torch.int32)
        ids[torch.rand(top_k, generator=g) < 0.4] = -1
        io["ids"].copy_(ids.view(1, -1))
        io["w"].copy_(torch.rand(1, top_k, generator=g))
        return reference(io["x"][0], io["ids"][0], io["w"][0])

    want = fill(0)
    step()
    torch.cuda.synchronize()
    tol = 3e-2 if w4a8 else 2e-3
    assert ((out[0].cpu() - want).norm() / want.norm()) < tol
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    for seed in range(1, 4):
        want = fill(seed)
        graph.replay()
        torch.cuda.synchronize()
        assert ((out[0].cpu() - want).norm() / max(want.norm(), 1e-6)) < tol
    if ex._flag_sync:
        assert ex._ext.flag_served() >= 4
        ex.raise_if_unhealthy()


def _w4a16_banks(g, E, H, I, down_groups):
    """Random AutoGPTQ int4 banks in the layout the offload cache keeps (models/wna16_banks.py)."""

    def ints(*shape):
        return torch.randint(-(2**31), 2**31 - 1, shape, generator=g, dtype=torch.int64).to(torch.int32)

    def scales(*shape):
        return (torch.rand(shape, generator=g) * 0.02 + 0.001).to(torch.float16)

    return {
        "gate_up": ints(E, H // 8, 2 * I), "gate_up_zero": ints(E, H // 128, 2 * I // 8),
        "gate_up_scale": scales(E, H // 128, 2 * I),
        "down": ints(E, I // 8, H), "down_zero": ints(E, down_groups, H // 8), "down_scale": scales(E, down_groups, H),
    }


def _w4a16_dequant(qw, qz, sc, k_off):
    """[K/8, N] int32 + zeros + scales -> exact W [K, N] in fp64."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    codes = ((qw.unsqueeze(1) >> shifts.view(1, 8, 1)) & 15).reshape(-1, qw.shape[1]).double()
    zeros = ((qz.unsqueeze(2) >> shifts.view(1, 1, 8)) & 15).reshape(qz.shape[0], -1).double() + 1
    g = (torch.arange(codes.shape[0]) + k_off) // 128
    return (codes - zeros[g]) * sc.double()[g]


def _bf16_once(d):
    """fp64 -> bf16 rounded once (torch's cast goes through fp32, which can double-round near a tie)."""
    f = d.float()
    u = f.view(torch.int32).clone()
    inexact = f.double() != d
    u = torch.where(inexact & (f.double().abs() > d.abs()), u - 1, u)
    return torch.where(inexact, u | 1, u).view(torch.float32).bfloat16()


def _w4a16_reference(banks, layer_k_off, x, ids, w):
    """Exact W4 math in fp64 with the model's one store point: the activation rounded to bf16."""
    T, H = x.shape
    y = torch.zeros(T, H, dtype=torch.float64)
    for t in range(T):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            if e < 0:
                continue
            h = x[t].double() @ _w4a16_dequant(banks["gate_up"][e], banks["gate_up_zero"][e], banks["gate_up_scale"][e], 0)
            inter = h.shape[0] // 2
            a = _bf16_once(h[:inter] / (1 + torch.exp(-h[:inter])) * h[inter:]).double()
            y[t] += float(w[t, k]) * (a @ _w4a16_dequant(banks["down"][e], banks["down_zero"][e], banks["down_scale"][e],
                                                         layer_k_off))
    return y


def _needs_avx512_bf16():
    from freetoken.moe.wna16_cpu_prefill import cpu_supported

    if not cpu_supported():
        pytest.skip("the W4A16 CPU kernel needs AVX-512 BF16")


@pytest.mark.parametrize("k_off,down_groups", [(0, 2), (96, 3)])
def test_w4a16_kernel_matches_exact_math(k_off, down_groups):
    """The W4A16 column kernel against exact W4 math: (code - zero) * x products are exact in
    vdpbf16ps, so only the fp32 sums round; deterministic call to call."""
    from freetoken.kernel import _cpu_moe

    _needs_avx512_bf16()
    g = torch.Generator().manual_seed(3)
    H, I = 512, 192
    b = _w4a16_banks(g, 2, H, I, down_groups)
    for qw, qz, sc, K, off in ((b["gate_up"][1], b["gate_up_zero"][1], b["gate_up_scale"][1], H, 0),
                               (b["down"][1], b["down_zero"][1], b["down_scale"][1], I, k_off)):
        # heavy-tailed activations, as real hidden states
        x = (torch.randn(K, generator=g) * torch.exp(torch.randn(K, generator=g))).bfloat16()
        got = _cpu_moe.w4a16_gemv(qw, qz, sc, x, off)
        assert torch.equal(got, _cpu_moe.w4a16_gemv(qw, qz, sc, x, off))
        exact = x.double() @ _w4a16_dequant(qw, qz, sc, off)
        assert ((got.double() - exact).norm() / exact.norm()) < 1e-6
        assert ((got.double() - exact).abs().max() / exact.abs().max()) < 1e-5


@pytest.mark.parametrize("k_off,down_groups", [(0, 2), (96, 3)])
def test_w4a16_staged_decode(k_off, down_groups):
    """The CPU-assisted decode's W4A16 executor (fp32 output, the coordinator computing too, driven by
    stage / signal / wait inside a CUDA graph) against exact W4 math with the activation rounded to
    bf16 where the GPU stores it; routes with id -1 (the GPU's) are skipped, and each replay reads the
    pinned inputs anew."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    _needs_avx512_bf16()
    L, E, H, I, top_k, layer = 2, 8, 512, 192, 4, 1
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(11)
    layers = [_w4a16_banks(g, E, H, I, down_groups) for _ in range(L)]
    cache = SimpleNamespace(quant_format="w4a16", num_layers=L, num_experts=E, decode_target="gpu", cpu_executor=None,
                            bank_sources={r: [b[r] for b in layers] for r in layers[0]})
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    ex = CpuMoeExecutor(cache, top_k=top_k, activation="silu", apply_router_weight_on_input=False, num_threads=3,
                        max_tokens=2, device=dev, cpus=[1, 2, 3], coordinator_joins=True, out_fp32=True,
                        w4a8=False, w4a16_down_k_off=k_off)
    assert "w4a16" in ex.isa  # set_w4a8 (the engine always calls it) rebuilds the tag
    io = ex.stage(layer, 2)
    out = torch.empty(2, H, device=dev)

    def step():
        ex.signal(layer, 2)
        out.copy_(ex.wait(layer, 2), non_blocking=True)

    def fill(seed):
        gg = torch.Generator().manual_seed(seed)
        x = (torch.randn(2, H, generator=gg) * torch.exp(torch.randn(2, H, generator=gg))).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=gg)[:top_k] for _ in range(2)]).to(torch.int32)
        ids[torch.rand(2, top_k, generator=gg) < 0.3] = -1
        w = torch.softmax(torch.randn(2, top_k, generator=gg), -1)
        io["x"].copy_(x)
        io["ids"].copy_(ids)
        io["w"].copy_(w)
        return _w4a16_reference(layers[layer], k_off, x, ids, w)

    def rel(want):
        return ((out.cpu().double() - want).norm() / want.norm()).item()

    want = fill(0)
    step()
    torch.cuda.synchronize()
    first = out.clone()
    assert rel(want) < 1e-3
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)
    for seed in range(1, 4):
        want = fill(seed)
        graph.replay()
        torch.cuda.synchronize()
        assert rel(want) < 1e-3
    if ex._flag_sync:
        ex.raise_if_unhealthy()


def test_cpu_moe_decode_cuda_graph_replay_mxfp4():
    """gpt-oss mxfp4 path under capture/replay: the host nodes must recompute the
    clamped-swiglu+bias GEMV from the freshly written pinned routing on each replay."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_mxfp4 import run_mxfp4_splitk_decode_experts as _run_mxfp4_splitk_decode_experts

    torch.manual_seed(7)
    L, E, H, I, top_k = 2, 8, 256, 256, 2
    layer, bs, alpha, limit = 1, 4, 1.702, 7.0
    cache = _make_mxfp4_cache(L, E, H, I)

    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    ex = CpuMoeExecutor(
        cache, top_k=top_k, activation="gpt_oss_swiglu",
        apply_router_weight_on_input=False, num_threads=8, max_tokens=bs, device=dev,
        swiglu_alpha=alpha, swiglu_limit=limit,
    )
    b = cache.bank_sources
    layer_banks = [b[n][layer].to(dev) for n in (
        "gate_up_blocks", "gate_up_scales", "gate_up_bias",
        "down_blocks", "down_scales", "down_bias")]

    def reference(hidden, ids, w):
        return _run_mxfp4_splitk_decode_experts(
            hidden, w, ids.clone(), *layer_banks,
            top_k=top_k, hidden_act_alpha=alpha, swiglu_limit=limit,
        ).float()

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (bs, top_k), device=dev, dtype=torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    ex.decode(layer, hidden, w, ids)  # eager warmup: materialize buffers + task
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_cap = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()

    for it in range(3):
        torch.manual_seed(300 + it)
        hidden.copy_(torch.randn(bs, H, dtype=torch.bfloat16))
        ids.copy_(torch.randint(0, E, (bs, top_k), dtype=torch.int32))
        w.copy_(torch.rand(bs, top_k, dtype=torch.float32))
        g.replay()
        torch.cuda.synchronize()
        ref = reference(hidden, ids, w)
        rel = (out_cap.float() - ref).abs().max() / (ref.abs().max() + 1e-6)
        assert rel < 4e-2, f"mxfp4 replay {it} rel err {rel.item()}"

    print("cpu moe cuda graph replay (mxfp4) OK")


def test_cpu_moe_decode_cuda_graph_replay_dsfp4():
    """DeepSeek-V4 ds_fp4 path under capture/replay: the 4-phase pipeline (input
    FP8 round-trip -> gate_up -> intermediate FP8 round-trip -> down) must recompute
    from the freshly written pinned routing on each replay."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

    torch.manual_seed(11)
    L, E, H, I, top_k = 2, 8, 256, 256, 4
    layer, bs, limit = 1, 4, 7.0
    cache = _make_dsfp4_cache(L, E, H, I)

    dev = torch.device("cuda")
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)

    ex = CpuMoeExecutor(
        cache, top_k=top_k, activation="silu",
        apply_router_weight_on_input=False, num_threads=8, max_tokens=bs, device=dev,
        swiglu_limit=limit, layer_formats=[("ds_fp4", {"act_block": 128})] * cache.num_layers,
    )
    b = cache.bank_sources
    layer_banks = [b[n][layer].to(dev) for n in (
        "gate_up_packed", "gate_up_scale", "down_packed", "down_scale")]

    def reference(hidden, ids, w):
        return routed_experts_fp4(hidden, ids.clone(), w.contiguous(), *layer_banks, limit).float()

    hidden = torch.randn(bs, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (bs, top_k), device=dev, dtype=torch.int32)
    w = torch.rand(bs, top_k, device=dev, dtype=torch.float32)

    ex.decode(layer, hidden, w, ids)  # eager warmup: materialize buffers + task
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out_cap = ex.decode(layer, hidden, w, ids)
    torch.cuda.synchronize()

    for it in range(3):
        torch.manual_seed(500 + it)
        hidden.copy_(torch.randn(bs, H, dtype=torch.bfloat16))
        ids.copy_(torch.randint(0, E, (bs, top_k), dtype=torch.int32))
        w.copy_(torch.rand(bs, top_k, dtype=torch.float32))
        g.replay()
        torch.cuda.synchronize()
        ref = reference(hidden, ids, w)
        rel = (out_cap.float() - ref).abs().max() / (ref.abs().max() + 1e-6)
        assert rel < 4e-2, f"ds_fp4 replay {it} rel err {rel.item()}"

    print("cpu moe cuda graph replay (ds_fp4) OK")


if __name__ == "__main__":
    for bs in (1, 2, 5, 16):
        test_cpu_decode_matches_gpu_decode_kernel(bs)
        print(f"bf16 bs={bs} OK")
    for bs in (1, 3, 8):
        test_cpu_decode_nvfp4_matches_dequant_then_gpu(bs)
        print(f"nvfp4 bs={bs} OK")
    for bs in (1, 4, 8):
        test_cpu_decode_mxfp4_matches_gpu_splitk(bs)
        print(f"mxfp4 bs={bs} OK")
    for bs in (1, 3, 8):
        test_cpu_decode_dsfp4_matches_gpu(bs)
        print(f"ds_fp4 bs={bs} OK")
    test_cpu_moe_decode_cuda_graph_replay()
    test_cpu_moe_decode_cuda_graph_replay_mxfp4()
    test_cpu_moe_decode_cuda_graph_replay_dsfp4()


def test_cpu_moe_executor_is_collectable():
    """The flag watchdog must not pin the executor against GC (it holds a weakref and
    re-derefs per tick): dropping the last reference collects the executor -- with its
    C++ worker pool and pinned banks -- and the watchdog daemon exits by itself."""
    import gc
    import time
    import weakref

    from freetoken.moe.cpu_executor import CpuMoeExecutor

    cache = _make_cache(2, 4, 64, 32)
    ex = CpuMoeExecutor(
        cache, top_k=2, activation="silu", apply_router_weight_on_input=False,
        num_threads=2, max_tokens=1, device=torch.device("cuda"),
    )
    watchdog = ex._watchdog if ex._flag_sync else None
    ref = weakref.ref(ex)
    del ex
    gc.collect()
    assert ref() is None, "executor must be collectable once the last reference drops"
    if watchdog is not None:
        watchdog.join(timeout=5.0)  # exits on the first tick after the weakref dies
        assert not watchdog.is_alive(), "watchdog thread must exit after executor GC"


_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4_row_f32(packed: torch.Tensor, scale: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
    """Exact fp32 dequant for one expert bank [OUT, IN//2] -> [OUT, IN]."""
    lo = (packed & 0xF).to(torch.long)
    hi = (packed >> 4).to(torch.long)
    codes = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)
    vals = _E2M1_TABLE[codes]
    sc = scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sc * glob.unsqueeze(-1)


def _nvfp4_exact_ref(
    cache,
    layer: int,
    x: torch.Tensor,
    ids: torch.Tensor,
    w: torch.Tensor,
    *,
    activation: str,
    alpha: float = 1.0,
    limit: float = float("inf"),
    apply_on_input: bool = False,
) -> torch.Tensor:
    b = cache.bank_sources
    gup, gus, gug = b["gate_up_packed"][layer], b["gate_up_scale"][layer], b["gate_up_global"][layer]
    dnp, dns, dng = b["down_packed"][layer], b["down_scale"][layer], b["down_global"][layer]
    I = gup.shape[1] // 2
    H = gup.shape[2] * 2
    T, top_k = ids.shape
    xf = x.float()
    out = torch.zeros(T, H, dtype=torch.float32)
    deq_gu: dict[int, torch.Tensor] = {}
    deq_dn: dict[int, torch.Tensor] = {}
    for t in range(T):
        for k in range(top_k):
            e = int(ids[t, k])
            if e < 0:
                continue
            if e not in deq_gu:
                deq_gu[e] = _dequant_nvfp4_row_f32(gup[e], gus[e], gug[e])
                deq_dn[e] = _dequant_nvfp4_row_f32(dnp[e], dns[e], dng[e])
            wi = float(w[t, k]) if apply_on_input else 1.0
            wo = 1.0 if apply_on_input else float(w[t, k])
            h = (deq_gu[e] @ xf[t]) * wi
            gate, up = h[:I], h[I:]
            if activation == "silu":
                act = Fn.silu(gate) * up
            elif activation == "swiglu_clamp":
                g = gate.clamp(max=limit)
                u = up.clamp(-limit, limit)
                act = g * torch.sigmoid(g * alpha) * u
            elif activation == "swigluoai":
                g = gate.clamp(max=limit)
                u = up.clamp(-limit, limit)
                act = g * torch.sigmoid(g * alpha) * (u + 1.0)
            else:
                raise ValueError(activation)
            out[t] += wo * (deq_dn[e] @ act.bfloat16().float())
    return out


@pytest.mark.parametrize("T", [1, 3, 6, 10, 18])
@pytest.mark.parametrize("out_fp32", [True, False])
@pytest.mark.parametrize("activation", ["silu", "swiglu_clamp"])
def test_nvfp4_tiled_multitoken_shared_experts(T, out_fp32, activation):
    """Multi-token expert-tiled AVX-512-BF16 NVFP4 path + active-route compaction:
    shared experts (including >MT=8 routes per expert and >16 active tokens), all-(-1)
    tokens, all-(-1) empty batch, fp32 and bf16 output, silu and swiglu_clamp."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    L, E, H, I, top_k = 1, 16, 256, 192, 6
    cache = _make_nvfp4_cache(L, E, H, I, seed=42 + T)
    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=False,
        num_threads=4,
        max_tokens=T,
        device=torch.device("cpu"),
        swiglu_alpha=1.0,
        swiglu_limit=5.0 if activation == "swiglu_clamp" else None,
        out_fp32=out_fp32,
        w4a8=False,
    )
    io = ex.stage(0, T)

    g = torch.Generator().manual_seed(1000 + T + int(out_fp32) * 17)
    x = (torch.randn(T, H, generator=g) * 2.0).bfloat16()
    ids = torch.full((T, top_k), -1, dtype=torch.int32)
    for t in range(T):
        if T >= 3 and t == 1:
            continue  # leave token 1 with 0 active routes (all -1)
        # Share experts 0 and 3 across every active token to exercise multi-token tiling
        ids[t, 0] = 0
        ids[t, 1] = 3
        ids[t, 2] = (t % 5) + 4
        if t % 2 == 0:
            ids[t, 3] = 11
    w = torch.rand(T, top_k, generator=g, dtype=torch.float32)

    io["x"].copy_(x)
    io["ids"].copy_(ids)
    io["w"].copy_(w)
    io["y"].fill_(999.0)  # sentinel: inactive rows must be overwritten with 0
    ex._ext.run(0, T)
    got = io["y"].clone()

    ref = _nvfp4_exact_ref(
        cache, 0, x, ids, w,
        activation=activation,
        alpha=1.0,
        limit=5.0 if activation == "swiglu_clamp" else float("inf"),
    )
    if T >= 3:
        assert torch.equal(got[1], torch.zeros_like(got[1])), "all-(-1) token must be exact zero"
    tol = 2e-4 if out_fp32 else 1.5e-2
    rel = (got.float() - ref).abs().max() / (ref.abs().max() + 1e-6)
    assert rel < tol, f"T={T} out_fp32={out_fp32} act={activation} rel={rel.item()}"

    # Empty active-route batch: every token has all -1 routes -> strict zeros
    io["ids"].fill_(-1)
    io["y"].fill_(777.0)
    ex._ext.run(0, T)
    assert torch.equal(io["y"], torch.zeros_like(io["y"])), "empty active batch must zero output"


def test_nvfp4_tiled_pooled_high_expert_ids_and_epilogues():
    """High expert IDs (pooled bank style, sparse expert_slot reset across calls),
    swigluoai epilogue, apply_router_weight_on_input=True, and thread-count determinism."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    # Pooled-like large num_experts (4096) with compact dims
    E, H, I, top_k, T = 4096, 128, 64, 4, 6
    cache = _make_nvfp4_cache(1, E, H, I, seed=77)
    ex = CpuMoeExecutor(
        cache,
        top_k=top_k,
        activation="swigluoai",
        apply_router_weight_on_input=True,
        num_threads=4,
        max_tokens=T,
        device=torch.device("cpu"),
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        out_fp32=True,
        w4a8=False,
    )
    io = ex.stage(0, T)

    g = torch.Generator().manual_seed(99)
    high_pools = [
        [0, 1, 2047, 4095],
        [4095, 3000, 1024, 512],
        [2048, 2048, 4094, 7],  # duplicate expert within same token
    ]
    for step, pool in enumerate(high_pools):
        x = (torch.randn(T, H, generator=g) * 1.5).bfloat16()
        ids = torch.full((T, top_k), -1, dtype=torch.int32)
        for t in range(T):
            for k in range(top_k):
                if (t + k) % 3 != 0:
                    ids[t, k] = pool[(t + k) % len(pool)]
        w = torch.rand(T, top_k, generator=g, dtype=torch.float32)
        io["x"].copy_(x)
        io["ids"].copy_(ids)
        io["w"].copy_(w)
        io["y"].fill_(-123.0)
        ex._ext.run(0, T)
        got = io["y"].clone()
        ref = _nvfp4_exact_ref(
            cache, 0, x, ids, w,
            activation="swigluoai", alpha=1.702, limit=7.0, apply_on_input=True,
        )
        rel = (got - ref).abs().max() / (ref.abs().max() + 1e-6)
        assert rel < 2e-4, f"step={step} pooled high ids rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("qtype_name", ["Q4_0", "Q4_K", "IQ4_XS", "Q2_0", "IQ2_XXS", "IQ3_XXS", "Q5_1", "Q5_K", "IQ4_NL", "Q8_0"])
def test_gguf_cpu_prefill_and_hybrid_parity(qtype_name):
    import numpy as np
    from freetoken.kernel import ggml, ggml_cpu
    from freetoken.layers.quantization.ggml_types import block_size, row_bytes
    from freetoken.layers.quantization.moe.base import ExpertView, MoEConfig
    from freetoken.layers.quantization.moe.gguf import GgmlMoEKernel
    from freetoken.layers.quantization.scheme import gguf_scheme
    from freetoken.moe.wna16_cpu_prefill import GgufCpuPrefill
    from freetoken.third_party.gguf import GGMLQuantizationType as QType

    if ggml_cpu.select() is None:
        pytest.skip("requires x86-64 ggml-cpu kernels")
    qtype = int(getattr(QType, qtype_name))
    E, H, I, T, K = 8, 256, 256, 64, 3
    rng = np.random.default_rng(77)

    def make_bank(rows, k):
        rb = row_bytes(qtype, k)
        if qtype == int(QType.Q4_0):
            from freetoken.third_party.gguf import quants

            w = rng.normal(0, 0.05, (E, rows, k)).astype(np.float32)
            return torch.from_numpy(quants.quantize(w, QType.Q4_0).view(np.uint8).reshape(E, rows, rb))
        bs = block_size(qtype)
        bb = row_bytes(qtype, bs)
        b = rng.integers(0, 256, (E, rows, k // bs, bb), dtype=np.uint8)
        b[..., 0] = 0x00
        b[..., 1] = 0x18
        if qtype in (int(QType.Q4_K), int(QType.Q5_K), int(QType.Q5_1)):
            b[..., 2] = 0x00
            b[..., 3] = 0x18
        return torch.from_numpy(b.reshape(E, rows, rb))

    def to_gpu_bank(cpu_t, rows, k):
        rb = row_bytes(qtype, k)
        flat = torch.zeros(E * rows + 1, rb, dtype=torch.uint8, device="cuda")
        flat[: E * rows].copy_(cpu_t.view(E * rows, rb))
        return flat[: E * rows].view(E, rows, rb)

    gu_cpu = make_bank(2 * I, H)
    dn_cpu = make_bank(H, I)
    gu_gpu = to_gpu_bank(gu_cpu, 2 * I, H)
    dn_gpu = to_gpu_bank(dn_cpu, H, I)

    scheme = gguf_scheme((qtype, qtype, qtype))
    cfg = MoEConfig(num_experts=E, hidden=H, intermediate=I, top_k=K, scheme=scheme, activation="silu")
    kernel = GgmlMoEKernel()
    layer = SimpleNamespace(
        activation="silu", alpha=1.0, limit=None, has_bias=False,
        apply_router_weight_on_input=False, quant_method=SimpleNamespace(cfg=cfg),
    )
    view = ExpertView({"gate_up": gu_gpu, "down": dn_gpu})

    x_gpu = (torch.randn(T, H, device="cuda", dtype=torch.bfloat16) / 4)
    ids_gpu = torch.randint(0, E, (T, K), dtype=torch.int32, device="cuda")
    w_gpu = torch.full((T, K), 1.0 / K, dtype=torch.float32, device="cuda")

    ref = kernel.apply(layer, x_gpu, w_gpu, ids_gpu, view, is_prefill=True).float()

    cpu_pf = GgufCpuPrefill(hidden=H, inter=I, num_experts=E, top_k=K, max_tokens=T, threads=4, cpus=[], activation="silu")
    cpu_pf.set_layer(0, {"gate_up": gu_cpu, "down": dn_cpu}, gate_up_type=qtype, down_type=qtype)

    # 1. All-CPU prefill
    cpu_pf.x[:T].copy_(x_gpu.cpu())
    cpu_pf.ids[:T].copy_(ids_gpu.cpu())
    cpu_pf.w[:T].copy_(w_gpu.cpu())
    cpu_pf.forward(0, cpu_pf.x[:T], cpu_pf.ids[:T], cpu_pf.w[:T], cpu_pf.y[:T])
    rel_rms_all = ((cpu_pf.y[:T].cuda() - ref).square().mean().sqrt() / (ref.square().mean().sqrt() + 1e-6)).item()
    assert rel_rms_all < 2e-2, f"{qtype_name} all-CPU rel-RMS={rel_rms_all}"

    # 2. 50/50 hybrid GPU + CPU prefill
    gpu_ids = torch.where(ids_gpu < E // 2, ids_gpu, -1)
    cpu_ids = torch.where(ids_gpu >= E // 2, ids_gpu, -1)
    cpu_pf.ids[:T].copy_(cpu_ids.cpu())
    cpu_pf.forward(0, cpu_pf.x[:T], cpu_pf.ids[:T], cpu_pf.w[:T], cpu_pf.y[:T])
    gpu_y, gpu_w = kernel.prefill_partial(layer, x_gpu, w_gpu, gpu_ids, view)
    hybrid_out = ggml.moe_weighted_sum_merge(gpu_y, None, gpu_w, cpu_pf.y[:T]).float()
    rel_rms_hyb = ((hybrid_out - ref).square().mean().sqrt() / (ref.square().mean().sqrt() + 1e-6)).item()
    assert rel_rms_hyb < 2e-2, f"{qtype_name} hybrid rel-RMS={rel_rms_hyb}"

