"""Packed GGUF ops against gguf-py's CPU dequantization and PyTorch math."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from freetoken.kernel import ggml
from freetoken.layers.quantization.ggml_types import pad_rows
from freetoken.third_party.gguf import GGMLQuantizationType as QType
from freetoken.third_party.gguf import quants

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def _q4_weights(shape, seed=690):
    values = np.random.default_rng(seed).normal(0, 0.1, shape).astype(np.float32)
    packed = quants.quantize(values, QType.Q4_0)
    reference = torch.from_numpy(quants.dequantize(packed, QType.Q4_0))
    # ggml's last MMQ tile may read an extra partial row.
    storage = torch.zeros(*packed.shape[:-2], packed.shape[-2] + 1, packed.shape[-1], dtype=torch.uint8, device="cuda")
    storage[..., :-1, :].copy_(torch.from_numpy(packed))
    return storage[..., :-1, :], reference


def _nvfp4_weights(shape, seed=765):
    """Random NVFP4 blocks over every fp4 code and every UE4M3 scale code below NaN (0x7F), padded for MMQ."""
    rng = np.random.default_rng(seed)
    rows, k = shape
    blocks = k // 64
    d = rng.integers(0, 0x7F, (rows, blocks, 4), dtype=np.uint8)
    qs = rng.integers(0, 256, (rows, blocks, 32), dtype=np.uint8)
    packed = np.concatenate([d, qs], axis=-1).reshape(rows, blocks * 36)
    reference = torch.from_numpy(quants.dequantize(packed, QType.NVFP4))
    storage = torch.zeros(rows + pad_rows(int(QType.NVFP4), k), packed.shape[-1], dtype=torch.uint8, device="cuda")
    storage[:rows].copy_(torch.from_numpy(packed))
    return storage, reference


def _iq1_m_weights(shape, exact_sums, seed=1729):
    """Random IQ1_M blocks over every grid index, shift bit and 3-bit scale, padded for MMQ.

    Super-scales are random fp16 in [0.005, 0.02], every bit of which the loader decodes. With ``exact_sums`` they are
    m / 1024 (m in 5..20) instead: every product with ``_activation`` is then a multiple of 2^-19 and the sums are exact
    in fp32, so the kernel and the reference round a bf16 / fp16 result alike.
    """
    rng = np.random.default_rng(seed)
    *lead, rows, k = shape
    blocks = (*lead, rows, k // 256)
    qs = rng.integers(0, 256, (*blocks, 32), dtype=np.uint8)
    qh = rng.integers(0, 256, (*blocks, 16), dtype=np.uint8)
    d = rng.integers(5, 21, blocks) / 1024 if exact_sums else rng.uniform(0.005, 0.02, blocks)
    d = d.astype(np.float16).view(np.uint16)
    # the super-scale's four nibbles sit in the top nibble of the four uint16 scale words
    scales = rng.integers(0, 1 << 12, (*blocks, 4), dtype=np.uint16) | (((d[..., None] >> (4 * np.arange(4, dtype=np.uint16))) & 0xF) << 12)
    packed = np.concatenate([qs, qh, scales.astype("<u2").view(np.uint8)], axis=-1).reshape(*lead, rows, -1)
    reference = torch.from_numpy(quants.dequantize(packed, QType.IQ1_M))
    storage = torch.zeros(*lead, rows + 1, packed.shape[-1], dtype=torch.uint8, device="cuda")
    storage[..., :-1, :].copy_(torch.from_numpy(packed))
    return storage[..., :-1, :], reference


def _activation(shape, dtype, seed=19):
    rng = np.random.default_rng(seed)
    half = rng.integers(-127, 128, (*shape[:-1], shape[-1] // 32, 16))
    half[..., 0] = 127
    # Exactly representable q8_1 inputs with zero block sums isolate weight math.
    values = np.concatenate([half, -half], axis=-1).reshape(shape).astype(np.float32) / 64
    return torch.from_numpy(values).to("cuda", dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_q4_dequantize_and_rows(dtype):
    w, ref = _q4_weights((64, 256))
    actual = ggml.dequantize(w, int(QType.Q4_0), 256, dtype)
    torch.testing.assert_close(actual.cpu(), ref.to(dtype), atol=0, rtol=0)
    ids = torch.tensor([63, 0, 17, 17], dtype=torch.int32, device="cuda")
    rows = ggml.get_rows(w, int(QType.Q4_0), 256, ids, dtype)
    torch.testing.assert_close(rows.cpu(), ref[ids.cpu().long()].to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 17])
def test_q4_matrix_matches_cpu(dtype, batch):
    w, ref = _q4_weights((64, 256))
    x = _activation((batch, 256), dtype)
    actual = ggml.mul_mat(w, int(QType.Q4_0), x)
    expected = F.linear(x.cpu().float(), ref).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 4, 17])
@pytest.mark.parametrize("per_route_x", [False, True])
@pytest.mark.parametrize("inactive", [False, True])
def test_q4_moe_routes_match_cpu(dtype, batch, per_route_x, inactive):
    w, ref = _q4_weights((4, 64, 256))
    x = _activation((batch, 2, 256) if per_route_x else (batch, 256), dtype)
    ids = torch.tensor([[i % 4, (i + 1) % 4] for i in range(batch)], dtype=torch.int32, device="cuda")
    if inactive:  # hybrid decode hands the GPU the CPU's routes as id -1: zero rows, no expert read
        ids[::2, 0] = -1
    actual = ggml.mul_mat_id(w, int(QType.Q4_0), x, ids, inactive=inactive)
    xs = x.cpu().float() if per_route_x else x.cpu().float().unsqueeze(1).expand(-1, 2, -1)
    expected = torch.einsum("tjk, tjok -> tjo", xs, ref[ids.cpu().long().clamp_min(0)])
    expected[ids.cpu() < 0] = 0
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), atol=2e-4, rtol=1e-3)


# several sort blocks and two expert-scan passes; one sort block and five passes; a 32k-token prefill chunk; more experts than the 48 KiB shared memory default holds (an offloaded MoE's slot pool), in one sort block and in several
@pytest.mark.parametrize("n_experts, top_k, batch", [(300, 8, 1500), (1100, 2, 600), (4, 2, 32768), (12300, 8, 16), (12300, 8, 600)])
@pytest.mark.parametrize("per_route_x", [False, True])
@pytest.mark.parametrize("inactive", [False, True])
def test_q4_moe_skewed_routes_match_cpu(n_experts, top_k, batch, per_route_x, inactive):
    w, ref = _q4_weights((n_experts, 64, 256))
    x = _activation((batch, top_k, 256) if per_route_x else (batch, 256), torch.float32)
    gen = torch.Generator().manual_seed(866)
    # Zipf-like expert popularity, a third of the experts never routed to
    popularity = (1 / torch.arange(1, n_experts + 1, dtype=torch.float64) ** 1.2)[torch.randperm(n_experts, generator=gen)]
    popularity[torch.randperm(n_experts, generator=gen)[: n_experts // 3]] = 0
    ids = torch.multinomial(popularity.expand(batch, -1), top_k, generator=gen).to(torch.int32)
    if inactive:
        ids[::3, 0] = -1
    actual = ggml.mul_mat_id(w, int(QType.Q4_0), x, ids.cuda(), inactive=inactive).cpu()
    xs = x.cpu().float() if per_route_x else x.cpu().float().unsqueeze(1).expand(-1, top_k, -1)
    expected = torch.zeros(batch, top_k, 64)
    for e in ids.unique().tolist():
        if e >= 0:
            route = ids == e
            expected[route] = xs[route] @ ref[e].T
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-3)
    if n_experts > 1000 and batch >= 600:
        # Slot-pool active_experts sizing: bound distinct active slots to a subset of the pool.
        sub = torch.where(ids >= 0, ids % 256, ids)
        act_sub = ggml.mul_mat_id(w, int(QType.Q4_0), x, sub.cuda(), inactive=inactive, active_experts=256).cpu()
        ref_sub = ggml.mul_mat_id(w, int(QType.Q4_0), x, sub.cuda(), inactive=inactive).cpu()
        torch.testing.assert_close(act_sub, ref_sub, atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 17, 300])
def test_iq1_m_matrix_and_moe_routes_match_cpu(dtype, batch):
    # llama.cpp has no IQ1_M MMQ: above the vector kernel's batch this runs FreeToken's IQ1_M tile loader
    exact_sums = dtype != torch.float32
    w, ref = _iq1_m_weights((64, 512), exact_sums)
    x = _activation((batch, 512), dtype)
    actual = ggml.mul_mat(w, int(QType.IQ1_M), x)
    torch.testing.assert_close(actual.cpu(), F.linear(x.cpu().float(), ref).to(dtype), atol=2e-4, rtol=1e-3)
    w, ref = _iq1_m_weights((4, 64, 512), exact_sums)
    ids = torch.tensor([[i % 4, (i + 1) % 4] for i in range(batch)], dtype=torch.int32, device="cuda")
    actual = ggml.mul_mat_id(w, int(QType.IQ1_M), x, ids)
    expected = torch.einsum("tk, tjok -> tjo", x.cpu().float(), ref[ids.cpu().long()]).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_q4_shared_q8_matches_internal_quantization(dtype):
    w, _ = _q4_weights((64, 256))
    x = _activation((1, 256), dtype)
    expected = ggml.mul_mat(w, int(QType.Q4_0), x)
    actual = ggml.mul_mat(w, int(QType.Q4_0), x, xq=ggml.quantize_q8_1(x))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_q4_nondefault_stream():
    w, ref = _q4_weights((64, 256))
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = _activation((1, 256), torch.float32)
        actual = ggml.mul_mat(w, int(QType.Q4_0), x)
        copied = actual.clone()
    stream.synchronize()
    torch.testing.assert_close(copied.cpu(), F.linear(x.cpu(), ref), atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_nvfp4_dequantize_and_rows(dtype):
    # 320 values: five NVFP4 blocks, not a multiple of the 256-value super-block the k-quant get_rows path needs
    w, ref = _nvfp4_weights((64, 320))
    actual = ggml.dequantize(w[:64], int(QType.NVFP4), 320, dtype)
    torch.testing.assert_close(actual.cpu(), ref.to(dtype), atol=0, rtol=0)
    ids = torch.tensor([63, 0, 17, 17], dtype=torch.int32, device="cuda")
    rows = ggml.get_rows(w, int(QType.NVFP4), 320, ids, dtype)
    torch.testing.assert_close(rows.cpu(), ref[ids.cpu().long()].to(dtype), atol=0, rtol=0)


def test_split_hit_miss_and_weighted_sum_merge():
    from freetoken.kernel.pinned import alloc_pinned_tensor

    ids = torch.tensor([[0, 2, -1, 5], [3, 1, 2, -1]], dtype=torch.int32, device="cuda")
    evict = torch.tensor([2, 5, 9, 9], dtype=torch.int32, device="cuda")
    num_copy = torch.tensor([2], dtype=torch.int64, device="cuda")
    hit, miss = ggml.split_hit_miss_ids(ids, evict, num_copy)
    assert torch.equal(hit.cpu(), torch.tensor([[0, -1, -1, -1], [3, 1, -1, -1]], dtype=torch.int32))
    assert torch.equal(miss.cpu(), torch.tensor([[-1, 2, -1, 5], [-1, -1, 2, -1]], dtype=torch.int32))

    y_a = torch.randn(2, 4, 64, dtype=torch.bfloat16, device="cuda")
    y_b = torch.randn(2, 4, 64, dtype=torch.bfloat16, device="cuda")
    w = torch.rand(2, 4, dtype=torch.float32, device="cuda")
    cpu_y = alloc_pinned_tensor(2, 64, dtype=torch.float32)
    cpu_y.normal_()
    actual = ggml.moe_weighted_sum_merge(y_a, y_b, w, cpu_y)
    ref = ((y_a.float() + y_b.float()) * w.unsqueeze(-1)).sum(dim=1) + cpu_y.cuda()
    torch.testing.assert_close(actual.cpu(), ref.cpu().to(torch.bfloat16), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("qtype", [QType.Q4_0, QType.Q4_K, QType.IQ4_XS, QType.Q6_K])
@pytest.mark.parametrize("activation", ["silu", "swiglu_clamp"])
def test_ggml_moe_decode_overlapped_parity(qtype, activation):
    from types import SimpleNamespace

    from freetoken.layers.quantization.ggml_types import row_bytes
    from freetoken.layers.quantization.moe.base import ExpertView, MoEConfig
    from freetoken.layers.quantization.moe.gguf import GgmlMoEKernel
    from freetoken.layers.quantization.scheme import gguf_scheme

    E, H, I, T, K = 6, 256, 256, 2, 3
    rng = np.random.default_rng(123)

    def make_weights(rows, k):
        if qtype == QType.Q4_0:
            f = rng.normal(0, 0.05, (E, rows, k)).astype(np.float32)
            return torch.from_numpy(quants.quantize(f, qtype)).cuda()
        # Random valid blocks with finite positive fp16 scales (bytes 0..2 or 0..4)
        rb = row_bytes(int(qtype), k)
        b = rng.integers(0, 256, (E, rows, rb), dtype=np.uint8)
        b[..., 0] = 0x00
        b[..., 1] = 0x18  # fp16 ~0.0005
        if qtype == QType.Q4_K:
            b[..., 2] = 0x00
            b[..., 3] = 0x18
        elif qtype == QType.Q6_K:
            b[..., -2] = 0x00
            b[..., -1] = 0x18
        return torch.from_numpy(b).cuda()

    gu_p = make_weights(2 * I, H)
    dn_p = make_weights(H, I)

    scheme = gguf_scheme((int(qtype), int(qtype), int(qtype)))
    cfg = MoEConfig(num_experts=E, hidden=H, intermediate=I, top_k=K, scheme=scheme,
                    activation=activation, limit=7.0 if activation == "swiglu_clamp" else None)
    kernel = GgmlMoEKernel()
    layer = SimpleNamespace(
        activation=activation, alpha=1.0, limit=cfg.limit, has_bias=False,
        apply_router_weight_on_input=False, quant_method=SimpleNamespace(cfg=cfg),
    )
    view = ExpertView({"gate_up": gu_p, "down": dn_p})
    x = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") / 4
    ids = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.int32, device="cuda")
    w = torch.full((T, K), 1.0 / K, dtype=torch.float32, device="cuda")

    ref = kernel.apply(layer, x, w, ids, view, is_prefill=False)

    # 1. Overlapped decode with copy=(evict=[2, 5], num=2)
    evict = torch.tensor([2, 5, 0, 0], dtype=torch.int32, device="cuda")
    num_copy = torch.tensor([2], dtype=torch.int64, device="cuda")
    started = []
    joined = []
    out = kernel.decode_overlapped(
        layer, x, w, ids, view, (evict, num_copy),
        lambda: started.append(True), lambda: joined.append(True),
    )
    assert started == [True] and joined == [True]
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # 2. Split decode: GPU computes slots >= 0, CPU partial provides the -1 route
    cpu_ids = ids.clone()
    cpu_ids[0, 1] = -1  # expert 2 on CPU
    cpu_ids[1, 2] = -1  # expert 5 on CPU
    only_cpu = torch.full_like(ids, -1)
    only_cpu[0, 1] = 2
    only_cpu[1, 2] = 5
    y_cpu, w_cpu = kernel._run_routes(layer, x, w, only_cpu, view, is_prefill=False, inactive=True)
    cpu_y = (y_cpu.float() * w_cpu.unsqueeze(-1)).sum(dim=1)
    out_split = kernel.decode_overlapped(
        layer, x, w, cpu_ids, view, (evict[:0], torch.zeros(1, dtype=torch.int64, device="cuda")),
        lambda: None, lambda: None, cpu_y=cpu_y, cpu_wait=lambda: None,
    )
    torch.testing.assert_close(out_split, ref, atol=1e-2, rtol=1e-2)


def test_gguf_shard_cols_and_tiled_cols():
    from types import SimpleNamespace

    from freetoken.kernel import ggml
    from freetoken.layers.quantization.ggml_types import row_bytes
    from freetoken.models.gguf.tensors import shard_cols, shard_tiled_cols

    rng = np.random.default_rng(7)
    rows, k_aligned, k_unaligned = 16, 512, 640
    # 1. Q8_0 raw col shard (640 / 2 = 320, multiple of 32)
    f_q8 = rng.normal(0, 0.1, (rows, k_unaligned)).astype(np.float32)
    packed_q8 = torch.from_numpy(quants.quantize(f_q8, QType.Q8_0)).view(rows, row_bytes(int(QType.Q8_0), k_unaligned))
    info_q8 = SimpleNamespace(
        name="t_q8", ggml_type=int(QType.Q8_0), ne=(k_unaligned, rows),
        nbytes=packed_q8.numel(), data=lambda: packed_q8.numpy(),
    )
    w0_q8, deq0 = shard_cols(info_q8, 0, 2)
    w1_q8, deq1 = shard_cols(info_q8, 1, 2)
    assert not deq0 and not deq1
    x = torch.randn(3, k_unaligned, dtype=torch.bfloat16, device="cuda")
    ref_q8 = ggml.mul_mat(packed_q8.cuda(), int(QType.Q8_0), x)
    part0 = ggml.mul_mat(w0_q8.cuda(), int(QType.Q8_0), x[:, :320])
    part1 = ggml.mul_mat(w1_q8.cuda(), int(QType.Q8_0), x[:, 320:])
    torch.testing.assert_close(part0 + part1, ref_q8, atol=2e-2, rtol=2e-2)

    # 2. Q4_K non-block-aligned col shard (768 / 2 = 384, 384 % 256 != 0) -> BF16 dequant fallback
    k_q4k = 768
    rb_k = row_bytes(int(QType.Q4_K), k_q4k)
    b_k = rng.integers(0, 256, (rows, rb_k), dtype=np.uint8)
    b_k[..., 0::144] = 0x00
    b_k[..., 1::144] = 0x18
    b_k[..., 2::144] = 0x00
    b_k[..., 3::144] = 0x18
    packed_k = torch.from_numpy(b_k)
    info_k = SimpleNamespace(
        name="t_q4k", ggml_type=int(QType.Q4_K), ne=(k_q4k, rows),
        nbytes=packed_k.numel(), data=lambda: packed_k.numpy(),
    )
    w0_k, deq0 = shard_cols(info_k, 0, 2)
    w1_k, deq1 = shard_cols(info_k, 1, 2)
    assert deq0 and deq1 and w0_k.dtype == torch.bfloat16 and w0_k.shape == (rows, 384)
    xk = torch.randn(3, k_q4k, dtype=torch.bfloat16, device="cuda")
    from freetoken.layers.quantization.ggml_types import pad_rows
    pad_k = torch.cat([packed_k, torch.zeros(pad_rows(int(QType.Q4_K), k_q4k), rb_k, dtype=torch.uint8)]).cuda()
    ref_k = ggml.mul_mat(pad_k[:rows], int(QType.Q4_K), xk)
    p0_k = torch.mm(xk[:, :384], w0_k.cuda().t())
    p1_k = torch.mm(xk[:, 384:], w1_k.cuda().t())
    rel_rms_k = ((p0_k + p1_k - ref_k).float().square().mean().sqrt() / (ref_k.float().square().mean().sqrt() + 1e-6)).item()
    assert rel_rms_k < 2e-2, f"Q4_K fallback rel-RMS={rel_rms_k}"

    # 3. Tiled cols (outer=3, inner=16*128=2048 -> inner_loc=1024, Q8_0)
    outer, inner = 3, 2048
    k_tiled = outer * inner
    f_t = rng.normal(0, 0.1, (rows, k_tiled)).astype(np.float32)
    packed_t = torch.from_numpy(quants.quantize(f_t, QType.Q8_0)).view(rows, row_bytes(int(QType.Q8_0), k_tiled))
    info_t = SimpleNamespace(
        name="t_tiled", ggml_type=int(QType.Q8_0), ne=(k_tiled, rows),
        nbytes=packed_t.numel(), data=lambda: packed_t.numpy(),
    )
    wt0, dt0 = shard_tiled_cols(info_t, outer, inner, 0, 2)
    wt1, dt1 = shard_tiled_cols(info_t, outer, inner, 1, 2)
    assert not dt0 and not dt1
    xt = torch.randn(2, k_tiled, dtype=torch.bfloat16, device="cuda")
    ref_t = ggml.mul_mat(packed_t.cuda(), int(QType.Q8_0), xt)
    xt_v = xt.view(2, outer, 2, inner // 2)
    pt0 = ggml.mul_mat(wt0.cuda(), int(QType.Q8_0), xt_v[:, :, 0, :].reshape(2, -1))
    pt1 = ggml.mul_mat(wt1.cuda(), int(QType.Q8_0), xt_v[:, :, 1, :].reshape(2, -1))
    torch.testing.assert_close(pt0 + pt1, ref_t, atol=5e-2, rtol=2e-2)


def test_gguf_ep_moe_parity():
    from types import SimpleNamespace

    from freetoken.layers.quantization.moe.base import ExpertView, MoEConfig
    from freetoken.layers.quantization.moe.gguf import GgmlMoEKernel
    from freetoken.layers.quantization.scheme import gguf_scheme
    from freetoken.moe.offload_cache import OffloadMoeCache

    E, H, I, T, K = 8, 256, 256, 3, 4
    qtype = QType.Q4_0
    rng = np.random.default_rng(99)
    gu_f = rng.normal(0, 0.05, (E, 2 * I, H)).astype(np.float32)
    dn_f = rng.normal(0, 0.05, (E, H, I)).astype(np.float32)
    gu_p = torch.from_numpy(quants.quantize(gu_f, qtype)).cuda()
    dn_p = torch.from_numpy(quants.quantize(dn_f, qtype)).cuda()

    scheme = gguf_scheme((int(qtype), int(qtype), int(qtype)))
    kernel = GgmlMoEKernel()
    cfg1 = MoEConfig(num_experts=E, hidden=H, intermediate=I, top_k=K, tp_rank=0, tp_size=1, scheme=scheme)
    cfg2_0 = MoEConfig(num_experts=E, hidden=H, intermediate=I, top_k=K, tp_rank=0, tp_size=2, scheme=scheme, expert_parallel=True)
    cfg2_1 = MoEConfig(num_experts=E, hidden=H, intermediate=I, top_k=K, tp_rank=1, tp_size=2, scheme=scheme, expert_parallel=True)

    l1 = SimpleNamespace(activation="silu", alpha=1.0, limit=None, has_bias=False,
                         apply_router_weight_on_input=False, expert_parallel=False, quant_method=SimpleNamespace(cfg=cfg1))
    l2_0 = SimpleNamespace(activation="silu", alpha=1.0, limit=None, has_bias=False,
                           apply_router_weight_on_input=False, expert_parallel=True, quant_method=SimpleNamespace(cfg=cfg2_0))
    l2_1 = SimpleNamespace(activation="silu", alpha=1.0, limit=None, has_bias=False,
                           apply_router_weight_on_input=False, expert_parallel=True, quant_method=SimpleNamespace(cfg=cfg2_1))

    x = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") / 4
    ids = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7], [0, 1, 2, 3]], dtype=torch.int32, device="cuda")
    w = torch.full((T, K), 1.0 / K, dtype=torch.float32, device="cuda")

    ref = kernel.apply(l1, x, w, ids, ExpertView({"gate_up": gu_p, "down": dn_p}), is_prefill=False)

    ids0 = torch.where(ids < 4, ids, -1)
    ids1 = torch.where(ids >= 4, ids - 4, -1)
    y0 = kernel.apply(l2_0, x, w, ids0, ExpertView({"gate_up": gu_p[:4], "down": dn_p[:4]}), is_prefill=False)
    y1 = kernel.apply(l2_1, x, w, ids1, ExpertView({"gate_up": gu_p[4:], "down": dn_p[4:]}), is_prefill=False)
    torch.testing.assert_close(y0 + y1, ref, atol=2e-2, rtol=2e-2)

    # Also test OffloadMoeCache with expert_parallel=True and -1 queries in ensure_experts
    cache = OffloadMoeCache(
        num_layers=1, num_experts=4, cache_size=8, device=torch.device("cuda"),
        prefill_overlap=True, quant_format="gguf", layout=kernel.layout(cfg2_0),
        expert_parallel=True,
    )
    cache.set_bank_sources({
        "gate_up": [gu_p[:4].cpu().pin_memory()],
        "down": [dn_p[:4].cpu().pin_memory()],
    })
    q_ids = ids0.clone()
    cache.ensure_experts(0, q_ids)
    cache.copy_missing()
    assert (q_ids[ids0 < 0] == -1).all()
    assert (q_ids[ids0 >= 0] >= 0).all()
    y0_cache = kernel.apply(l2_0, x, w, q_ids, ExpertView({"gate_up": cache.bank_caches["gate_up"], "down": cache.bank_caches["down"]}), is_prefill=False)
    torch.testing.assert_close(y0_cache, y0, atol=1e-3, rtol=1e-3)


def test_q8_0_direct_gemv_and_hc_up_gate_mix():
    from freetoken.layers.quantization.ggml_types import row_bytes

    rng = np.random.default_rng(42)
    # Cover direct Q8_0 x bf16 GEMV branches across decode (M=1) and MTP verify (M=2..8):
    # skinny (n<=512, k>=2048), small (n<=512, k<2048), wide (n>512).
    cases = [
        (m, n, k)
        for m in (1, 2, 3, 4)
        for n, k in [(160, 2560), (64, 512), (640, 512)]
    ] + [(8, 160, 2560)]
    for m, n, k in cases:
        wf = rng.normal(0, 0.1, (n, k)).astype(np.float32)
        wp = torch.from_numpy(quants.quantize(wf, QType.Q8_0)).view(n, row_bytes(int(QType.Q8_0), k)).cuda()
        w_ref = torch.from_numpy(quants.dequantize(wp.cpu().numpy(), QType.Q8_0)).cuda()
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        actual = ggml.mul_mat(wp, int(QType.Q8_0), x)
        expected = F.linear(x.float(), w_ref).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    # Fused hc_up_gate_mix_q8_0 across M=1..4 (including strided lora slices), hc_count=4 fast path,
    # general hc_count=2 path, and output slice [h_lo, h_lo+h_len).
    for m in (1, 2, 3, 4):
        for hc_count, h_total, k, h_lo, h_len in [(4, 512, 160, 0, 512), (4, 512, 320, 128, 256), (2, 256, 160, 0, 256)]:
            wf = rng.normal(0, 0.1, (hc_count * h_total, k)).astype(np.float32)
            wp = torch.from_numpy(quants.quantize(wf, QType.Q8_0)).view(hc_count * h_total, row_bytes(int(QType.Q8_0), k)).cuda()
            w_ref = torch.from_numpy(quants.dequantize(wp.cpu().numpy(), QType.Q8_0)).cuda()
            # Strided lora slice mirrors down[:, :lowrank] of input_mix_weight_down_block_inject.
            lora = torch.randn(m, k + 16, dtype=torch.bfloat16, device="cuda")[:, :k]
            rn = torch.randn(m, hc_count * h_total, dtype=torch.bfloat16, device="cuda")
            out_buf = torch.empty(m, h_len, dtype=torch.bfloat16, device="cuda") if h_len != h_total else None
            actual = ggml.hc_up_gate_mix_q8_0(lora, wp, rn, hc_count, h_lo=h_lo, out=out_buf)
            act_lora = F.silu(lora.float() / hc_count)
            gates = F.linear(act_lora, w_ref).view(m, hc_count, h_total)
            ref = (torch.sigmoid(gates) * rn.float().view(m, hc_count, h_total)).mean(dim=1)[:, h_lo : h_lo + h_len].to(torch.bfloat16)
            torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)



