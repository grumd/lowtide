from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import torch
from flashlib.kernels.slot_cache import N_STATS, Stat

# Fuse the per-bank expert copies into a single multi-bank launch (one per copy_missing
# instead of one per bank). Set FREETOKEN_FUSED_COPY=0 to force the legacy per-bank path
# (kept for A/B profiling). Falls back to per-bank automatically if a bank's row bytes or
# base address are not 16-byte aligned.
_FUSED_COPY = os.getenv("FREETOKEN_FUSED_COPY", "1").strip().lower() not in {"0", "false", "no", "off"}

# cudaMemcpyBatchAsync silently degrades to a SYNCHRONOUS copy when a batch mixes
# large entries with sub-~256KB entries on registered host memory (H100 + CUDA 13.0,
# empirically bisected: a single 5-22KB entry beside one large entry blocks the
# calling thread for the full transfer; >=253KB entries never do). A synchronous
# call still moves bytes at full PCIe rate but stalls the host, which un-hides the
# GEMM under the copy in transition-zone workloads (gpt-oss 2048tok: -22% e2e).
# Banks whose rows are smaller than this ship as ONE whole-layer entry (their
# whole layer is tiny) and are excluded from the hit gather, so every per-run
# entry the batch sees is >= this size.
_SMALL_BANK_FEAT_BYTES = 256 * 1024

from freetoken.kernel.fast_index_copy import default_blocks_per_bank
from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.moe.offload_kernels import HybridRoutes

logger = init_logger(__name__)

# quant_format -> bank names, in registration order: the single place a format's bank
# layout is declared. The cache machinery (copy_missing, the prefill double buffers,
# bank_views) iterates banks in this order, the layers' kernel dispatch unpacks views
# in this order, and set_bank_sources validates against it.
_BANK_SCHEMAS: dict[str, tuple[str, ...]] = {
    # dense bf16 expert weights
    "bf16": ("gate_up", "down"),
    # DeepSeek-V3-style 128x128 block-fp8 experts (Qwen3.5-FP8): fp8-e4m3 weights +
    # bf16 per-block weight_scale_inv. gate_up [L*E, 2I, H] fp8 + gate_up_scale
    # [L*E, 2I//128, H//128] bf16; down [L*E, H, I] fp8 + down_scale [L*E, H//128, I//128].
    # Half the host/cache footprint of bf16; the grouped GEMM (kernel/triton/fp8_blockscale_moe)
    # reads the routed fp8 rows directly and dequantizes in the K-loop (no bf16 materialization).
    "fp8_block": ("gate_up", "gate_up_scale", "down", "down_scale"),
    # GGUF experts in their own ggml type per layer: gate_up [L*E, 2I, row_bytes] (gate rows, then up rows), down [L*E, H, row_bytes]; a whole-layer float layer loads and runs bf16
    "gguf": ("gate_up", "down"),
    # GGUF experts whose NVFP4 tensors carry per-expert scales: global [L*E, 4] fp32 (gate, up, down, 1) weight_scale_2
    "gguf_scaled": ("gate_up", "down", "global"),
    # gpt-oss GGUF files: the same layouts plus the per-expert bias rows gate_up_bias [L*E, 2I]
    # and down_bias [L*E, H] bf16, which follow each expert through the slot cache like its weights
    "gguf_bias": ("gate_up", "down", "gate_up_bias", "down_bias"),
    "gguf_scaled_bias": ("gate_up", "down", "global", "gate_up_bias", "down_bias"),
    # native ModelOpt rows for the Triton inline-dequant kernels: packed e2m1 codes +
    # fp8-e4m3 per-16 block scales + per-output-row fp32 globals (w1/w3 carry distinct
    # globals, and folding them into the e4m3 block scales would underflow)
    "nvfp4": (
        "gate_up_packed",
        "gate_up_scale",
        "gate_up_global",
        "down_packed",
        "down_scale",
        "down_global",
    ),
    # pre-tiled layouts for the borrowed kernels; the globals are folded into the
    # block scales at repack time and collapse to [L*E] GPU-resident alpha vectors
    # (set_alphas), so they are not banks
    "nvfp4_marlin": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    "nvfp4_b12x": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # AutoRound / AutoGPTQ WNA16 (weight-only INT4): packed qweight + packed qzeros +
    # fp16 group-128 scales, one trio per projection. Read by the Triton inline-dequant
    # WNA16 MoE kernel (`kernel/triton/wna16_fused_moe.py`).
    "w4a16": (
        "gate_up",
        "gate_up_zero",
        "gate_up_scale",
        "down",
        "down_zero",
        "down_scale",
    ),
    # gpt-oss mxfp4, transposed split-K layout (N innermost): per-expert blocks_t
    # [K//2, N] (uint8), scales_t [K//32, N] (uint8 e8m0), bias [N]. No folded alphas
    # (scales are a bank); split-K GEMV decode + transposed _t grouped prefill.
    "mxfp4_triton": (
        "gate_up_blocks",
        "gate_up_scales",
        "gate_up_bias",
        "down_blocks",
        "down_scales",
        "down_bias",
    ),
    # DeepSeek-V4 FP4: packed e2m1 codes + e8m0 per-32 block scales, no global scale
    # (4 banks). Read by DeepSeek-V4's own DS-FP4 grouped GEMV kernels via pool_bank_views().
    "ds_fp4": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
}

# lives in kernel/aot_models.py: the AOT row table shares it and must stay importable in the torch-only kernel-cache build env, which cannot import freetoken.moe
from freetoken.kernel.aot_models import fp8_block_scale_pad


# bytes per (expert, layer) as f(hidden, moe_intermediate), from the bank shapes above; keep in sync with _BANK_SCHEMAS
# keyed by the config-time format tag (expert_quant / moe_weight_format), not quant_format: "mxfp4" sizes the mxfp4_triton banks, "nvfp4" also covers its repacked variants
_BANK_BYTES_PER_EXPERT = {
    "bf16": lambda H, I: 3 * I * H * 2,
    "fp8_block": lambda H, I: 3 * I * H + (
        (2 * I // 128) * fp8_block_scale_pad(2 * I // 128, H // 128)
        + (H // 128) * fp8_block_scale_pad(H // 128, I // 128)
    ) * 2,
    "nvfp4": lambda H, I: 2 * I * (H // 2 + H // 16 + 4) + H * (I // 2 + I // 16 + 4),
    "mxfp4": lambda H, I: 2 * I * (H // 2 + H // 32 + 2) + H * (I // 2 + I // 32 + 2),
    "ds_fp4": lambda H, I: 2 * I * (H // 2 + H // 32) + H * (I // 2 + I // 32),
    # WNA16: gate_up [H//8, 2I] int32 + zero [H//128, 2I//8] int32 + scale fp16,
    # down [I//8, H] int32 + zero [I//128, H//8] int32 + scale fp16
    "w4a16": lambda H, I: (
        (H // 8) * (2 * I) * 4
        + (H // 128) * (2 * I // 8) * 4
        + (H // 128) * (2 * I) * 2
        + (I // 8) * H * 4
        + (I // 128) * (H // 8) * 4
        + (I // 128) * H * 2
    ),
}

# vLLM's marlin grouped-GEMM hands the full [cache_size] slot cache as its expert
# dimension; moe_align_block_size requires round_up(experts, 32) < 1024, i.e. <= 992.
MARLIN_MAX_CACHE_SIZE = 992

# Usage stamp of an inactive (elastic, unbacked) slot. Above any real step (one per ensure call)
# so the argmin victim scans never pick it, below the INT64_MAX they use for claimed and padding
# lanes, and small enough that lru_ensure's packed (usage << slot_bits) | slot key cannot overflow.
FENCE_USAGE = 1 << 45

# Usage stamp of an expert a prefill chunk fetched (see ``demote_fetched``): above an empty slot's
# 0, below every decode stamp, so prefill fetches are the next victims after the empty slots.
PREFILL_USAGE = 1

# Usage stamp of the experts the host-cell cache is seeded with (``seed_vram_only``): the next
# victims after the prefill fetches, yet not taken for one.
SEEDED_USAGE = 2

# grid of the cache -> prefill-buffer hit gather: 64 blocks per bank against the PCIe-tuned
# default of 2, HBM D2D needs the wider grid (~22 GB/s per 1024-thread block on H100)
_HIT_GATHER_BLOCKS = 64

# Host cells: idle points in a row a cached expert has to reach in its slot, used since the one
# before each time, before it gives its host copy up. The others are the likely victims (LRU
# evicts what is not used), and evicting an expert that has a host copy is free. One is enough:
# against three it writes back twice as many experts per request (930 against 500) for 0.8% of
# generation speed and holds 2-4 GiB less host RAM (Qwen3.8-Flash-Next, 2x3080 20 GB).
SETTLED_AFTER = 1
# Backing and pinning a host cell again (about 0.3 ms for a 2.6 MiB expert) costs what this many
# write-backs add to the fetches they ride along with (45-100 us each, measured per request on
# PCIe 4.0 x8).
SWAPS_PER_PIN = 4


def placeholder_bank(num_experts: int) -> torch.Tensor:
    """The source of a bank whose role a layer's expert kernel does not read (experts of several formats): zero bytes per row."""
    return torch.empty((num_experts, 0), dtype=torch.uint8)


def bank_layouts(sources: dict[str, list[torch.Tensor]], layer_tags: list | None = None) -> list[tuple]:
    """Each layer's layout key: its quant tag and every bank's (dtype, row shape). A slot pool holds layers of one key."""
    num_layers = len(next(iter(sources.values())))
    tags = layer_tags if layer_tags is not None else [None] * num_layers
    assert len(tags) == num_layers, (len(tags), num_layers)
    return [(tags[l], tuple((t[l].dtype, tuple(t[l].shape[1:])) for t in sources.values())) for l in range(num_layers)]


@dataclass
class _PoolHostCells:
    """Per-slot-pool host-cell state for ``--moe-vram-only``."""

    pool_id: int
    layers: list[int]
    local_layer: dict[int, int]
    total: int
    vram_only_first: int
    vram_only_end: int
    host_pools: dict
    _cell_bytes: int
    host_row: torch.Tensor
    cell_free: torch.Tensor
    vram_only_owner: torch.Tensor
    vram_only_span: torch.Tensor
    spare_cells: torch.Tensor
    xfer_counts: torch.Tensor
    pool_ptrs: torch.Tensor
    pool_ptrs_host: list[int]
    host_strides: torch.Tensor
    host_strides_host: list[int]
    _cell_out: object
    _trough: int
    _troughs: deque
    slot_age: torch.Tensor
    _ids_at_idle: torch.Tensor
    _step_at_idle: int
    _spared: deque
    _spare_target: int
    _counts_at_idle: list[int]
    _idle_pending: bool


@dataclass
class OffloadMoeCache:
    num_layers: int
    num_experts: int
    cache_size: int
    device: torch.device
    cache_policy: str = "lru"
    prefill_overlap: bool = False
    # Prefill hit/miss split: experts already resident in the slot cache (slots
    # >= 2 * num_experts) are gathered device-side into the double buffer instead
    # of re-crossing PCIe; only the misses are H2D'd (one CUDA/HIP batch memcpy of
    # coalesced runs). Requires prefill_overlap, cache_size > 2 * num_experts and
    # the fused copy plan; silently falls back to the full-layer copy otherwise.
    prefill_hit_d2d: bool = False
    # "bf16" (default, dense expert weights) or one of the NVFP4 bank layouts:
    # "nvfp4" (native ModelOpt rows, FreeToken Triton kernels), "nvfp4_marlin"
    # (Marlin-tiled, vLLM W4A16 GEMM, sm_80-99) or "nvfp4_b12x" (flashinfer SM12x
    # W4A16); or "mxfp4_triton" (gpt-oss transposed split-K GEMV decode + _t grouped
    # prefill). The format names its bank layout (_BANK_SCHEMAS) and which kernels
    # may read the banks; the cache machinery itself is layout-agnostic.
    quant_format: str = "bf16"
    # Decode mode + bank layout; per-layer CPU routing is cpu_layer_ids. "gpu":
    # GPU-tiled banks, all decode on GPU (stream misses over PCIe into the slot
    # cache, GEMM on GPU). "cpu": native (CPU-readable) banks + a CPU executor;
    # decode computes experts on the CPU (the slot cache only backs the prefill
    # double buffer). "hybrid": native banks + a CPU executor + a full slot cache;
    # each layer fetches a capped subset of its misses over PCIe (``hybrid_max_fetch``
    # / ``hybrid_fetch_fraction`` below; the GPU computes those plus the hits) and the
    # CPU absorbs the overflow misses, then the partials merge. The CPU executor is
    # attached (set_cpu_executor) for cpu/hybrid, set whenever >=1 layer decodes on the CPU.
    decode_target: str = "gpu"
    # MTP-verify CPU experts (--moe-verify-cpu): when True, a verify forward
    # (ctx.batch.mtp_verify) computes its routed experts on the CPU executor from the
    # RAM-resident host banks, while normal decode/prefill keep the target's path. The
    # CPU executor is then attached even though decode_target stays "gpu".
    verify_cpu: bool = False
    # hybrid only: max experts fetched over PCIe per (layer, decode step); the rest
    # of that step's misses are computed on the CPU. 0 -> never fetch (CPU does every
    # miss, the GPU cache stays cold); large -> behaves like pure offload.
    hybrid_max_fetch: int = 1
    # hybrid only, one per MoE layer: when > 0, replaces the fixed cap with a per-step fraction -- fetch
    # ~fraction * misses experts over PCIe (rounded to whichever integer balances the
    # overlap best), the CPU computes the rest. The engine sets it to the benched
    # pcie_bw / cpu_bw ratio so the PCIe fetch and the CPU overflow GEMV take equal
    # time (perfect overlap): fetched : cpu = pcie : cpu - pcie.
    hybrid_fetch_fraction: list[float] | None = None
    # bank layout from the expert kernel (a BankSpec per role); when given it replaces the _BANK_SCHEMAS lookup and the slot cap comes from max_slots
    layout: dict | None = None
    max_slots: int | None = None
    # Hybrid routed prefill (W4A16 / NVFP4, --moe-prefill-fetch < 1): the CPU executor that
    # computes the misses a prefill chunk does not fetch, and the share of misses fetched
    # over PCIe instead (see OffloadMoELayer._prefill_cpu_hybrid).
    cpu_prefill: object | None = None
    cpu_prefill_fetch: float = 0.35
    # prefill chunks up to this many tokens take the routed fetch (--moe-routed-prefill-tokens;
    # engine/autotune.py moves it at runtime when the flag is unset)
    routed_prefill_tokens: int = 0
    # Decode with CPU help (--moe-decode-fetch < 1, GPU decode target): the CpuMoeExecutor that
    # computes the misses a decode step does not fetch (None: plain decode), and the fetched share.
    cpu_decode: object | None = None
    decode_fetch: float = 1.0
    # Whether decode takes the CPU-assisted split while ``cpu_decode`` is built (the share tuner's
    # plain arm turns it off; the decode graphs are captured both ways, see ``decode_variants``).
    cpu_decode_on: bool = True
    decode_fetch_tuned: bool = False
    verify_cpu_on: bool = True  # the CPU split for verify windows (n-gram, MTP)
    decode_trial: bool = False  # the tuner is trying a setting on decode steps / verify windows
    verify_trial: bool = False
    # Elastic VRAM: ``bank_alloc(name, shape, dtype)`` returns each bank's slot
    # cache (a CUDA-VMM tensor sized for cache_size with only the active prefix backed), and
    # slots >= ``active_slots`` are fenced off. None keeps plain torch.empty banks, all active.
    bank_alloc: object | None = None
    active_slots: int | list[int] | None = None
    # Per-layer kernel layouts for experts of several formats (replaces ``layout``). The banks are the union of their roles;
    # a layer whose kernel reads no such role carries a zero-byte [num_experts, 0] uint8 placeholder (see placeholder_bank).
    layer_layouts: list[dict] | None = None
    # Each layer belongs to one pool: a contiguous slot range with its own LRU scope; pool p owns slots [sum(pool_sizes[:p]), +pool_sizes[p]). Slot ids in slot_for_id are local to the pool. None = one pool for all layers.
    pool_of_layer: list[int] | None = None
    pool_sizes: list[int] | None = None
    expert_parallel: bool = False

    def __post_init__(self) -> None:
        policy_ids = {"lru": 0}
        assert self.cache_policy in policy_ids
        assert self.decode_target in ("gpu", "cpu", "hybrid"), self.decode_target
        if self.layer_layouts is not None:
            assert self.layout is None, "pass layout or layer_layouts, not both"
            assert len(self.layer_layouts) == self.num_layers, (len(self.layer_layouts), self.num_layers)
            if any(spec.resident for layout in self.layer_layouts for spec in layout.values()):
                raise ValueError("experts of several formats cannot use a kernel with GPU-resident alphas (marlin, b12x)")
        elif self.layout is None:
            assert self.quant_format in _BANK_SCHEMAS, f"unknown quant_format {self.quant_format!r}"
        if self.pool_sizes is None:
            self.pool_of_layer = [0] * self.num_layers
            self.pool_sizes = [self.cache_size]
        self.pool_of_layer = list(self.pool_of_layer)
        self.pool_sizes = list(self.pool_sizes)
        assert len(self.pool_of_layer) == self.num_layers, (len(self.pool_of_layer), self.num_layers)
        assert sorted(set(self.pool_of_layer)) == list(range(len(self.pool_sizes))), self.pool_of_layer
        assert sum(self.pool_sizes) == self.cache_size and min(self.pool_sizes) > 0, (self.pool_sizes, self.cache_size)
        # Attached by the engine for decode_target == "cpu" (CpuMoeExecutor); None
        # for the GPU decode path.
        self.cpu_executor = None
        # MoE layer ids whose decode runs on the CPU executor; the rest use the GPU
        # offload/PCIe path. Set by the engine after construction (empty = all-GPU,
        # all layers = the plain --moe-strategy cpu case).
        self.cpu_layer_ids: frozenset = frozenset()
        # hybrid: locked (unpinned) layers that keep slots of their own pools and fetch part of their misses through locked_fetch's pinned staging
        self.locked_hybrid: frozenset = frozenset()
        self.locked_fetch = None  # moe.locked_fetch.LockedLayerFetch, set by the engine with locked_hybrid
        # Bank row layouts, set by set_bank_sources: layouts[g][k] is (dtype, row shape) of bank k (layouts of two quant tags may be equal), layer_layout[l] is layer l's g.
        # With one (dtype, row shape) per bank a bank cache is typed [cache_size, *row]; with several, or with pads, it is a byte segment each pool views with its own layout.
        self.layouts: list[tuple[tuple[torch.dtype, tuple[int, ...]], ...]] = []
        self.layer_layout: list[int] = [0] * self.num_layers
        # _pad_bytes[g][k]: zeroed bytes after the last row of every pool and staging buffer of layout g in bank k, for kernels that read past it (16-aligned)
        self._pad_bytes: list[list[int]] = []
        self._raw_banks = False
        # num_experts floor + nvfp4_marlin slot cap, shared with the runtime-rebuild path.
        self.validate_rebuild(self.cache_size, self.pool_sizes)
        assert not self.prefill_overlap or self.cache_size >= 2 * self.num_experts, (
            "Prefill overlap borrows two full expert-layer buffers from the unified MoE "
            "cache, so cache_size must be at least 2 * num_experts "
            "(raise moe_cache_size or disable moe_prefill_overlap)"
        )
        self.cache_policy_id = policy_ids[self.cache_policy]
        self.slot_for_id = torch.full(
            (self.num_layers, self.num_experts),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Reverse map, in the flat id space flashlib's slot_cache works in:
        # id == layer_id * num_experts + expert, so one array replaces the (layer,
        # expert) pair and evicting a slot needs no decode.
        self.id_of_slot = torch.full(
            (self.cache_size,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.usage = torch.zeros((self.cache_size,), dtype=torch.int64, device=self.device)
        self._per_pool_banks = False
        self._per_pool_tensors: list[tuple[torch.Tensor, ...]] = []
        self._stage_banks: list[torch.Tensor] = []
        init_active = self.active_slots
        if init_active is None:
            self.pool_active_slots = list(self.pool_sizes)
        elif isinstance(init_active, int):
            assert len(self.pool_sizes) == 1, "multi-pool cache needs per-pool active_slots"
            self.pool_active_slots = [init_active]
        else:
            self.pool_active_slots = list(init_active)
            assert len(self.pool_active_slots) == len(self.pool_sizes)
        for p, (act_p, cap_p) in enumerate(zip(self.pool_active_slots, self.pool_sizes)):
            assert 0 < act_p <= cap_p, f"pool {p} active_slots {act_p} outside (0, {cap_p}]"
        self.active_slots = sum(self.pool_active_slots)
        self.step = torch.zeros((), dtype=torch.int64, device=self.device)
        self.active_mask = torch.zeros((self.num_experts,), dtype=torch.int32, device=self.device)
        # lru_ensure validates these against plan = min(batch * top_k, cache_size), so num_experts elements would under-size them
        plan_slots = max(self.num_experts, self.cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: full missing count BEFORE the per-step fetch cap (num_indices holds
        # the capped count that copy_missing actually fetches). The difference is what the
        # CPU computes this step. Written by the hybrid ensure kernel.
        self.num_missing_full = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: per-(layer, expert) last-active decode step (LRU on the expert), -1
        # if never active. The hybrid ensure kernel reads it to pick which capped misses to
        # fetch (most-recently active first) and bumps it for every active expert.
        self.expert_recency = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int64, device=self.device
        )
        # CPU-assisted decode: per-layer fetch credit (Q16 experts) and, with collect_stats,
        # per-layer [steps, active, missing, fetched] counters
        self.fetch_credit = torch.zeros((self.num_layers,), dtype=torch.int64, device=self.device)
        # the fetched share in Q16, read by the split kernel so a captured graph follows changes
        self.decode_fetch_q16 = torch.full((1,), 1 << 16, dtype=torch.int64, device=self.device)
        self.verify_fetch_q16 = torch.full((1,), 1 << 16, dtype=torch.int64, device=self.device)  # verify windows
        # routed prefill chunks: [routes, experts, routes and count of the least-routed experts] (autotune)
        self.route_counts = [0, 0, 0, 0]
        self.split_stats = torch.zeros((self.num_layers, 4), dtype=torch.int64, device=self.device)
        # Host source banks (one [num_experts, ...] tensor per layer, so layers can
        # carry independent host attributes -- see layer_residency) and their GPU
        # slot caches, keyed by the format's bank schema (attached by
        # set_bank_sources). The GPU slot cache stays one unified pool per bank.
        if self.layer_layouts is not None:
            self.bank_schema = tuple(dict.fromkeys(
                role for layout in self.layer_layouts for role, spec in layout.items() if not spec.resident
            ))
        elif self.layout is not None:
            self.bank_schema = tuple(role for role, spec in self.layout.items() if not spec.resident)
        else:
            self.bank_schema = _BANK_SCHEMAS[self.quant_format]
        self.bank_sources: dict[str, list[torch.Tensor]] = {}
        self.bank_caches: dict[str, torch.Tensor] = {}
        # per-layer host residency: the GPU movement paths require "pinned"; LOCKED/PAGEABLE layers decode on the CPU executor (locked_hybrid ones also from their slots) and prefill via copy_missing's pageable branch
        # _unpinned_layers is the derived id set the hot paths test against
        self.layer_residency: list[str] = []
        self._unpinned_layers: frozenset = frozenset()
        # marlin/b12x per-expert global scales ([L*E], GPU resident, see set_alphas).
        self.gate_up_alpha: torch.Tensor | None = None
        self.down_alpha: torch.Tensor | None = None
        # Opt-in decode miss-rate instrumentation. Accumulated on-device (no per-step host
        # sync); read via ``decode_miss_stats``. Graph-safe: the ``+=`` is captured into the
        # decode graph and re-executes with each replay's REAL routing (record_decode_stats
        # must be enabled before capture — see engine graph setup). The only graph artifact
        # is a one-off warm-up increment at capture time (<0.1% over a session).
        self.collect_stats = False
        # [num_layers, N_STATS] -- ensure_experts passes lru_stats[layer_id] straight to
        # the kernel, which accumulates in the same launch. The stat_* tensors below are
        # the hybrid path's: views of one buffer its kernel accumulates into the same way.
        self.lru_stats = torch.zeros(
            (self.num_layers, N_STATS), dtype=torch.int64, device=self.device
        )
        # (missing, fetched, active, calls), then the same per layer
        stat_buf = torch.zeros(4 * (self.num_layers + 1), dtype=torch.int64, device=self.device)
        self.hybrid_stats = (stat_buf[:4], stat_buf[4:])
        # hybrid only: stat_fetched counts the experts actually fetched over PCIe (<= stat_missing).
        # The CPU computes stat_missing - stat_fetched of them.
        self.stat_missing, self.stat_fetched, self.stat_active, self.stat_calls = stat_buf[:4].unbind()
        # Per-layer counterparts of the scalars above (indexed by MoE-layer id). Same
        # device-side accumulation (graph-safe: layer_id is a static index per graph node),
        # so one req's per-layer miss rate is readable via decode_miss_stats_per_layer().
        per_layer = stat_buf[4:].view(self.num_layers, 4)
        self.stat_missing_layer, self.stat_fetched_layer = per_layer[:, 0], per_layer[:, 1]
        self.stat_active_layer, self.stat_steps_layer = per_layer[:, 2], per_layer[:, 3]
        # Opt-in decode routing histogram (per layer, per expert) for cache-skew
        # analysis. Accumulated in ``ensure_experts`` from the raw expert ids before the
        # kernel rewrites them to slots. Only accurate with CUDA graphs disabled (the
        # captured graph would not re-run this host-side scatter on replay).
        self.collect_decode_freq = False
        self.decode_freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int64, device=self.device
        )
        # (per-layer sources, cache) per bank, in schema order. Every piece of cache
        # machinery that moves bank bytes (copy_missing, the prefill double buffers,
        # the pool and staging views) iterates this list, so the slot cache is bank-count agnostic.
        self.banks: list[tuple[list[torch.Tensor], torch.Tensor]] = []
        # Fused multi-bank copy descriptor (built by set_bank_sources/_build_copy_plan).
        # Source pointers are per layer (_copy_src_ptrs[layer_id] -> [num_banks] device
        # tensor); dst pointers are per pool and row bytes per layout.
        self._copy_fused_ok = False
        self._copy_blocks_per_bank = 8
        self._copy_dst_ptrs: torch.Tensor | None = None
        self._copy_dst_ptrs_pool: list[torch.Tensor] | None = None
        self._copy_src_ptrs: list[torch.Tensor] | None = None
        self._copy_feat_bytes: list[torch.Tensor] | None = None
        # The layer whose misses ensure_experts/materialize_layer staged last; consumed
        # by copy_missing to pick the per-layer source (part of the same pending-copy
        # state as evict_slots/src_indices/num_indices).
        # _pending_whole_layer records WHICH staged it: the pageable branch is only sound after materialize_layer
        self._pending_src_layer: int | None = None
        self._pending_whole_layer = False
        self._pending_planned = False  # host cells: the ensure launch already planned the exchange
        self._pending_fetch_cap: int | None = None  # the last hybrid ensure's cap on its fetch count
        # The two prefill staging buffers are the first 2 * _stage_bytes[k] bytes of every bank, on top of the first pools.
        # _stage_views[g][b] are buffer b's per-bank [num_experts, ...] views for layout g; _inval[b] are the global slots it overwrites.
        self._stage_bytes: list[int] = []
        self._stage_views: list[list[tuple[torch.Tensor, ...] | None]] = []
        # _stage_tails[g][b]: the pad after buffer b's rows in layout g
        self._stage_tails: list[list[list[torch.Tensor]]] = []
        self._inval: list[slice | torch.Tensor] = []
        self.prefill_copy_stream: torch.cuda.Stream | None = None
        self.prefill_begin_event: torch.cuda.Event | None = None
        self.prefill_ready_events: list[torch.cuda.Event] = []
        self.prefill_release_events: list[torch.cuda.Event] = []
        self._prefill_buffer_layer: list[int | None] = [None, None]
        self._prefill_buffer_released: list[bool] = [True, True]
        self._prefill_buffer_has_release_event: list[bool] = [False, False]
        # hit-D2D split state: pinned begin-of-chunk snapshot of slot_for_id (the
        # classification input; frozen for the chunk -- no decode runs inside one,
        # and buffer invalidation only clears slots under the staging buffers, which classify as
        # miss regardless), the lazily resolved batch-memcpy entry point (False =
        # unavailable), and row counters for cache reports.
        self._prefill_slot_snapshot: torch.Tensor | None = None
        self._prefill_snapshot_np = None
        self._prefill_hit_d2d_active = False
        self._hit_d2d_fallback_logged = False
        self._batch_memcpy = None
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        # --moe-vram-only (use_host_cells): the experts in slots [vram_only_first, vram_only_end)
        # have no host copy (vram_only_owner, by slot, -1 = none); every other expert has one
        # cell of the host pools, host_row[id]. vram_only_span is that slot range and cell_free
        # the vacated cells, both in device memory, where the captured graphs read and write them.
        self.vram_only_first = 2 * self.num_experts
        self.vram_only_end = self.vram_only_first
        self.vram_only_owner: torch.Tensor | None = None
        self.vram_only_span: torch.Tensor | None = None
        self.host_row: torch.Tensor | None = None
        self.cell_free: torch.Tensor | None = None
        self.host_pools: dict = {}
        self.xfer_rows: torch.Tensor | None = None
        self.xfer_write_back: torch.Tensor | None = None
        self._pool_ptrs: torch.Tensor | None = None
        self._pool_host_cells: list[_PoolHostCells] = []
        self._slice_pools()
        self._apply_fence()

    def _host_cells(self, layer_id: int) -> "_PoolHostCells":
        return self._pool_host_cells[self.pool_of_layer[layer_id]]

    def _elastic_vram(self):
        return getattr(self, "_elastic", None) or getattr(self.bank_alloc, "__self__", None)

    def _pool_layout(self, pool: int) -> int:
        return self.layer_layout[self.pool_of_layer.index(pool)]

    def _bank_rows(self, k: int, layout: int, offset: int, nrows: int) -> torch.Tensor:
        """``nrows`` rows of bank ``k`` in ``layout``, starting ``offset`` bytes into the bank cache."""
        cache = self._stage_banks[k] if self._per_pool_banks else self.banks[k][1]
        row = self._row_bytes[layout][k]
        if not self._raw_banks:
            first = offset // row
            return cache if first == 0 and nrows == cache.shape[0] else cache[first : first + nrows]
        dtype, shape = self.layouts[layout][k]
        return cache[offset : offset + nrows * row].view(dtype).view(nrows, *shape)

    def _bank_bytes(self, k: int, pool_sizes: list[int]) -> int:
        """Bytes of raw bank ``k``: each pool's slots and pad, plus the largest pad, so two staging buffers fit wherever two layers of slots do."""
        layouts = [self._pool_layout(p) for p in range(len(pool_sizes))]
        slots = sum(s * self._row_bytes[g][k] + self._pad_bytes[g][k] for g, s in zip(layouts, pool_sizes))
        return slots + max(pads[k] for pads in self._pad_bytes)

    def _stage_fits(self, buffers: int) -> bool:
        if self._per_pool_banks:
            return len(self._stage_banks) == len(self.banks) and all(
                s.numel() * s.element_size() >= buffers * sb for s, sb in zip(self._stage_banks, self._stage_bytes)
            )
        return all(c.numel() * c.element_size() >= buffers * s for (_, c), s in zip(self.banks, self._stage_bytes))

    def _slice_pools(self) -> None:
        E = self.num_experts
        bases = [0]
        for size in self.pool_sizes[:-1]:
            bases.append(bases[-1] + size)
        self.pool_bases = bases
        spans = list(zip(bases, self.pool_sizes))

        def cut(t: torch.Tensor, b: int, s: int) -> torch.Tensor:
            return t if s == t.shape[0] else t[b : b + s]

        self._pool_id_of_slot = [cut(self.id_of_slot, b, s) for b, s in spans]
        self._pool_usage = [cut(self.usage, b, s) for b, s in spans]
        # rows[k][p]: bytes of one slot of pool p in bank k; before the banks exist, one unit per slot with a stage of E
        if self.banks:
            rows = [[self._row_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            pads = [[self._pad_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            stage = self._stage_bytes
        else:
            rows, pads, stage = [[1] * len(spans)], [[0] * len(spans)], [E]
        if self._per_pool_banks:
            self._pool_offsets = [[0] * len(spans) for _ in self.banks]
            self._pool_stable_from = [0] * len(spans)
            self._inval = [slice(0, 0), slice(0, 0)]
            self._stage_dirty = [False, False]
            self._pool_bank_views = list(self._per_pool_tensors)
        else:
            offsets = []
            for row, pad in zip(rows, pads):
                offsets.append([0])
                for s, r, d in zip(self.pool_sizes[:-1], row, pad):
                    offsets[-1].append(offsets[-1][-1] + s * r + d)
            self._pool_offsets = offsets
            # local slots below this index overlap the prefill staging area in some bank; a pool's zero-byte rows (a role its kernel does not read) overlap nothing
            self._pool_stable_from = [
                max((min(max(-(-(2 * stage[k] - offsets[k][p]) // rows[k][p]), 0), s) for k in range(len(rows)) if rows[k][p]), default=0)
                for p, s in enumerate(self.pool_sizes)
            ]
            self._inval = []
            for b in range(2):
                mask = torch.zeros(self.cache_size, dtype=torch.bool)
                for k in range(len(rows)):
                    lo, hi = b * stage[k], (b + 1) * stage[k]
                    for p, (base, s) in enumerate(spans):
                        if not rows[k][p]:
                            continue
                        first = max((lo - offsets[k][p]) // rows[k][p], 0)
                        end = min(-(-(hi - offsets[k][p]) // rows[k][p]), s)
                        mask[base + first : base + max(first, end)] = True
                idx = mask.nonzero().flatten()
                if idx.numel() == 0 or int(idx[-1] - idx[0]) + 1 == idx.numel():
                    self._inval.append(slice(int(idx[0]), int(idx[-1]) + 1) if idx.numel() else slice(0, 0))
                else:
                    self._inval.append(idx.to(self.device))
            self._stage_dirty = [False, False]
            if not self.banks:
                self._pool_bank_views, self._stage_views, self._stage_tails = [], [], []
                return
            self._pool_bank_views = [
                tuple(self._bank_rows(k, self._pool_layout(p), offsets[k][p], s) for k in range(len(self.banks)))
                for p, s in enumerate(self.pool_sizes)
            ]
        self._stage_views = [
            [
                tuple(self._bank_rows(k, g, b * stage[k], E) for k in range(len(self.banks))) if self._stage_fits(b + 1) else None
                for b in range(2)
            ]
            for g in range(len(self.layouts))
        ]
        stage_bufs = self._stage_banks if self._per_pool_banks else [c for _, c in self.banks]
        self._stage_tails = [
            [[stage_bufs[k][b * stage[k] + E * row[k] :][: pad[k]] for k in range(len(self.banks)) if pad[k] and self._stage_fits(b + 1)] for b in range(2)]
            for row, pad in zip(self._row_bytes, self._pad_bytes)
        ]

    def stage_views(self, layer_id: int, buffer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank ``[num_experts, ...]`` views of prefill staging buffer ``buffer_id`` in ``layer_id``'s layout; row == expert id."""
        views = self._stage_views[self.layer_layout[layer_id]][buffer_id]
        assert views is not None, f"the slot cache is too small for staging buffer {buffer_id}"
        return views

    def pool_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(id_of_slot, usage)`` views of the pool that serves ``layer_id``."""
        p = self.pool_of_layer[layer_id]
        return self._pool_id_of_slot[p], self._pool_usage[p]

    def pool_slots(self, layer_id: int) -> int:
        return self.pool_sizes[self.pool_of_layer[layer_id]]

    def pool_bank_views(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank slot views of the pool that serves ``layer_id``, indexed by its local slot ids."""
        assert self.banks, "set_bank_sources must register the banks first"
        return self._pool_bank_views[self.pool_of_layer[layer_id]]

    def set_bank_sources(
        self,
        sources: dict[str, list[torch.Tensor]],
        layer_residency: list[str] | None = None,
        layer_tags: list | None = None,
        row_tail_bytes: dict[str, list[int]] | None = None,
    ) -> None:
        """Attach the host (CPU pinned) expert source banks and allocate a GPU slot
        cache per bank, following the format's bank schema.

        Every bank is a list of ``num_layers`` tensors, one ``[num_experts, ...]``
        per layer (independent allocations, so each layer can carry its own host
        attributes); each slot cache mirrors the bank's row shape and dtype as one
        unified GPU pool. The row layouts are produced by the weight loaders /
        repackers (see ``_BANK_SCHEMAS`` and :mod:`freetoken.layers.quantization.moe.nvfp4`)
        -- the cache machinery is layout-agnostic and just moves rows.

        ``layer_residency`` labels each layer with a ``HostResidency`` value (default: all pinned).
        Non-pinned (LOCKED/PAGEABLE) layers have no device address: they must be in ``cpu_layer_ids`` (set BEFORE this call) and the copy plan skips their rows. Prefill moves them with ``copy_missing``'s whole-layer pageable branch, so prefill overlap is incompatible with them; ``locked_hybrid`` layers also fetch decode misses through ``locked_fetch``.

        ``layer_tags`` names each layer's quant (see :func:`bank_layouts`); layers of different tags never share a pool.

        ``row_tail_bytes`` gives, per bank and layer, how many bytes past the last row the kernel reads; every pool and staging buffer is then followed by that many zero bytes.
        """
        from freetoken.moe.legacy_format import canonical_role
        from freetoken.moe.host_banks import HostResidency

        # loaders and FTW files may still name the banks the old way (gate_up_packed, ...)
        by_role = {canonical_role(name): per_layer for name, per_layer in sources.items()}
        if set(by_role) != {canonical_role(n) for n in self.bank_schema}:
            raise AssertionError(
                f"banks {sorted(sources)} do not match the {self.quant_format!r} schema {self.bank_schema}"
            )
        sources = {name: by_role[canonical_role(name)] for name in self.bank_schema}
        residency = layer_residency or [HostResidency.PINNED.value] * self.num_layers
        assert len(residency) == self.num_layers, (len(residency), self.num_layers)
        unpinned = frozenset(
            i for i, r in enumerate(residency) if r != HostResidency.PINNED.value
        )
        if unpinned:
            if not unpinned <= self.cpu_layer_ids:
                raise ValueError(
                    f"non-pinned layers {sorted(unpinned - self.cpu_layer_ids)} are not in "
                    f"cpu_layer_ids: a layer without a device address can only decode on "
                    f"the CPU executor (set cache.cpu_layer_ids before set_bank_sources)"
                )
            if self.prefill_overlap:
                raise ValueError(
                    "prefill overlap DMAs from registered banks; it must be disabled "
                    "when any layer is LOCKED/PAGEABLE (the engine does this)"
                )
        self._unpinned_layers = unpinned
        self.layer_residency = list(residency)
        for name in self.bank_schema:
            per_layer = sources[name]
            assert len(per_layer) == self.num_layers, (name, len(per_layer))
            for layer_id, source in enumerate(per_layer):
                assert source.ndim <= 1 or source[0].is_contiguous(), f"bank {name!r} layer {layer_id} rows must be contiguous"
                assert source.size(0) == self.num_experts, (name, layer_id, source.shape)
                spec = self.layout[name] if self.layout is not None else None
                if self.layer_layouts is not None:
                    spec = self.layer_layouts[layer_id].get(name)
                    if spec is None and source.numel() != 0:
                        raise ValueError(f"layer {layer_id}'s expert kernel reads no {name!r} bank, so it takes a zero-byte placeholder")
                if spec is not None:
                    if tuple(source.shape[1:]) != tuple(spec.shape) or source.dtype != spec.dtype:
                        raise ValueError(
                            f"bank {name!r} rows are {tuple(source.shape[1:])} {source.dtype} but the expert kernel's layout "
                            f"wants {tuple(spec.shape)} {spec.dtype}; the banks were packed for another kernel"
                        )
            self.bank_sources[name] = list(per_layer)
        keys = bank_layouts(sources, layer_tags)
        unique = list(dict.fromkeys(keys))
        self.layouts = [banks for _, banks in unique]
        self.layer_layout = [unique.index(key) for key in keys]
        for p in range(len(self.pool_sizes)):
            mixed = {self.layer_layout[l] for l, q in enumerate(self.pool_of_layer) if q == p}
            assert len(mixed) == 1, f"slot pool {p} holds layers of {len(mixed)} layouts; a pool needs one"
        self._pad_bytes = [[0] * len(self.bank_schema) for _ in self.layouts]
        if row_tail_bytes is not None:
            tails = {canonical_role(name): per_layer for name, per_layer in row_tail_bytes.items()}
            for k, name in enumerate(self.bank_schema):
                for layer_id, tail in enumerate(tails[canonical_role(name)]):
                    g = self.layer_layout[layer_id]
                    self._pad_bytes[g][k] = max(self._pad_bytes[g][k], -(-tail // 16) * 16)
        self._raw_banks = len(set(self.layouts)) > 1 or any(map(any, self._pad_bytes))
        self._row_bytes = [[math.prod(shape) * dtype.itemsize for dtype, shape in layout] for layout in self.layouts]
        if self._raw_banks:
            # every pool view and staging buffer starts on a row boundary of its own layout
            assert all(r % 16 == 0 for rows in self._row_bytes for r in rows), self._row_bytes
        self._stage_bytes = [
            self.num_experts * max(rows[k] for rows in self._row_bytes) + max(pads[k] for pads in self._pad_bytes)
            for k in range(len(self.bank_schema))
        ]
        self._alloc_banks()
        if not self._stage_fits(1):
            raise ValueError(f"MoE cache of {self.cache_size} slots cannot stage one whole layer of experts")
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning("Disabling MoE prefill overlap: the slot cache cannot hold two whole layers of experts")
            self.prefill_overlap = False
        self._slice_pools()
        self._build_copy_plan()
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def _alloc_banks(self) -> None:
        self._per_pool_banks = self.bank_alloc is not None and (self._raw_banks or len(self.pool_sizes) > 1)
        if self._per_pool_banks:
            el = self._elastic_vram()
            assert el is not None, "multi-pool or padded elastic VRAM requires ElasticVram"
            self._per_pool_tensors = []
            for p, cap_p in enumerate(self.pool_sizes):
                g = self._pool_layout(p)
                views_p = []
                for k, name in enumerate(self.bank_schema):
                    dtype, shape = self.layouts[g][k]
                    if self._row_bytes[g][k] == 0:
                        views_p.append(torch.empty((cap_p, *shape), dtype=dtype, device=self.device))
                    else:
                        views_p.append(
                            el.bank_pool(p, f"{name}_p{p}", (cap_p, *shape), dtype, tail_bytes=self._pad_bytes[g][k])
                        )
                self._per_pool_tensors.append(tuple(views_p))
            max_bufs = 2 if self.prefill_overlap else 1
            self._stage_banks = [
                el.stage_bank(f"{name}_stage", self._stage_bytes[k], max_bufs)
                if self._stage_bytes[k] > 0 else torch.empty(0, dtype=torch.uint8, device=self.device)
                for k, name in enumerate(self.bank_schema)
            ]
            for k, name in enumerate(self.bank_schema):
                self.bank_caches[name] = self._stage_banks[k]
        else:
            for k, name in enumerate(self.bank_schema):
                if self.bank_alloc is not None:
                    dtype, shape = self.layouts[0][k]
                    self.bank_caches[name] = self.bank_alloc(name, (self.cache_size, *shape), dtype)
                elif self._raw_banks:
                    self.bank_caches[name] = torch.zeros(self._bank_bytes(k, self.pool_sizes), dtype=torch.uint8, device=self.device)
                else:
                    dtype, shape = self.layouts[0][k]
                    self.bank_caches[name] = torch.zeros((self.cache_size, *shape), dtype=dtype, device=self.device)
        self.banks = [(self.bank_sources[n], self.bank_caches[n]) for n in self.bank_schema]

    def _build_copy_plan(self) -> None:
        self._build_fused_copy_plan()
        if self._copy_fused_ok or self.device.type != "cuda" or not self.banks:
            return
        for k, name in enumerate(self.bank_schema):
            for rows in self._row_bytes:
                if rows[k] % 128:
                    raise RuntimeError(
                        f"MoE bank {name!r} rows are {rows[k]} bytes (not a multiple of 128): "
                        f"only the fused multi-bank copy can move them, but it is disabled"
                    )

    def _build_fused_copy_plan(self) -> None:
        """Precompute the fused multi-bank copy descriptor (base addrs + per-row bytes).

        Built once here (and on :meth:`rebuild`, which reallocates the slot caches);
        the addresses are fixed for the cache's lifetime so the descriptor tensors are
        CUDA-graph safe. Disabled (-> per-bank fallback) if any bank's row bytes or base
        address is not 16-byte aligned, or via FREETOKEN_FUSED_COPY=0.
        """
        self._copy_fused_ok = False
        self._copy_dst_ptrs = None
        self._copy_dst_ptrs_pool = None
        self._copy_src_ptrs = None
        self._copy_feat_bytes = None
        self._copy_dst_ptrs_host: list[int] = []
        self._copy_src_ptrs_host: list[list[int]] = []
        self._gather_bank_ids: list[list[int]] = []
        self._gather_feat_bytes: list[torch.Tensor | None] = []
        self._gather_stage_ptrs: list[list[torch.Tensor] | None] = []
        self._gather_pool_ptrs: list[torch.Tensor | None] = []
        if not _FUSED_COPY or self.device.type != "cuda" or not self.banks:
            return
        from freetoken.kernel.pinned import device_ptr

        aligned = [self._stage_bytes] + self._row_bytes + self._pool_offsets
        if any(n % 16 for ns in aligned for n in ns) or any(c.data_ptr() % 16 for _, c in self.banks if c.numel() > 0):
            return  # leave fused disabled; copy_missing uses the per-bank path
        if self._per_pool_banks and any(
            v.data_ptr() % 16 for pv in self._pool_bank_views for v in pv if v.numel() > 0
        ):
            return
        dst_ptrs = [c.data_ptr() for _, c in self.banks]
        layer_src_ptrs = [[] for _ in range(self.num_layers)]
        for per_layer, _ in self.banks:
            for layer_id, source in enumerate(per_layer):
                if layer_id in self._unpinned_layers:
                    # unregistered layer: no device alias exists, and the row is never consumed (CPU decode; pageable prefill)
                    # a 0 placeholder keeps the descriptor shape
                    layer_src_ptrs[layer_id].append(0)
                    continue
                if source.numel() == 0:
                    layer_src_ptrs[layer_id].append(0)  # placeholder bank: zero bytes per row, never dereferenced
                    continue
                # The kernel dereferences these on the GPU, so store each host bank's
                # device alias (== data_ptr() under UVA identity; differs on
                # Windows/WDDM).
                src_dev = device_ptr(source)
                if src_dev % 16 != 0:
                    return
                layer_src_ptrs[layer_id].append(src_dev)

        def ptrs(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int64, device=self.device)

        self._copy_dst_ptrs = ptrs(dst_ptrs)
        if self._per_pool_banks:
            self._copy_dst_ptrs_pool = [
                ptrs([v.data_ptr() for v in self._pool_bank_views[p]])
                for p in range(len(self.pool_sizes))
            ]
        else:
            self._copy_dst_ptrs_pool = [
                self._copy_dst_ptrs if all(o[p] == 0 for o in self._pool_offsets)
                else ptrs([d + o[p] for d, o in zip(dst_ptrs, self._pool_offsets)])
                for p in range(len(self.pool_sizes))
            ]
        self._copy_src_ptrs = [ptrs(values) for values in layer_src_ptrs]
        self._copy_feat_bytes = [ptrs(rows) for rows in self._row_bytes]
        self._copy_dst_ptrs_host = dst_ptrs
        self._copy_src_ptrs_host = layer_src_ptrs
        # hit-D2D gather serves only the big banks; small banks are whole-layer
        # H2D entries (see _SMALL_BANK_FEAT_BYTES), so their rows never need D2D.
        # The gather copies cache rows of the layer's pool into its staging buffer, row == expert id.
        self._gather_bank_ids = [[k for k, r in enumerate(rows) if r >= _SMALL_BANK_FEAT_BYTES] for rows in self._row_bytes]
        for g, ids in enumerate(self._gather_bank_ids):
            self._gather_feat_bytes.append(ptrs([self._row_bytes[g][k] for k in ids]) if ids else None)
            self._gather_stage_ptrs.append(
                [ptrs([dst_ptrs[k] + b * self._stage_bytes[k] for k in ids]) for b in range(2)] if ids else None
            )
        for p in range(len(self.pool_sizes)):
            ids = self._gather_bank_ids[self._pool_layout(p)]
            if self._per_pool_banks:
                self._gather_pool_ptrs.append(
                    ptrs([self._pool_bank_views[p][k].data_ptr() for k in ids]) if ids else None
                )
            else:
                self._gather_pool_ptrs.append(
                    ptrs([dst_ptrs[k] + self._pool_offsets[k][p] for k in ids]) if ids else None
                )
        self._copy_blocks_per_bank = default_blocks_per_bank(self.device)
        self._copy_fused_ok = True

    @property
    def pooled(self) -> bool:
        """Whether an expert cached in VRAM gives up its host copy (``use_host_cells`` ran)."""
        return bool(self._pool_host_cells)

    @property
    def vram_only(self) -> int:
        """Experts held in VRAM only right now (reads device memory)."""
        return sum(int((hc.vram_only_owner >= 0).sum()) for hc in self._pool_host_cells)

    def _sync_single_pool_aliases(self, hc: "_PoolHostCells") -> None:
        """Keep legacy single-pool attributes on ``self`` for existing callers/tests."""
        self.host_pools = hc.host_pools
        self._cell_bytes = hc._cell_bytes
        self.host_row = hc.host_row
        self.cell_free = hc.cell_free
        self.vram_only_owner = hc.vram_only_owner
        self.vram_only_span = hc.vram_only_span
        self.vram_only_first = hc.vram_only_first
        self.vram_only_end = hc.vram_only_end
        self.spare_cells = hc.spare_cells
        self.xfer_counts = hc.xfer_counts
        self._pool_ptrs = hc.pool_ptrs
        self._pool_ptrs_host = hc.pool_ptrs_host
        self._cell_out = hc._cell_out
        self._trough = hc._trough
        self._troughs = hc._troughs
        self.slot_age = hc.slot_age
        self._ids_at_idle = hc._ids_at_idle
        self._step_at_idle = hc._step_at_idle
        self._spared = hc._spared
        self._spare_target = hc._spare_target
        self._counts_at_idle = hc._counts_at_idle
        self._idle_pending = hc._idle_pending

    def use_host_cells(self, pools: dict | list[dict], late=None, keep_free: int = 0, ranks: int = 1) -> None:
        """Stop keeping host copies of the experts cached in VRAM (``--moe-vram-only``).

        Accepts either a single ``{role: HostPool}`` dict (one-pool models) or a list of per-pool
        dicts (multi-pool / GGUF models)."""
        import numpy as np

        from freetoken.kernel.pinned import device_ptr

        assert self.banks and not self.pooled
        pool_list = [pools] if isinstance(pools, dict) else list(pools)
        problem = None
        if len(pool_list) != len(self.pool_sizes):
            problem = f"got {len(pool_list)} host pool groups for {len(self.pool_sizes)} slot pools"
        elif not (self.prefill_overlap and self.prefill_hit_d2d):
            problem = "it needs --moe-prefill-overlap and --moe-prefill-hit-d2d (a streamed layer takes its cached experts from the cache)"
        elif not self._copy_fused_ok or self.device.type != "cuda":
            problem = "it needs the fused expert copy on a CUDA device"
        elif self.decode_target != "gpu" or self._unpinned_layers:
            problem = "it needs GPU decode with every expert layer pinned"
        if problem:
            raise ValueError(f"cannot drop the host copies of cached experts: {problem}")

        E = self.num_experts
        self.host_ram_keep_free, self.host_ram_ranks = keep_free, ranks
        self._pins_refused = self._cells_shed = 0
        self._copy_src_ptrs = None
        self._copy_src_ptrs_host = []
        self._late = late
        late_set = set(late.layers) if late is not None and late.layers else set()

        self._pool_host_cells = []
        for p, p_pools in enumerate(pool_list):
            layers_p = [l for l, q in enumerate(self.pool_of_layer) if q == p]
            local_layer = {l: i for i, l in enumerate(layers_p)}
            total_p = len(layers_p) * E
            ptrs: list[int] = []
            strides: list[int] = []
            active_pools: dict = {}
            for name in self.bank_schema:
                if name not in p_pools or p_pools[name] is None:
                    ptrs.append(0)
                    strides.append(0)
                    continue
                hp = p_pools[name]
                pool_t = hp.tensor
                per_layer = self.bank_sources[name]
                assert pool_t.shape[0] == total_p and pool_t.shape[1:] == per_layer[layers_p[0]].shape[1:], (name, pool_t.shape)
                cell_stride = getattr(hp, "cell_stride", hp.row_bytes)
                assert all(
                    per_layer[l].data_ptr() == pool_t.data_ptr() + idx * E * cell_stride
                    for idx, l in enumerate(layers_p)
                ), name
                assert device_ptr(pool_t) == pool_t.data_ptr(), "host cells need host memory mapped at its own address"
                ptrs.append(pool_t.data_ptr())
                strides.append(cell_stride)
                active_pools[name] = hp

            first_p = 0 if self._per_pool_banks else self._pool_stable_from[p]
            cap_p = self.pool_sizes[p]
            act_p = self.pool_active_slots[p]
            host_row = torch.arange(total_p, dtype=torch.int32, device=self.device)
            if late_set:
                stand_in = next(i for i in layers_p if i not in late_set)
                si_loc = local_layer[stand_in]
                for l in layers_p:
                    if l in late_set:
                        loc = local_layer[l]
                        host_row[loc * E : (loc + 1) * E] = host_row[si_loc * E : (si_loc + 1) * E]
            hc = _PoolHostCells(
                pool_id=p,
                layers=layers_p,
                local_layer=local_layer,
                total=total_p,
                vram_only_first=first_p,
                vram_only_end=first_p,
                host_pools=active_pools,
                _cell_bytes=sum(getattr(hp, "cell_stride", hp.row_bytes) for hp in active_pools.values() if hp.releasable),
                host_row=host_row,
                cell_free=torch.zeros(total_p, dtype=torch.int32, device=self.device),
                vram_only_owner=torch.full((cap_p,), -1, dtype=torch.int32, device=self.device),
                vram_only_span=torch.tensor([first_p, first_p, 0, 0], dtype=torch.int32, device=self.device),
                spare_cells=torch.zeros(cap_p, dtype=torch.int32, device=self.device),
                xfer_counts=torch.zeros(3, dtype=torch.int64, device=self.device),
                pool_ptrs=torch.tensor(ptrs, dtype=torch.int64, device=self.device),
                pool_ptrs_host=ptrs,
                host_strides=torch.tensor(strides, dtype=torch.int64, device=self.device),
                host_strides_host=strides,
                _cell_out=np.zeros(total_p, dtype=bool),
                _trough=act_p,
                _troughs=deque(maxlen=8),
                slot_age=torch.zeros(cap_p, dtype=torch.int32, device=self.device),
                _ids_at_idle=torch.full((cap_p,), -1, dtype=torch.int32, device=self.device),
                _step_at_idle=0,
                _spared=deque(maxlen=8),
                _spare_target=E,
                _counts_at_idle=[0, 0, 0],
                _idle_pending=False,
            )
            self._pool_host_cells.append(hc)

        self.xfer_rows = torch.zeros_like(self.evict_slots)
        self.xfer_store_rows = torch.zeros_like(self.evict_slots)
        self.xfer_write_back = torch.zeros_like(self.evict_slots)
        # a streamed layer's hits come out of the cache for every non-empty bank
        self._gather_bank_ids = [[k for k, r in enumerate(rows) if r > 0] for rows in self._row_bytes]
        self._gather_feat_bytes = [
            torch.tensor([self._row_bytes[g][k] for k in ids], dtype=torch.int64, device=self.device) if ids else None
            for g, ids in enumerate(self._gather_bank_ids)
        ]
        stage_bufs = self._stage_banks if self._per_pool_banks else [c for _, c in self.banks]
        self._gather_stage_ptrs = [
            [
                torch.tensor([stage_bufs[k].data_ptr() + b * self._stage_bytes[k] for k in ids],
                             dtype=torch.int64, device=self.device)
                for b in range(2)
            ] if ids else None
            for ids in self._gather_bank_ids
        ]
        if self._per_pool_banks:
            self._gather_pool_ptrs = [
                torch.tensor([self._pool_bank_views[p][k].data_ptr() for k in self._gather_bank_ids[self._pool_layout(p)]],
                             dtype=torch.int64, device=self.device)
                if self._gather_bank_ids[self._pool_layout(p)] else None
                for p in range(len(self.pool_sizes))
            ]
        else:
            self._gather_pool_ptrs = [
                torch.tensor([self._copy_dst_ptrs_pool[p][k].item() for k in self._gather_bank_ids[self._pool_layout(p)]],
                             dtype=torch.int64, device=self.device)
                if self._gather_bank_ids[self._pool_layout(p)] else None
                for p in range(len(self.pool_sizes))
            ]
        self._prefill_row_snapshot = torch.empty((self.num_layers * E,), dtype=torch.int32, pin_memory=True)
        self._prefill_rows_np = self._prefill_row_snapshot.numpy()
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks:
            self._sync_single_pool_aliases(self._pool_host_cells[0])
        else:
            self.host_pools = {f"p{p}_{n}": hp for p, hc in enumerate(self._pool_host_cells) for n, hp in hc.host_pools.items()}

    def _set_vram_only_end(self, end: int, hc: "_PoolHostCells | None" = None) -> None:
        if hc is None:
            hc = self._pool_host_cells[0]
        hc.vram_only_end = end
        hc.vram_only_span[1] = end
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks:
            self.vram_only_end = end

    def seed_vram_only(self, late=None) -> int:
        """Startup, on the empty cache at its settled size: make every slot above the prefill
        buffers VRAM-only and fill them, releasing the host cells of what they hold."""
        assert self.pooled and int((self.id_of_slot >= 0).sum()) == 0, "seed_vram_only needs an empty cache"
        E = self.num_experts
        late = late if late is not None else self._late
        self._late = None
        late_layers = list(late.layers) if late is not None else []
        late_set = set(late_layers)
        own = torch.arange(E, dtype=torch.int32, device=self.device)
        seeded = 0
        for hc in self._pool_host_cells:
            p = hc.pool_id
            act_p = self.pool_active_slots[p]
            first = hc.vram_only_first
            self._set_vram_only_end(act_p, hc)
            hc._trough = act_p
            end, slot = act_p, first
            hc.vram_only_span[2] = 1

            def take(ids: torch.Tensor) -> None:
                nonlocal slot
                n = ids.numel()
                self.evict_slots[:n] = torch.arange(slot, slot + n, device=self.device)
                self.src_indices[:n] = ids
                self.num_indices.fill_(n)
                self._exchange_pool(hc, self.evict_slots, self.src_indices, self.num_indices, 0)
                slot += n

            for layer in [l for l in late_layers if l in hc.local_layer]:
                late.load(layer)
                loc = hc.local_layer[layer]
                hc.host_row[loc * E : (loc + 1) * E] = loc * E + own
                if slot < end:
                    take(loc * E + torch.arange(min(E, end - slot), device=self.device))
                    self._release_free_cells_pool(hc)
            others = [hc.local_layer[l] for l in hc.layers if l not in late_set]
            if slot < end and others:
                per_layer = min(E, -(-(end - slot) // len(others)))
                ids = (torch.tensor(others, device=self.device)[None, :] * E
                       + torch.arange(per_layer, device=self.device)[:, None]).reshape(-1)[: end - slot]
                for i in range(0, ids.numel(), E):
                    take(ids[i : i + E])
            self.num_indices.zero_()
            hc.vram_only_span[2] = 0
            hc._counts_at_idle = hc.xfer_counts.tolist()
            hc._spare_target = E
            hc._idle_pending = True
            seeded += slot - first
        self._seat_vram_only()
        while self.settle_step():
            pass
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks:
            self._sync_single_pool_aliases(self._pool_host_cells[0])
        return seeded

    def _seat_vram_only(self) -> None:
        """Enter the VRAM-only experts in the slot tables (at start and after a reset), stamped cold."""
        E = self.num_experts
        for hc in self._pool_host_cells:
            slots = (hc.vram_only_owner >= 0).nonzero().squeeze(1)
            if not slots.numel():
                continue
            owners = hc.vram_only_owner[slots]
            if len(self._pool_host_cells) == 1:
                global_owners = owners
            else:
                layers_t = torch.tensor(hc.layers, dtype=torch.int32, device=self.device)
                global_owners = layers_t[(owners // E).long()] * E + (owners % E)
            id_of_slot, usage = self._pool_id_of_slot[hc.pool_id], self._pool_usage[hc.pool_id]
            id_of_slot[slots] = global_owners
            self.slot_for_id.view(-1)[global_owners.long()] = slots.to(torch.int32)
            usage[slots] = SEEDED_USAGE
        self.step.clamp_min_(SEEDED_USAGE)
        step_val = int(self.step)
        for hc in self._pool_host_cells:
            hc._step_at_idle = step_val
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks:
            self._step_at_idle = step_val

    def _exchange_pool(self, hc: "_PoolHostCells", slots: torch.Tensor, ids: torch.Tensor, num: torch.Tensor,
                       pool_base: int, planned: bool = False) -> None:
        from freetoken.kernel.fast_index_copy import fast_index_exchange_multi_jit
        from freetoken.moe.offload_kernels import plan_exchange

        if not planned:
            plan_exchange(self, slots, ids, num, pool_base, pool_id=hc.pool_id)
        layout = self._pool_layout(hc.pool_id)
        fast_index_exchange_multi_jit(
            self._copy_dst_ptrs_pool[hc.pool_id], hc.pool_ptrs, self._copy_feat_bytes[layout],
            slots, self.xfer_rows, self.xfer_store_rows, self.xfer_write_back, num,
            host_strides=hc.host_strides,
        )

    def _exchange(self, slots: torch.Tensor, ids: torch.Tensor, num: torch.Tensor, layer_id: int,
                  planned: bool = False) -> None:
        hc = self._host_cells(layer_id)
        self._exchange_pool(hc, slots, ids, num, hc.local_layer[layer_id] * self.num_experts, planned=planned)

    def _store_pool(self, hc: "_PoolHostCells", slots: torch.Tensor, cells: torch.Tensor) -> None:
        from freetoken.kernel.fast_index_copy import fast_index_exchange_multi_jit

        n = slots.numel()
        if not n:
            return
        self.evict_slots[:n] = slots
        self.xfer_store_rows[:n] = cells
        self.xfer_write_back[:n] = 2
        self.num_indices.fill_(n)
        layout = self._pool_layout(hc.pool_id)
        fast_index_exchange_multi_jit(
            self._copy_dst_ptrs_pool[hc.pool_id], hc.pool_ptrs, self._copy_feat_bytes[layout],
            self.evict_slots, self.xfer_store_rows, self.xfer_store_rows, self.xfer_write_back, self.num_indices,
            host_strides=hc.host_strides,
        )
        self.num_indices.zero_()

    def _store(self, slots: torch.Tensor, cells: torch.Tensor) -> None:
        self._store_pool(self._pool_host_cells[0], slots, cells)

    def _take_cells(self, n: int, required: bool = True, hc: "_PoolHostCells | None" = None) -> torch.Tensor | None:
        import numpy as np

        if hc is None:
            hc = self._pool_host_cells[0]
        free = hc.cell_free.nonzero().squeeze(1).cpu().numpy()
        if required and free.size < n:
            self._return_spares(int(hc.vram_only_span[3]), hc)
            free = hc.cell_free.nonzero().squeeze(1).cpu().numpy()
        elif required and int(hc.vram_only_span[3]):
            unbacked = n - int((~hc._cell_out[free]).sum())
            if unbacked > 0 and not self._ram_allows(unbacked, self.host_ram_keep_free, hc=hc):
                self._return_spares(unbacked, hc)
                free = hc.cell_free.nonzero().squeeze(1).cpu().numpy()
        assert free.size >= n or not required, f"{n} experts to store but {free.size} free host cells"
        n = min(n, int(free.size))
        take = free[np.argsort(hc._cell_out[free], kind="stable")[:n]]
        back = take[hc._cell_out[take]]
        if back.size and not self._pin_cells(back, hc=hc):
            if not required:
                return None
            from freetoken.moe.host_banks import HostRamShort, host_ram_headroom

            need = int(back.size) * hc._cell_bytes * self.host_ram_ranks
            raise HostRamShort(
                f"--moe-vram-only: {back.size} experts are leaving VRAM and need {need / 2**30:.1f} GiB "
                f"of host RAM, but only {(host_ram_headroom() or 0) / 2**30:.1f} GiB is free. Stopping the "
                f"server; free host RAM, cap the prefill chunk (--prefill-batch-max) or run without --moe-vram-only."
            )
        cells = torch.from_numpy(take).to(self.device)
        hc.cell_free[cells] = 0
        return cells.to(torch.int32)

    def _store_to_host(self, slots: torch.Tensor, hc: "_PoolHostCells | None" = None) -> None:
        if not slots.numel():
            return
        if hc is None:
            hc = self._pool_host_cells[0]
        ids = hc.vram_only_owner[slots].long()
        cells = self._take_cells(slots.numel(), hc=hc)
        self._store_pool(hc, slots, cells)
        hc.host_row[ids] = cells
        hc.vram_only_owner[slots] = -1
        if len(self._pool_host_cells) == 1:
            g_ids = ids
        else:
            E = self.num_experts
            layers_t = torch.tensor(hc.layers, dtype=torch.int64, device=self.device)
            g_ids = layers_t[ids // E] * E + (ids % E)
        self.slot_for_id.view(-1)[g_ids] = -1
        self._pool_id_of_slot[hc.pool_id][slots] = -1
        self._pool_usage[hc.pool_id][slots] = 0

    def _release_free_cells_pool(self, hc: "_PoolHostCells", limit: int | None = None) -> int:
        free = hc.cell_free.nonzero().squeeze(1).cpu().numpy()
        go = free[~hc._cell_out[free]][:limit]
        if not go.size:
            return 0
        hc._cell_out[go] = True
        return sum(pool.release(go.tolist()) for pool in hc.host_pools.values())

    def _release_free_cells(self, limit: int | None = None) -> int:
        return self._release_free_cells_pool(self._pool_host_cells[0], limit=limit)

    def _return_spares(self, n: int, hc: "_PoolHostCells | None" = None) -> None:
        if hc is None:
            hc = self._pool_host_cells[0]
        have = int(hc.vram_only_span[3])
        n = min(n, have)
        if n:
            hc.cell_free[hc.spare_cells[have - n : have].long()] = 1
            hc.vram_only_span[3] = have - n

    def settle_host_cells(self) -> None:
        if not self.pooled:
            return
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks and hasattr(self, "_spare_target"):
            self._pool_host_cells[0]._spare_target = self._spare_target
        for hc in self._pool_host_cells:
            self._settle_pool(hc)
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks:
            self._sync_single_pool_aliases(self._pool_host_cells[0])

    def _settle_pool(self, hc: "_PoolHostCells") -> None:
        act_p = self.pool_active_slots[hc.pool_id]
        id_of_slot, usage = self._pool_id_of_slot[hc.pool_id], self._pool_usage[hc.pool_id]
        hc._troughs.append(min(hc._trough, act_p))
        hc._trough = act_p
        first, end = hc.vram_only_first, min(hc._troughs)
        if end > hc.vram_only_end:
            self._set_vram_only_end(end, hc)
        end = hc.vram_only_end
        step = int(self.step)
        if step != hc._step_at_idle:
            kept = (id_of_slot == hc._ids_at_idle) & (id_of_slot >= 0) & (usage > hc._step_at_idle)
            hc.slot_age = torch.where(kept, hc.slot_age + 1, 0).to(torch.int32)
            hc._ids_at_idle = id_of_slot.clone()
            hc._step_at_idle = step
        slots = torch.arange(first, end, device=self.device)
        settled = hc.slot_age[first:end] >= SETTLED_AFTER
        give = slots[settled & (hc.vram_only_owner[first:end] < 0)]
        self._give_up_cells(give, hc)
        counts = hc.xfer_counts.tolist()
        fetched, evicted, spared = (now - was for now, was in zip(counts, hc._counts_at_idle))
        hc._counts_at_idle = counts
        if fetched:
            hc._spared.append(evicted)
            hc._spare_target = self._spare_aim(end - first, hc)
        self._top_up_spares(pin=False, hc=hc)
        if evicted > spared:
            self._top_up_spares(pin=True, limit=max(1, (evicted - spared) // SWAPS_PER_PIN), hc=hc)
        shed = self._shed(hc)
        end = hc.vram_only_end
        if (fetched or shed) and len(self._pool_host_cells) == 1:
            floor = ""
            if self._pins_refused or self._cells_shed:
                floor = (f"; under the {self.host_ram_keep_free / 2**30:.1f} GiB host RAM floor so far: "
                         f"{self._pins_refused} spare top-ups not pinned, {self._cells_shed} host copies shed")
            logger.info_rank0(
                f"host cells: {fetched} experts fetched, {evicted} of them evicted a VRAM-only expert "
                f"({spared} to a spare cell, {evicted - spared} swapped); {int(give.numel())} experts gave their "
                f"cells up, {int((hc.vram_only_owner >= 0).sum())} of {hc._cell_out.size} are in VRAM only "
                f"(slots {first}..{end} of {act_p}), {int((~hc._cell_out).sum())} host cells in RAM, "
                f"{int(hc.vram_only_span[3])} of them spare (aim {hc._spare_target})" + floor
            )
        hc._idle_pending = True

    def _give_up_cells(self, slots: torch.Tensor, hc: "_PoolHostCells | None" = None) -> None:
        if not slots.numel():
            return
        if hc is None:
            hc = self._pool_host_cells[0]
        g_ids = self._pool_id_of_slot[hc.pool_id][slots].long()
        if len(self._pool_host_cells) == 1:
            l_ids = g_ids
        else:
            E = self.num_experts
            l_map = torch.tensor([hc.local_layer.get(l, 0) for l in range(self.num_layers)], dtype=torch.int64, device=self.device)
            l_ids = l_map[g_ids // E] * E + (g_ids % E)
        hc.cell_free[hc.host_row[l_ids].long()] = 1
        hc.host_row[l_ids] = -1
        hc.vram_only_owner[slots] = l_ids.to(torch.int32)

    def _shed(self, hc: "_PoolHostCells | None" = None) -> int:
        from freetoken.moe.host_banks import host_ram_headroom

        if hc is None:
            hc = self._pool_host_cells[0]
        room = host_ram_headroom() if self.host_ram_keep_free else None
        if room is None or room >= self.host_ram_keep_free:
            return 0
        act_p = self.pool_active_slots[hc.pool_id]
        if hc.vram_only_end < act_p:
            hc._troughs.clear()
            self._set_vram_only_end(act_p, hc)
        first, end = hc.vram_only_first, hc.vram_only_end
        want = -(-(self.host_ram_keep_free - room) // (max(1, hc._cell_bytes) * self.host_ram_ranks))
        self._return_spares(int(hc.vram_only_span[3]), hc)
        free = hc.cell_free.nonzero().squeeze(1).cpu().numpy()
        short = want - int((~hc._cell_out[free]).sum())
        if short > 0:
            id_of_slot, usage = self._pool_id_of_slot[hc.pool_id], self._pool_usage[hc.pool_id]
            slots = torch.arange(first, end, device=self.device)
            held = slots[(hc.vram_only_owner[first:end] < 0) & (id_of_slot[first:end] >= 0)
                         & (usage[first:end] > SEEDED_USAGE)]
            self._give_up_cells(held[usage[held].argsort(descending=True)[:short]], hc)
        n = self._release_free_cells_pool(hc, limit=want) // max(1, hc._cell_bytes)
        self._cells_shed += n
        return n

    def _spare_aim(self, span: int, hc: "_PoolHostCells | None" = None) -> int:
        if hc is None:
            hc = self._pool_host_cells[0]
        seen = sorted(hc._spared)
        want = seen[(3 * (len(seen) - 1)) // 4] * 5 // 4 if seen else 0
        return max(self.num_experts, min(want, span // 4))

    def _top_up_spares(self, pin: bool, limit: int | None = None, hc: "_PoolHostCells | None" = None) -> int:
        if hc is None:
            hc = self._pool_host_cells[0]
        want = hc._spare_target
        have = int(hc.vram_only_span[3])
        if have > want:
            self._return_spares(have - want, hc)
            return 0
        if have == want:
            return 0
        free = hc.cell_free.nonzero().squeeze(1)
        out = torch.from_numpy(hc._cell_out).to(self.device)[free]
        cells = free[~out][: want - have]
        if pin and cells.numel() < want - have:
            more = free[out][: min(want - have - int(cells.numel()), limit or want)]
            if more.numel() and self._pin_cells(more.cpu().numpy(), self.host_ram_keep_free, hc=hc):
                cells = torch.cat([cells, more])
            elif more.numel():
                self._pins_refused += 1
        n = int(cells.numel())
        if n:
            hc.cell_free[cells] = 0
            hc.spare_cells[have : have + n] = cells.to(torch.int32)
            hc.vram_only_span[3] = have + n
        return n

    def _ram_allows(self, cells: int, keep_free: int = 0, hc: "_PoolHostCells | None" = None) -> bool:
        from freetoken.moe.host_banks import host_ram_headroom

        if hc is None:
            hc = self._pool_host_cells[0]
        room = host_ram_headroom()
        return room is None or cells * hc._cell_bytes * self.host_ram_ranks + keep_free <= room

    def _pin_cells(self, cells, keep_free: int = 0, hc: "_PoolHostCells | None" = None) -> bool:
        if hc is None:
            hc = self._pool_host_cells[0]
        if not self._ram_allows(int(cells.size), keep_free, hc=hc):
            return False
        for pool in hc.host_pools.values():
            pool.commit(cells.tolist())
        hc._cell_out[cells] = False
        return True

    def settle_step(self, batch: int = 16) -> bool:
        if not self.pooled:
            return False
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks and hasattr(self, "_spare_target"):
            self._pool_host_cells[0]._spare_target = self._spare_target
        for hc in self._pool_host_cells:
            if not hc._idle_pending:
                continue
            if self._top_up_spares(pin=True, limit=batch, hc=hc):
                return True
            if self._release_free_cells_pool(hc, limit=2 * batch):
                return True
            hc._idle_pending = False
        if len(self._pool_host_cells) == 1 and not self._per_pool_banks:
            self._idle_pending = False
        return False

    def cpu_banks(self) -> tuple[dict[str, list[torch.Tensor]], int]:
        if not self.pooled:
            return self.bank_sources, self.num_experts
        if len(self._pool_host_cells) == 1:
            hc = self._pool_host_cells[0]
            return ({name: [pool.tensor] * self.num_layers for name, pool in hc.host_pools.items()},
                    self.num_layers * self.num_experts)
        out: dict[str, list[torch.Tensor]] = {}
        for name in self.bank_schema:
            per_layer = []
            for l in range(self.num_layers):
                hc = self._host_cells(l)
                hp = hc.host_pools.get(name)
                per_layer.append(hp.tensor if hp is not None else self.bank_sources[name][l])
            out[name] = per_layer
        return out, max(hc.total for hc in self._pool_host_cells)

    def cpu_rows(self, layer_id: int, expert_ids: torch.Tensor) -> torch.Tensor:
        if not self.pooled:
            return expert_ids
        hc = self._host_cells(layer_id)
        loc = hc.local_layer[layer_id]
        safe = expert_ids.long().clamp_min(0)
        rows = hc.host_row[safe + loc * self.num_experts]
        return torch.where(expert_ids >= 0, rows, -1)

    def validate_rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Pure geometry validation of a rebuild target (no GPU side effects).

        Raises ``ValueError`` if ``cache_size`` is below the ``num_experts`` floor or
        a pool is above the expert kernel's slot cap, or the bank byte segments cannot stage one layer. Called by :meth:`rebuild` and by the engine's
        pre-teardown check, so an invalid target rejects with the old cache intact
        (no destructive free first).
        """
        if cache_size < self.num_experts:
            raise ValueError(f"cache_size {cache_size} < num_experts {self.num_experts}")
        # decode kernels see one pool's slots, so the cap applies per pool
        largest = cache_size if pool_sizes is None else max(pool_sizes)
        what = f"moe_cache_size={cache_size}" if largest == cache_size else f"a MoE slot pool of {largest} slots"
        if self.max_slots is not None and largest > self.max_slots:
            raise ValueError(
                f"{what} exceeds the expert kernel's slot limit of {self.max_slots}; "
                f"pass --moe-cache-size {self.max_slots} or less, or let the default kernel serve the experts"
            )
        if self.layout is None and self.quant_format == "nvfp4_marlin" and largest > MARLIN_MAX_CACHE_SIZE:
            raise ValueError(
                f"{what} exceeds the marlin backend's slot limit of "
                f"{MARLIN_MAX_CACHE_SIZE} (vLLM moe_align_block_size caps padded experts at "
                "1024); reduce moe_cache_size or force --quant-backend moe.nvfp4=triton"
            )
        if self._raw_banks and pool_sizes is not None:
            for k, stage in enumerate(self._stage_bytes):
                if self._bank_bytes(k, pool_sizes) < stage:
                    raise ValueError(f"moe_cache_size={cache_size} cannot stage one whole layer of experts")

    def rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Resize the GPU slot cache + bookkeeping to ``cache_size`` IN PLACE.

        Keeps the CPU/pinned ``bank_sources`` and the GPU-resident alphas; never
        reloads banks. Tears down prefill-overlap buffers first (their views alias
        the old ``bank_caches``), frees the old GPU tensors, then reallocates. Slots
        cold-start after rebuild. Object identity is preserved so attached layers and
        ``Engine.moe_offload_cache`` stay valid.
        """
        assert self.bank_sources, "set_bank_sources must run before rebuild"
        if self.bank_alloc is not None:
            raise RuntimeError("an elastic slot cache resizes through shrink_active/grow_active, not rebuild")
        if self.pooled:
            raise RuntimeError("a rebuild would drop the experts held only in VRAM (--moe-vram-only)")
        sizes = [cache_size] if pool_sizes is None else list(pool_sizes)
        assert len(sizes) == len(self.pool_sizes) and sum(sizes) == cache_size and min(sizes) > 0, (sizes, cache_size)
        self.validate_rebuild(cache_size, sizes)
        # 1. Tear down prefill-overlap (its buffer views alias the old bank_caches).
        self.prefill_copy_stream = None
        self.prefill_begin_event = None
        self.prefill_ready_events = []
        self.prefill_release_events = []
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # 2. Drop old GPU tensors (free-before-alloc).
        self.banks = []
        self.bank_caches = {}
        self._pool_bank_views = []
        self._stage_views = []
        self._stage_tails = []
        self.cache_size = cache_size
        self.pool_sizes = sizes
        self.pool_active_slots = list(sizes)
        self.active_slots = cache_size
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        # 3. Reallocate the slot cache from the retained host sources.
        self._alloc_banks()
        # 4. Reallocate cache_size-shaped bookkeeping; reset the slot map (cold start).
        self.slot_for_id.fill_(-1)
        self.id_of_slot = torch.full((cache_size,), -1, dtype=torch.int32, device=self.device)
        self.usage = torch.zeros((cache_size,), dtype=torch.int64, device=self.device)
        self._slice_pools()
        self._build_copy_plan()  # slot caches were reallocated -> refresh fused-copy addrs
        plan_slots = max(self.num_experts, cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.step.zero_()
        self.active_mask.zero_()
        self.num_indices.zero_()
        self.num_missing_full.zero_()
        self.expert_recency.fill_(-1)
        self.fetch_credit.zero_()
        self.split_stats.zero_()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        # a rebuild is a cold start for the cache; carrying pre-rebuild hit/miss counts over would skew every post-rebuild stats report
        self.lru_stats.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()
        self.decode_freq.zero_()
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self._hit_d2d_fallback_logged = False  # geometry changed; re-log if still unusable
        # 5. Re-evaluate prefill overlap against the new size.
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning(
                f"Disabling MoE prefill overlap on rebuild: cache_size {cache_size} "
                f"cannot hold two whole layers of experts (2*num_experts {2 * self.num_experts} slots of one layout)."
            )
            self.prefill_overlap = False
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def set_alphas(
        self, gate_up_alpha: torch.Tensor | None, down_alpha: torch.Tensor | None
    ) -> None:
        """Attach the marlin/b12x per-expert global scales (``[L*E]``, GPU resident).

        These are kernel-preprocessed scalars, far too small to bother offloading;
        the forward path looks them up per slot with :meth:`alphas_for_slots` /
        :meth:`alphas_for_layer` (pure device-side lookups, CUDA-graph safe).
        ``(None, None)`` is a no-op so callers can pass a format's (possibly
        absent) alphas through unconditionally.
        """
        if gate_up_alpha is None and down_alpha is None:
            return
        assert gate_up_alpha is not None and down_alpha is not None
        total = self.num_layers * self.num_experts
        assert gate_up_alpha.shape == down_alpha.shape == (total,)
        self.gate_up_alpha = gate_up_alpha.to(self.device)
        self.down_alpha = down_alpha.to(self.device)

    def set_cpu_executor(self, executor) -> None:
        """Attach the CPU MoE executor (``decode_target`` in {"cpu", "hybrid"}, or
        ``verify_cpu`` for MTP-verify-only CPU experts).

        The executor owns the persistent worker pool, the pinned activation/result
        IO buffers, and the ``cudaLaunchHostFunc`` submit/sync plumbing. It reads
        experts straight from this cache's host ``bank_sources`` (no extra copy).
        """
        assert self.decode_target in ("cpu", "hybrid") or self.verify_cpu, (
            "set_cpu_executor requires decode_target in {'cpu','hybrid'} or verify_cpu"
        )
        self.cpu_executor = executor

    def is_cpu_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id`` decodes on the CPU executor (vs the GPU offload path)."""
        return layer_id in self.cpu_layer_ids and layer_id not in self.locked_hybrid

    def is_unpinned_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id``'s host banks have no device address (LOCKED/PAGEABLE): the GPU slot-gather paths cannot serve it.
        ``copy_missing`` takes the whole-layer pageable branch, which presumes materialize's position == expert id; a locked_hybrid layer's decode fetches go through ``locked_fetch`` instead."""
        return layer_id in self._unpinned_layers

    def alphas_for_slots(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-slot global scales for a decode call, or ``None`` when the format
        keeps no GPU-resident alphas (bf16 / triton-nvfp4). Slots of other layers
        yield garbage values, but only slots routed to -- and those belong to
        ``layer_id`` -- are ever read by the grouped GEMM."""
        if self.gate_up_alpha is None:
            return None
        id_of_slot, _ = self.pool_state(layer_id)
        idx = layer_id * self.num_experts + (
            id_of_slot.clamp(min=0).long() % self.num_experts
        )
        return self.gate_up_alpha[idx], self.down_alpha[idx]

    def alphas_for_layer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Global scales for a full-layer prefill (overlap or materialize), where
        position == expert id (contiguous slices, no gather); ``None`` when the
        format keeps no GPU-resident alphas."""
        if self.gate_up_alpha is None:
            return None
        lo = layer_id * self.num_experts
        hi = lo + self.num_experts
        return self.gate_up_alpha[lo:hi], self.down_alpha[lo:hi]

    def _init_prefill_overlap_buffers(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # the double buffers are the staging views (_slice_pools), on top of the first pools' slots
        if self.device.type == "cuda":
            self.prefill_copy_stream = torch.cuda.Stream(device=self.device)
            self.prefill_ready_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_release_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_begin_event = torch.cuda.Event()
        if self.prefill_hit_d2d and self.device.type == "cuda":
            self._prefill_slot_snapshot = torch.empty(
                (self.num_layers, self.num_experts), dtype=torch.int32, pin_memory=True
            )
            self._prefill_snapshot_np = self._prefill_slot_snapshot.numpy()
            self._prefill_hit_dst = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_src = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_num = torch.zeros((1,), dtype=torch.int64, device=self.device)
            from freetoken.kernel.fast_index_copy import build_fast_index_copy_multi

            # the hit gather's grid is used nowhere else: without this its compile (seconds on
            # a cold build cache) lands in the first long prompt
            build_fast_index_copy_multi(blocks_per_bank=_HIT_GATHER_BLOCKS)

    def _invalidate_prefill_buffer(self, buffer_id: int, layer_id: int) -> None:
        """Take buffer ``buffer_id``'s slots for staging ``layer_id``."""
        slots = self._inval[buffer_id]
        old_ids = self.id_of_slot[slots]
        self.slot_for_id.view(-1)[old_ids[old_ids >= 0].long()] = -1
        self.id_of_slot[slots] = -1
        # usage=0 makes these slots the oldest, so the argmin(usage) victim selection in
        # ensure_experts evicts them first.
        self.usage[slots] = 0
        self._stage_dirty[buffer_id] = True
        # the pad may hold rows of a wider layout or of a pool
        for tail in self._stage_tails[self.layer_layout[layer_id]][buffer_id]:
            tail.zero_()

    def begin_prefill(self) -> None:
        if not self.prefill_overlap:
            return
        if self._per_pool_banks:
            el = self._elastic_vram()
            if el is not None:
                el.acquire_stage(2)
        self._evacuate_prefill_buffers()
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        if self.prefill_copy_stream is not None:
            # Fence this prefill's copy-stream work behind everything already enqueued
            # on the compute stream. The release/ready events only order against the
            # *previous prefill*; under overlap scheduling a new prefill can be enqueued
            # while the preceding decode batch is still running, and that decode may
            # have loaded experts into the slots the buffers borrow -- without this
            # fence the first prefetch would stomp bytes a running GEMM is reading.
            self.prefill_begin_event.record(torch.cuda.current_stream(self.device))
            self.prefill_copy_stream.wait_event(self.prefill_begin_event)
        self._prefill_hit_d2d_active = self.prefill_hit_d2d and self._hit_d2d_usable()
        if self._prefill_hit_d2d_active:
            # The copy stream is fenced behind the previous decode, so the snapshot
            # observes its final slot map; one host sync per chunk, then per-layer
            # classification is pure host math.
            with torch.cuda.stream(self.prefill_copy_stream):
                self._prefill_slot_snapshot.copy_(self.slot_for_id, non_blocking=True)
                if self.pooled:
                    E = self.num_experts
                    if len(self._pool_host_cells) == 1:
                        self._prefill_row_snapshot.copy_(self._pool_host_cells[0].host_row, non_blocking=True)
                    else:
                        snap_2d = self._prefill_row_snapshot.view(self.num_layers, E)
                        for hc in self._pool_host_cells:
                            hr_2d = hc.host_row.view(len(hc.layers), E)
                            for loc, l in enumerate(hc.layers):
                                snap_2d[l].copy_(hr_2d[loc], non_blocking=True)
            self.prefill_copy_stream.synchronize()

    def prefetch_prefill_layer(self, layer_id: int) -> None:
        if not self.prefill_overlap or layer_id >= self.num_layers:
            return
        if layer_id < 0:
            raise ValueError(f"Invalid prefill layer id: {layer_id}")

        assert self.banks and self._stage_views

        buffer_id = layer_id % 2
        if self._prefill_buffer_layer[buffer_id] == layer_id:
            return
        if self._prefill_buffer_layer[buffer_id] is not None:
            assert self._prefill_buffer_released[buffer_id], (
                "Prefill overlap buffer is being reused before release"
            )

        def copy() -> None:
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, buffer_id)):
                view.copy_(per_layer[layer_id], non_blocking=True)

        if self.pooled and not self._prefill_hit_d2d_active:
            raise RuntimeError("a streamed layer needs the hit-D2D split: VRAM-only experts have no host copy")
        if self._prefill_hit_d2d_active:
            self._prefetch_split(layer_id, buffer_id)
        elif self.prefill_copy_stream is None:
            copy()
        else:
            with torch.cuda.stream(self.prefill_copy_stream):
                if self._prefill_buffer_has_release_event[buffer_id]:
                    self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
                copy()
                self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

        self._prefill_buffer_layer[buffer_id] = layer_id
        self._prefill_buffer_released[buffer_id] = False

    def _hit_d2d_usable(self) -> bool:
        """Whether the hit-D2D split can serve this prefill; logs the first fallback.

        The flag is an auto-fallback optional: any unusable condition must degrade
        to the legacy full-layer copy AND say so once in the server log, so a
        configuration that silently runs the legacy path is visible.
        """
        from freetoken.kernel.fast_index_copy import _skip_fast_index_copy_enabled

        if self._prefill_slot_snapshot is None or self.prefill_copy_stream is None:
            reason = "prefill overlap buffers are not initialized for this device"
        elif _skip_fast_index_copy_enabled():
            reason = "FREETOKEN_SKIP_FAST_INDEX_COPY is set (the hit gather would be a no-op)"
        elif not self._copy_fused_ok:
            reason = "the fused copy plan is unavailable (bank alignment or FREETOKEN_FUSED_COPY=0)"
        elif all(stable >= s for stable, s in zip(self._pool_stable_from, self.pool_sizes)):
            reason = (
                f"cache_size {self.cache_size} leaves no hit region "
                f"(every slot lies under the prefill staging buffers of {2 * self.num_experts} experts)"
            )
        elif not self._resolve_batch_memcpy():
            reason = "batch memcpy is unavailable"  # resolve logged the specifics
        else:
            return True
        if not self._hit_d2d_fallback_logged:
            logger.warning(
                f"MoE prefill hit-D2D requested but unavailable ({reason}); "
                "falling back to full-layer copies"
            )
            self._hit_d2d_fallback_logged = True
        return False

    def _resolve_batch_memcpy(self) -> bool:
        if self._batch_memcpy is None:
            try:
                from freetoken.kernel.batch_memcpy import load_batch_memcpy

                self._batch_memcpy = load_batch_memcpy()
            except Exception as exc:  # noqa: BLE001 -- any build/runtime gap => legacy path
                logger.warning(f"MoE prefill hit-D2D disabled ({exc}); using full-layer copies")
                self._batch_memcpy = False
        return self._batch_memcpy is not False

    def _prefetch_split(self, layer_id: int, buffer_id: int) -> None:
        """Hit/miss-split prefetch of one expert layer into the double buffer.

        Resident experts are gathered cache -> buffer on the CURRENT stream, fully
        device-side: a one-launch compaction reads the LIVE slot_for_id row into
        fixed-shape gather indices (no host round trip), then fast_index_copy_multi
        moves the rows. Serializing the gather before this layer's GEMMs costs its
        plain duration instead of nondeterministic SM contention. Misses cross
        PCIe as ONE batch memcpy of coalesced expert-id runs on the copy
        stream (with host cells: of each miss's cell, from the chunk's snapshot of
        ``host_row``; no fetch moves a cell inside a streamed chunk), under the
        existing release/ready event discipline; its host-built
        run list comes from the begin-of-chunk snapshot because the batch API
        takes HOST pointer arrays. Live-vs-snapshot cannot disagree: the only
        chunk-internal writer (buffer invalidation) rewrites slots already below
        the pool's staging threshold, and those slots (and -1) are misses on both sides
        -- the buffers own those slots, so their bytes are volatile within the
        chunk. Hit and miss row sets are disjoint, so the streams need no
        ordering against each other.
        """
        import numpy as np

        from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit
        from freetoken.moe.offload_kernels import prefill_hit_compact

        E = self.num_experts
        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]
        snap = self._prefill_snapshot_np[layer_id]
        hit_mask = snap >= self._pool_stable_from[pool]
        self.prefill_hit_rows += int(hit_mask.sum())
        self.prefill_total_rows += E
        if self._gather_feat_bytes[layout] is not None:
            prefill_hit_compact(self, layer_id)
            # blocks_per_bank=64 vs the PCIe-tuned default of 8: HBM D2D needs the
            # wider grid (~22 GB/s per 1024-thread block on H100).
            fast_index_copy_multi_jit(
                self._gather_stage_ptrs[layout][buffer_id],
                self._gather_pool_ptrs[pool],
                self._gather_feat_bytes[layout],
                self._prefill_hit_dst,
                self._prefill_hit_src,
                self._prefill_hit_num,
                blocks_per_bank=_HIT_GATHER_BLOCKS,
            )
        miss = np.nonzero(~hit_mask)[0]
        # where each miss is read from: its row of the layer's host bank, or with host cells the
        # cell its expert holds (a miss always has one: an expert without a host copy is cached)
        rows = self._prefill_rows_np[layer_id * E + miss].astype(np.int64) if self.pooled else miss
        with torch.cuda.stream(self.prefill_copy_stream):
            if self._prefill_buffer_has_release_event[buffer_id]:
                self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            if self.pooled:
                # one entry per cell: each is pinned on its own, and the driver rejects an entry
                # that spans two registrations
                starts, src_rows, lengths = miss, rows, np.ones_like(miss)
            elif miss.size:
                run_starts = np.concatenate(([0], np.nonzero(np.diff(miss) != 1)[0] + 1))
                starts = src_rows = miss[run_starts]
                lengths = np.diff(np.concatenate((run_starts, [miss.size])))
            dst, src, nbytes = [], [], []
            hc = self._host_cells(layer_id) if self.pooled else None
            for b, feat in enumerate(self._row_bytes[layout]):
                stage = self._copy_dst_ptrs_host[b] + buffer_id * self._stage_bytes[b]
                if feat == 0:
                    continue
                base = hc.pool_ptrs_host[b] if self.pooled else self._copy_src_ptrs_host[layer_id][b]
                h_stride = hc.host_strides_host[b] if self.pooled else feat
                if feat < _SMALL_BANK_FEAT_BYTES and not self.pooled:
                    # Whole layer as one entry, EVEN with zero misses: it keeps every
                    # batch entry above the driver's async floor and covers the hit
                    # rows the gather skips for these banks.
                    dst.append(stage)
                    src.append(base)
                    nbytes.append(E * feat)
                elif miss.size:
                    dst.append(stage + starts * feat)
                    src.append(base + src_rows * h_stride)
                    nbytes.append(lengths * feat)
            if dst:
                if self.pooled and miss.size:
                    bad = (rows < 0) | (rows >= hc.total)
                    if bad.any():
                        idx = int(np.nonzero(bad)[0][0])
                        raise RuntimeError(
                            f"_prefetch_split layer={layer_id} pool={pool} expert={int(miss[idx])} "
                            f"has invalid host_row={int(rows[idx])} (total={hc.total}, snap={int(snap[miss[idx]])}, "
                            f"stable_from={self._pool_stable_from[pool]})"
                        )
                    out_mask = hc._cell_out[rows]
                    if out_mask.any():
                        idx = int(np.nonzero(out_mask)[0][0])
                        raise RuntimeError(
                            f"_prefetch_split layer={layer_id} pool={pool} expert={int(miss[idx])} "
                            f"points to released host cell {int(rows[idx])}"
                        )
                flat = lambda parts: torch.from_numpy(np.concatenate([np.atleast_1d(x) for x in parts]).astype(np.int64))
                self._batch_memcpy(flat(dst), flat(src), flat(nbytes), torch.cuda.current_stream(self.device).cuda_stream)
            self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

    def wait_prefill_layer(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Full-layer ``[num_experts, ...]`` bank views for ``layer_id``, one per
        registered bank in registration order: bf16 ``(gate_up, down)``; nvfp4
        marlin/b12x ``(gate_up_packed, gate_up_scale, down_packed, down_scale)``;
        nvfp4 native adds the two global banks after each scale bank."""
        assert self.prefill_overlap
        assert self._stage_views
        self.prefetch_prefill_layer(layer_id)
        buffer_id = layer_id % 2
        assert self._prefill_buffer_layer[buffer_id] == layer_id
        if self.prefill_ready_events:
            torch.cuda.current_stream(self.device).wait_event(self.prefill_ready_events[buffer_id])
        return self.stage_views(layer_id, buffer_id)

    def release_prefill_layer(self, layer_id: int) -> None:
        if layer_id == self.num_layers - 1:
            if not self._per_pool_banks:
                # the staged slots were invalidated and nothing registers them within the forward, so their bytes are free to clear
                for b in range(2):
                    if self._stage_dirty[b]:
                        # staged rows left there may be shifted or of another quant, and kernels still read them: MMQ past a slot's last row, weight-0 routes on slot 0
                        for (_, cache), stage in zip(self.banks, self._stage_bytes):
                            cache.view(-1).view(torch.uint8)[b * stage : (b + 1) * stage].zero_()
                        self._stage_dirty[b] = False
        if not self.prefill_overlap:
            if layer_id == self.num_layers - 1 and self._per_pool_banks:
                el = self._elastic_vram()
                if el is not None:
                    el.release_stage()
            return
        buffer_id = layer_id % 2
        if self._prefill_buffer_layer[buffer_id] != layer_id:
            return
        if self.prefill_release_events:
            self.prefill_release_events[buffer_id].record(torch.cuda.current_stream(self.device))
            self._prefill_buffer_has_release_event[buffer_id] = True
        self._prefill_buffer_released[buffer_id] = True
        if layer_id == self.num_layers - 1 and self._per_pool_banks:
            el = self._elastic_vram()
            if el is not None:
                el.release_stage()

    def decode_copy_stream(self) -> torch.cuda.Stream:
        """The side stream decode's overlapped ``copy_missing`` runs on (one per cache)."""
        stream = getattr(self, "_decode_copy_stream", None)
        if stream is None:
            stream = self._decode_copy_stream = torch.cuda.Stream(device=self.device)
        return stream

    def ensure_experts(self, layer_id: int, expert_ids: torch.Tensor) -> None:
        from freetoken.moe.offload_kernels import ensure_experts

        if self.collect_decode_freq:
            # ``expert_ids`` still holds raw expert ids here (the kernel rewrites them to
            # slot ids in place), so snapshot the routing histogram before that happens.
            ids = expert_ids.reshape(-1).long()
            valid = ids >= 0
            if valid.any():
                v_ids = ids[valid]
                self.decode_freq[layer_id].scatter_add_(0, v_ids, torch.ones_like(v_ids))
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        self._pending_planned = ensure_experts(self, layer_id, expert_ids)

    def ensure_experts_hybrid(
        self, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor, clamp: bool = False
    ) -> HybridRoutes:
        """Capped-fetch LRU for the hybrid backend.

        Like :meth:`ensure_experts` but assigns slots to (and schedules copies for) at
        most ``hybrid_max_fetch`` -- or ``~hybrid_fetch_fraction * misses`` when the
        fraction is set -- of this step's missing experts; the overflow misses are
        left non-resident and ``expert_ids`` is rewritten to their cache slot (hit or
        freshly fetched) or ``-1`` (overflow -> compute on the CPU). ``num_indices`` holds
        the capped fetch count (for ``copy_missing``); ``num_missing_full`` the pre-cap
        miss count (for stats). All device-side / fixed-shape, so it is CUDA-graph safe.
        Returns the routes split between GPU and CPU (:class:`freetoken.moe.offload_kernels.HybridRoutes`)."""
        from freetoken.moe.offload_kernels import ensure_experts_hybrid

        if self.collect_decode_freq:
            ids = expert_ids.reshape(-1).long()
            valid = ids >= 0
            if valid.any():
                v_ids = ids[valid]
                self.decode_freq[layer_id].scatter_add_(0, v_ids, torch.ones_like(v_ids))
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        self._pending_planned = False
        fraction = self.hybrid_fetch_fraction[layer_id] if self.hybrid_fetch_fraction is not None else 0.0
        max_fetch, cap = self.hybrid_max_fetch, None
        if layer_id in self.locked_hybrid:
            # a locked layer fetches through the staging, so at most its rows per step
            (max_fetch, fraction), cap = self.locked_fetch.plan[layer_id], self.locked_fetch.max_fetch
        self._pending_fetch_cap = cap
        return ensure_experts_hybrid(self, layer_id, expert_ids, weights, max_fetch, fraction, clamp, cap)

    def ensure_experts_split(self, layer_id: int, expert_ids: torch.Tensor, topk_weights: torch.Tensor,
                             x: torch.Tensor, io: dict, verify: bool = False) -> None:
        """CPU-assisted decode: hits and a ``decode_fetch`` share of the misses get slots
        (``expert_ids`` -> slot ids, the fetched ones staged for ``copy_missing``), the other routes
        become -1 and their inputs land in the CPU executor's pinned buffers ``io``."""
        from freetoken.moe.offload_kernels import ensure_experts_split

        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        self._pending_planned = self.pooled
        ensure_experts_split(self, layer_id, expert_ids, topk_weights, x, io,
                             self.verify_fetch_q16 if verify else self.decode_fetch_q16)

    def decode_variants(self) -> tuple[bool, ...]:
        """The ``cpu_decode_on`` settings decode graphs are captured for: both while the share is
        tuned at runtime (a re-capture is not safe at TP=2), else the current one."""
        if self.cpu_decode is not None and self.decode_fetch_tuned:
            return (True, False)
        return (self.cpu_decode_on,)

    def set_decode_fetch(self, fetch: float, part: str = "both") -> None:
        """CPU-assisted decode fetches this share of its misses over PCIe from the next step on;
        captured graphs follow, since the split kernel reads it from device memory. ``part``:
        decode steps, verify windows or both. Between forwards."""
        if not 0.0 <= fetch <= 1.0:
            raise ValueError(f"decode fetch share must be in [0, 1], got {fetch}")
        if part != "verify":
            self.decode_fetch = float(fetch)
            self.decode_fetch_q16.fill_(round(fetch * (1 << 16)))
        if part != "decode":
            self.verify_fetch_q16.fill_(round(fetch * (1 << 16)))
        self.fetch_credit.zero_()

    def ensure_experts_capped(self, layer_id: int, expert_ids: torch.Tensor, fetch_fraction: float,
                              counts: torch.Tensor | None = None) -> None:
        """``ensure_experts_hybrid`` with an explicit fetch share (hybrid routed prefill):
        ~``fetch_fraction`` of the misses get a slot and a copy, the rest become ``-1``.
        ``counts`` (tokens per entry of ``expert_ids``) makes the fetched misses the ones
        serving the most tokens, leaving the CPU the light ones."""
        from freetoken.moe.offload_kernels import ensure_experts_hybrid

        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        self._pending_planned = False
        max_fetch = self.num_experts if fetch_fraction > 0 else 0
        priority = None
        if counts is not None:
            if getattr(self, "_fetch_priority", None) is None:
                self._fetch_priority = torch.zeros_like(self.expert_recency)
            priority = self._fetch_priority
            priority[layer_id].zero_().index_copy_(0, expert_ids.view(-1).long(), counts.view(-1).long())
        # the prefill caller computes its CPU routes itself; the route weights are not read back
        weights = torch.zeros(expert_ids.shape, dtype=torch.float32, device=expert_ids.device)
        ensure_experts_hybrid(self, layer_id, expert_ids, weights, max_fetch, fetch_fraction, priority=priority)

    def demote_fetched(self, n: int | None = None) -> None:
        """Make the experts the last ``ensure_*`` call fetched the next victims after the empty
        slots. A prefill chunk routes to nearly every expert of every layer: stamped as recent,
        its fetches would push decode's whole working set out layer by layer, and decode, which
        fetches only its ``decode_fetch`` share of the misses, would take hundreds of tokens to
        win it back. Demoted, they evict each other, so a chunk costs decode about one layer's
        fetches. ``n``: the fetch count when the caller already has it on the host."""
        if n is None:
            n = int(self.num_indices[0])
        if n:
            # index_fill_, not ``usage[idx] = PREFILL_USAGE``: a Python-scalar setitem copies the
            # value from pageable host memory, which blocks the host until the stream drains --
            # here until the PCIe fetch lands, holding back the CPU half of a hybrid prefill.
            usage = (
                self._pool_usage[self.pool_of_layer[self._pending_src_layer]]
                if self._pending_src_layer is not None
                else self.usage
            )
            usage.index_fill_(0, self.evict_slots[:n].long(), PREFILL_USAGE)

    def materialize_layer(self, layer_id: int) -> None:
        from freetoken.moe.offload_kernels import materialize_layer

        if self._per_pool_banks:
            el = self._elastic_vram()
            if el is not None:
                el.acquire_stage(1)
        self._pending_src_layer = layer_id
        self._pending_whole_layer = True
        materialize_layer(self, layer_id)

    def warm_ensure(self) -> None:
        """Launch the ensure kernel once at its widest query (every expert of a layer: a routed extend dedups to
        at most that) and put every map back. The driver reserves local memory for a kernel's spills on its
        first launch and keeps it: ~600 MiB for the 512-wide variant on an RTX 3080. Elastic VRAM calls this
        before it sizes its pool, so a short prompt's first routed prefill does not take the VRAM later."""
        state = {
            name: t.clone() for name, t in vars(self).items()
            if isinstance(t, torch.Tensor) and t.is_cuda and t.nbytes <= 64 << 20
        }
        for p, act_p in enumerate(self.pool_active_slots):
            layer_id = self.pool_of_layer.index(p)
            ids = torch.arange(min(self.num_experts, act_p), dtype=torch.int32, device=self.device)
            self.ensure_experts(layer_id, ids)
        torch.cuda.synchronize(self.device)
        for name, t in state.items():
            getattr(self, name).copy_(t)
        self._pending_src_layer = None
        self._pending_planned = False

    def reset(self) -> None:
        from freetoken.moe.offload_kernels import reset_cache

        reset_cache(self)
        self._apply_fence()  # reset_cache zeroes every slot's usage, inactive ones included
        if self.pooled:
            self._seat_vram_only()
        # Per-expert recency is not cache_size-shaped, so reset_cache leaves it alone; wipe
        # it here so a new sequence starts with cold hybrid fetch priorities.
        self.expert_recency.fill_(-1)
        self.fetch_credit.zero_()

    def _apply_fence(self) -> None:
        for p, (act_p, cap_p) in enumerate(zip(self.pool_active_slots, self.pool_sizes)):
            if act_p < cap_p:
                self._pool_usage[p][act_p:].fill_(FENCE_USAGE)

    def bank_row_bytes(self) -> dict[str, int]:
        """Bytes of one slot's row in each bank cache."""
        if self._per_pool_banks:
            return {
                name: self._row_bytes[0][k]
                for k, name in enumerate(self.bank_schema)
            }
        return {
            name: math.prod(cache.shape[1:]) * cache.element_size()
            for name, cache in self.bank_caches.items()
        }

    def shrink_active(self, n: int | list[int]) -> int:
        """Retire slots ``[n, active_slots)`` (or per-pool ``[n[p], pool_active_slots[p])``)
        and return how many experts moved down."""
        targets = [n] if isinstance(n, int) else list(n)
        assert len(targets) == len(self.pool_sizes)
        if len(targets) == 1 and not self._per_pool_banks:
            old = self.pool_active_slots[0]
            target = targets[0]
            floor = 2 * self.num_experts if self.prefill_overlap else self.num_experts
            assert floor <= target <= old, f"cannot shrink {old} -> {target} slots (floor {floor})"
            if target == old:
                return 0
            flat = self.slot_for_id.view(-1)
            moved = 0
            if not self.pooled:
                moved = self._move_hotter(torch.arange(target, old, device=self.device),
                                          torch.arange(target, device=self.device))
            else:
                moved = self._shrink_pool(0, target, old, flat)
                self._sync_single_pool_aliases(self._pool_host_cells[0])
            tail_ids = self.id_of_slot[target:old]
            flat[tail_ids[tail_ids >= 0].long()] = -1
            self.id_of_slot[target:old] = -1
            self.pool_active_slots[0] = target
            self.active_slots = target
            self._apply_fence()
            return moved

        flat = self.slot_for_id.view(-1)
        moved = 0
        for p, (target, old) in enumerate(zip(targets, self.pool_active_slots)):
            if target == old:
                continue
            assert 0 < target <= old, f"pool {p}: cannot shrink {old} -> {target}"
            moved += self._shrink_pool(p, target, old, flat)
            self.pool_active_slots[p] = target
        self.active_slots = sum(self.pool_active_slots)
        self._apply_fence()
        return moved

    def _shrink_pool(self, p: int, target: int, old: int, flat: torch.Tensor) -> int:
        id_of_slot, usage = self._pool_id_of_slot[p], self._pool_usage[p]
        if self.pooled:
            hc = self._pool_host_cells[p]
            first, end = hc.vram_only_first, hc.vram_only_end
            hc._trough = min(hc._trough, target)
            keep = max(target, end)
            ranged = torch.arange(first, min(end, keep), device=self.device)
            copies = torch.cat([torch.arange(first, device=self.device),
                                ranged[hc.vram_only_owner[ranged] < 0],
                                torch.arange(end, keep, device=self.device)])
            moved = self._move_hotter_pool(p, torch.arange(keep, old, device=self.device), copies)
            if target < end:
                moved += self._shrink_vram_only_range(target, hc)
            tail_ids = id_of_slot[target:old]
            flat[tail_ids[tail_ids >= 0].long()] = -1
            id_of_slot[target:old] = -1
            return moved
        src_pool = torch.arange(target, old, device=self.device)
        dst_pool = torch.arange(target, device=self.device)
        moved = self._move_hotter_pool(p, src_pool, dst_pool)
        tail_ids = id_of_slot[target:old]
        flat[tail_ids[tail_ids >= 0].long()] = -1
        id_of_slot[target:old] = -1
        return moved

    def _move_hotter_pool(self, p: int, src_pool: torch.Tensor, dst_pool: torch.Tensor) -> int:
        id_of_slot, usage = self._pool_id_of_slot[p], self._pool_usage[p]
        resident = src_pool[id_of_slot[src_pool] >= 0]
        if not resident.numel() or not dst_pool.numel():
            return 0
        k = min(int(resident.numel()), int(dst_pool.numel()))
        hot_use, hot_order = usage[resident].sort(descending=True)
        cold_use, cold_order = usage[dst_pool].sort()
        take = int((hot_use[:k] > cold_use[:k]).sum())
        if not take:
            return 0
        src, dst = resident[hot_order[:take]], dst_pool[cold_order[:take]]
        self._move_slots_pool(p, src, dst)
        return take

    def _move_slots_pool(self, p: int, src: torch.Tensor, dst: torch.Tensor) -> None:
        id_of_slot, usage = self._pool_id_of_slot[p], self._pool_usage[p]
        flat = self.slot_for_id.view(-1)
        for v in self._pool_bank_views[p]:
            if v.numel() == 0:
                continue
            rows = v.view(v.shape[0], -1).view(torch.uint8)
            for i in range(0, src.numel(), 64):
                rows[dst[i : i + 64]] = rows[src[i : i + 64]]
        dst_old = id_of_slot[dst]
        flat[dst_old[dst_old >= 0].long()] = -1
        src_ids = id_of_slot[src]
        id_of_slot[dst] = src_ids
        usage[dst] = usage[src]
        flat[src_ids.long()] = dst.to(torch.int32)
        id_of_slot.index_fill_(0, src, -1)
        usage.index_fill_(0, src, 0)
        if self.pooled:
            hc = self._pool_host_cells[p]
            hc.vram_only_owner[dst] = hc.vram_only_owner[src]
            hc.vram_only_owner.index_fill_(0, src, -1)

    def _shrink_vram_only_range(self, n: int, hc: "_PoolHostCells | None" = None) -> int:
        if hc is None:
            hc = self._pool_host_cells[0]
        p = hc.pool_id
        first, end, dev = hc.vram_only_first, hc.vram_only_end, self.device
        retired, kept = torch.arange(n, end, device=dev), torch.arange(first, n, device=dev)
        held = kept[hc.vram_only_owner[kept] < 0]
        moved = self._move_hotter_pool(p, retired, held)
        id_of_slot, usage = self._pool_id_of_slot[p], self._pool_usage[p]
        left = retired[hc.vram_only_owner[retired] >= 0]
        held_after = kept[hc.vram_only_owner[kept] < 0]
        k = min(int(left.numel()), int(held_after.numel()))
        if k:
            src = left[usage[left].argsort(descending=True)[:k]]
            dst = held_after[usage[held_after].argsort()[:k]]
            self._move_slots_pool(p, src, dst)
            moved += k
        left = retired[hc.vram_only_owner[retired] >= 0]
        if left.numel():
            kept_vo = kept[hc.vram_only_owner[kept] >= 0]
            resident = left[id_of_slot[left] >= 0]
            take = 0
            src = resident[:0]
            dst = kept_vo[:0]
            if resident.numel() and kept_vo.numel():
                kk = min(int(resident.numel()), int(kept_vo.numel()))
                hot_use, hot_order = usage[resident].sort(descending=True)
                cold_use, cold_order = usage[kept_vo].sort()
                take = int((hot_use[:kk] > cold_use[:kk]).sum())
                src, dst = resident[hot_order[:take]], kept_vo[cold_order[:take]]
            leaving = torch.ones(end, dtype=torch.bool, device=dev)
            leaving[src] = False
            self._store_to_host(torch.cat([dst, left[leaving[left]]]), hc=hc)
            if src.numel():
                self._move_slots_pool(p, src, dst)
            moved += int(src.numel())
        self._set_vram_only_end(n, hc)
        return moved

    def _hotter_pairs(self, src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The residents of slots ``src`` that are more recently used than slots of ``dst``,
        hottest first, paired with the coldest of those."""
        resident = src[self.id_of_slot[src] >= 0]
        if not resident.numel() or not dst.numel():
            return resident[:0], dst[:0]
        k = min(int(resident.numel()), int(dst.numel()))
        hot_use, hot_order = self.usage[resident].sort(descending=True)
        cold_use, cold_order = self.usage[dst].sort()
        # hot descends and cold ascends, so the profitable pairs are a prefix
        take = int((hot_use[:k] > cold_use[:k]).sum())
        return resident[hot_order[:take]], dst[cold_order[:take]]

    def _move_hotter(self, src: torch.Tensor, dst: torch.Tensor) -> int:
        src, dst = self._hotter_pairs(src, dst)
        if src.numel():
            self._move_slots(src, dst)
        return int(src.numel())

    def _move_slots(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Copy the experts in slots ``src`` over slots ``dst`` (disjoint), evicting what ``dst``
        held and leaving ``src`` empty; usage stamps move with the experts. Device to device:
        with host cells the caller has seen to the host side of both."""
        flat = self.slot_for_id.view(-1)
        for _, cache in self.banks:
            rows = cache.view(cache.shape[0], -1).view(torch.uint8)
            for i in range(0, src.numel(), 64):  # bound the gather temporary
                rows[dst[i : i + 64]] = rows[src[i : i + 64]]
        dst_old = self.id_of_slot[dst]
        flat[dst_old[dst_old >= 0].long()] = -1
        src_ids = self.id_of_slot[src]
        self.id_of_slot[dst] = src_ids
        self.usage[dst] = self.usage[src]
        flat[src_ids.long()] = dst.to(torch.int32)
        self.id_of_slot.index_fill_(0, src, -1)
        self.usage.index_fill_(0, src, 0)
        if self.pooled:
            self.vram_only_owner[dst] = self.vram_only_owner[src]
            self.vram_only_owner.index_fill_(0, src, -1)

    def _evacuate_prefill_buffers(self) -> int:
        """Before a streamed chunk overwrites slots ``[0, 2E)`` with its double buffers: move the
        experts there that are hotter than the coldest ones above ``2E`` up over those, so the chunk
        evicts the coldest ``2E`` experts of the cache rather than whatever sits in the buffer
        range -- after a prefill decode refills the empty buffer slots first, so without this the
        next chunk would evict exactly decode's most recent fetches. Device to device; with host
        cells a mover that displaces a VRAM-only expert leaves its cell to it, stored there first.
        Returns how many moved."""
        lo, hi = 2 * self.num_experts, self.active_slots
        if hi <= lo or not self.banks:
            return 0
        if self._raw_banks or len(self.pool_sizes) > 1 or len(self.layouts) > 1:
            # slots [0, 2E) are the staging buffers only for one pool of one layout (FlashML's slot
            # pools stage on top of every pool's first rows); there the chunk evicts as it falls
            return 0
        src, dst = self._hotter_pairs(torch.arange(lo, device=self.device),
                                      torch.arange(lo, hi, device=self.device))
        if not src.numel():
            return 0
        if self.pooled:
            held = self.vram_only_owner[dst] >= 0
            movers = self.id_of_slot[src[held]].long()
            cells = self.host_row[movers]
            self._store(dst[held], cells)
            self.host_row[self.vram_only_owner[dst[held]].long()] = cells
            self.host_row[movers] = -1
        self._move_slots(src, dst)
        if self.pooled:
            self.vram_only_owner[dst[held]] = movers.to(torch.int32)
        return int(src.numel())

    def grow_active(self, n: int | list[int]) -> None:
        """Open slots ``[active_slots, n)`` as empty, first-to-fill LRU slots. The caller maps
        their rows first."""
        targets = [n] if isinstance(n, int) else list(n)
        assert len(targets) == len(self.pool_sizes)
        for p, (target, old, cap) in enumerate(zip(targets, self.pool_active_slots, self.pool_sizes)):
            assert old <= target <= cap, (p, old, target, cap)
            if target > old:
                self._pool_usage[p][old:target] = 0
                self.pool_active_slots[p] = target
        self.active_slots = sum(self.pool_active_slots)

    def reset_stats(self) -> None:
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.lru_stats.zero_()
        self.split_stats.zero_()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()

    def record_decode_stats(self, layer_id: int) -> None:
        """No-op: ``ensure_experts`` accumulates into ``lru_stats`` inside its own launch.

        Kept so the hybrid and non-hybrid call sites stay symmetric. The previous version
        was eight torch ops per layer per step, all captured into the decode graph.
        """

    def decode_miss_stats(self) -> dict:
        fetched = int(self.stat_fetched.item())
        if self.decode_target == "hybrid":
            active = int(self.stat_active.item())
            missing = int(self.stat_missing.item())
            calls = int(self.stat_calls.item())
        elif self.cpu_decode is not None:
            # CPU-assisted decode: the split kernel's counters, plus the GPU path's (prefill-sized
            # extends that take the routed fetch)
            calls, active, missing, fetched = (int(x) for x in self.split_stats.sum(0))
        else:
            active, missing, calls = (int(x) for x in self.lru_stats.sum(0))
        return {
            "layer_calls": calls,
            "active_per_layer": (active / calls) if calls else 0.0,
            "missing_per_layer": (missing / calls) if calls else 0.0,
            "miss_rate": (missing / active) if active else 0.0,
            # hybrid: how the misses split between PCIe fetch (GPU) and CPU compute.
            "fetched_per_layer": (fetched / calls) if calls else 0.0,
            "cpu_per_layer": ((missing - fetched) / calls) if calls else 0.0,
            "fetch_rate": (fetched / missing) if missing else 0.0,
            # prefill hit-D2D split: expert rows served from the cache (D2D) vs all
            # rows prefetched into the double buffer since the last reset.
            "prefill_hit_rows": self.prefill_hit_rows,
            "prefill_rows": self.prefill_total_rows,
        }

    def decode_stats_line(self) -> str | None:
        """Decode stats since the last call by layer group (pinned, locked with slots, CPU-only), as one log line; zeroes the counters."""
        if self.decode_target == "hybrid":
            rows = torch.stack([self.stat_steps_layer, self.stat_active_layer, self.stat_missing_layer, self.stat_fetched_layer], 1).tolist()
        else:
            # offload copies every miss
            cols = self.lru_stats.t()
            rows = torch.stack([cols[Stat.CALLS], cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.MISS]], 1).tolist()
        self.reset_stats()
        groups = (("pinned", [l for l in range(self.num_layers) if l not in self.cpu_layer_ids]), ("locked", sorted(self.locked_hybrid)))
        parts = []
        for name, layers in groups:
            steps, active, missing, fetched = (sum(rows[l][k] for l in layers) for k in range(4))
            if steps and active:
                parts.append(
                    f"{name} {_layers(len(layers))}: hit {1 - missing / active:.1%}, per layer-step "
                    f"miss {missing / steps:.2f} fetch {fetched / steps:.2f} cpu {(missing - fetched) / steps:.2f}"
                )
        cpu_only = self.cpu_layer_ids - self.locked_hybrid
        if cpu_only:
            parts.append(f"cpu-only {_layers(len(cpu_only))}")
        return "MoE decode, " + "; ".join(parts) if parts else None

    def decode_miss_stats_per_layer(self) -> dict:
        """Per-MoE-layer realized decode stats for one (reset_stats-delimited) window.

        Requires ``collect_stats`` and the call sites passing ``layer_id``. Returns python
        lists indexed by MoE-layer id: missing/active experts per step and the realized
        miss_rate (missing/active) -- i.e. how cacheable each layer's routing actually was
        under the running LRU. Reads device tensors once (no per-step host sync)."""
        if self.decode_target == "hybrid":
            steps = self.stat_steps_layer.tolist()
            missing = self.stat_missing_layer.tolist()
            active = self.stat_active_layer.tolist()
        else:
            cols = self.lru_stats.t().tolist()
            active, missing, steps = cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.CALLS]
        fetched = self.stat_fetched_layer.tolist()
        per_layer = []
        for L in range(self.num_layers):
            s, m, a, f = steps[L], missing[L], active[L], fetched[L]
            per_layer.append({
                "layer": L,
                "pool": self.pool_of_layer[L],
                "pool_slots": self.pool_slots(L),
                "steps": s,
                "active_per_step": (a / s) if s else 0.0,
                "missing_per_step": (m / s) if s else 0.0,
                "miss_rate": (m / a) if a else 0.0,
                "fetched_per_step": (f / s) if s else 0.0,
            })
        return {"per_layer": per_layer}

    def decode_routing_stats(self) -> dict:
        """Per-layer decode routing concentration, for cache-skew analysis.

        Uses the histogram from ``collect_decode_freq``. The ``oracle_hit`` is the best a
        per-layer LRU holding ``cache_size/num_layers`` slots could achieve on the observed
        (stationary) routing distribution -- i.e. an upper bound on hit rate that depends
        purely on how skewed routing is, independent of any LRU/LFU dynamics.
        """
        freq = self.decode_freq.float()
        total = freq.sum(dim=1)
        valid = total > 0
        if int(valid.sum()) == 0:
            return {}
        slots_per_layer = self.active_slots / self.num_layers
        C = max(1, int(round(slots_per_layer)))
        sorted_f, _ = torch.sort(freq, dim=1, descending=True)
        oracle_hit = (sorted_f[:, :C].sum(dim=1)[valid] / total[valid]).mean().item()
        ws = (freq > 0).sum(dim=1).float()
        cdf = torch.cumsum(sorted_f, dim=1) / total.clamp(min=1).unsqueeze(1)
        cover90 = ((cdf < 0.9).sum(dim=1).float() + 1)[valid]
        p = freq / total.clamp(min=1).unsqueeze(1)
        ent = -(p * p.clamp(min=1e-12).log()).sum(dim=1)[valid]
        norm_ent = (ent / torch.log(torch.tensor(float(self.num_experts)))).mean().item()
        return {
            "slots_per_layer": slots_per_layer,
            "working_set_mean": ws[valid].mean().item(),
            "working_set_max": int(ws[valid].max().item()),
            "experts_for_90pct": cover90.mean().item(),
            "oracle_hit_at_slots": oracle_hit,
            "norm_entropy": norm_ent,
        }

    def copy_missing(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        layer_id = self._pending_src_layer
        assert layer_id is not None, "no staged misses (ensure_experts/materialize_layer first)"
        if self.pooled:
            if self._pending_whole_layer:
                raise RuntimeError("materialize_layer reloads a whole layer from host; VRAM-only experts have no host copy")
            self._exchange(self.evict_slots, self.src_indices, self.num_indices, layer_id,
                           planned=self._pending_planned)
            return
        if layer_id in self._unpinned_layers:
            if not self._pending_whole_layer:
                if layer_id in self.locked_hybrid:
                    self.locked_fetch.copy(self, layer_id)
                    return
                raise RuntimeError(
                    f"layer {layer_id} is unpinned: its only copy is the whole-layer "
                    f"pageable materialize (position == expert id); ensure_experts's "
                    f"LRU slot remap cannot be honored without a device alias"
                )
            # the only copy a non-pinned layer ever needs is the non-overlap prefill materialize, which schedules the whole layer into staging buffer 0 with position == expert id -- a plain synchronous pageable H2D copy
            # never CUDA-graph captured: prefill is not captured, and decode of an unpinned layer routes to the CPU executor or, locked_hybrid, to the staged fetch above
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, 0)):
                view.copy_(per_layer[layer_id])
            return
        # materialize stages rows of staging buffer 0; ensure stages slots local to the layer's pool
        whole = self._pending_whole_layer
        if self._copy_fused_ok:
            from freetoken.kernel.fast_index_copy import fast_index_copy_multi_jit

            # One launch copies the missing rows for every bank (instead of one launch per
            # bank). evict_slots/src_indices/num_indices are shared across banks;
            # src_indices holds layer-local expert rows, resolved against this layer's
            # source pointers (layer_id is a static int per captured graph node).
            fast_index_copy_multi_jit(
                self._copy_dst_ptrs if whole else self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[self.layer_layout[layer_id]],
                self.evict_slots,
                self.src_indices,
                self.num_indices,
                blocks_per_bank=self._copy_blocks_per_bank,
            )
            return

        from freetoken.kernel import fast_index_copy_jit

        views = self.stage_views(layer_id, 0) if whole else self.pool_bank_views(layer_id)
        for (per_layer, _), cache in zip(self.banks, views):
            if cache.numel() == 0:
                continue
            fast_index_copy_jit(
                cache,
                self.evict_slots,
                per_layer[layer_id],
                self.src_indices,
                self.num_indices,
            )


def _layers(n: int) -> str:
    return f"{n} layer" if n == 1 else f"{n} layers"


def iter_offload_moe_layers(model) -> Iterator:
    from freetoken.layers import OffloadMoELayer, iter_moe_layers

    return (layer for layer in iter_moe_layers(model) if isinstance(layer, OffloadMoELayer))


def attach_offload_moe_cache(model, cache: OffloadMoeCache) -> list:
    layers = list(iter_offload_moe_layers(model))
    for layer in layers:
        layer.offload_cache = cache
    return layers
