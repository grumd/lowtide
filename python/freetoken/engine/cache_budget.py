"""Pure GPU-memory budget policy shared by startup auto-sizing and runtime rebuild.

No torch/GPU side effects: every function here is integer/byte arithmetic over already-
measured quantities, so it is unit-testable without a device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from freetoken.utils import div_ceil

if TYPE_CHECKING:
    import torch


def layer_slot_bytes(sources: dict[str, "list[torch.Tensor]"]) -> list[int]:
    """Bytes one expert slot of each layer occupies on GPU: its row bytes summed over all banks.

    Each bank source is per-layer ``[num_experts, *row_shape]`` tensors and is
    already TP-sharded upstream, so the per-row byte count is the per-rank slot
    size.
    """
    # marlin/b12x gate_up/down alpha scales are fixed [L*E] residency (do not scale
    # with cache_size), so they are intentionally excluded from the per-slot growth term.
    # tensor[0].numel() is the per-row element count (one expert slot); see the matching
    # slot-byte idiom in kvcache/linear_state_pool.py and kvcache/dsv4/v4_pool.py.
    num_layers = len(next(iter(sources.values())))
    return [sum(t[l][0].numel() * t[l].element_size() for t in sources.values()) for l in range(num_layers)]


def expert_bytes_per_slot(sources: dict[str, "list[torch.Tensor]"]) -> int:
    """Bytes one expert slot occupies on GPU, rounded up to the mean over layers when their bank layouts differ."""
    per_layer = layer_slot_bytes(sources)
    return -(-sum(per_layer) // len(per_layer))


def net_cache_budget_bytes(
    memory_ratio: float, baseline_free: int, weights_bytes: int, fixed_cache_size: int
) -> int:
    """Net GPU bytes available for the MoE + KV pools: ``memory_ratio`` of the pre-model
    baseline minus weights and fixed (non-paged) cache. The ``(1-memory_ratio)`` remainder
    is the CUDA-graph/activation headroom. Single source of truth for startup auto-sizing
    and the runtime-rebuild fit check."""
    return int(memory_ratio * baseline_free) - weights_bytes - fixed_cache_size


def required_bytes(
    moe_cache_size: int, num_pages: int, per_expert_bytes: int, cache_per_page: int
) -> int:
    """GPU bytes a ``(moe_cache_size, num_pages)`` geometry occupies (MoE slots + KV pages)."""
    return moe_cache_size * per_expert_bytes + num_pages * cache_per_page


def plan_cache_budget(
    budget_bytes: int,
    per_expert_bytes: int,
    cache_per_page: int,
    num_experts: int,
    total_experts: int,
    prefill_overlap: bool,
    kv_reserve_pages: int,
    max_slots: int,
) -> tuple[int, int, bool]:
    """Split ``budget_bytes`` MoE-first into (moe_cache_size, num_pages, prefill_overlap).

    ``budget_bytes`` is the net pool for MoE cache + KV cache (caller already subtracted
    weights + fixed_cache_size; the (1-memory_ratio) remainder is the graph headroom).
    Experts greedily fill the budget after reserving ``kv_reserve_pages`` for KV, clamped
    to ``[floor, min(total_experts, max_slots)]`` (floor is ``2*num_experts`` when prefill
    overlap is feasible else ``num_experts``); KV pages take whatever remains.
    """
    assert per_expert_bytes > 0, "per_expert_bytes must be positive"
    assert cache_per_page > 0, "cache_per_page must be positive (owned-KV models unsupported here)"

    hi = min(total_experts, max_slots)
    # Prefill overlap borrows two full expert-layer buffers, so it needs >= 2*num_experts
    # slots; disable it (and lower the floor) if the cap cannot fit that.
    overlap = prefill_overlap and hi >= 2 * num_experts
    lo = 2 * num_experts if overlap else num_experts
    assert hi >= lo, f"slot cap {hi} below the minimum {lo} slots"

    kv_reserve_bytes = kv_reserve_pages * cache_per_page
    # MoE-priority: reserve KV first, then experts greedily take the remaining budget.
    raw = (budget_bytes - kv_reserve_bytes) // per_expert_bytes
    moe_cache_size = max(lo, min(raw, hi))
    # A tiny budget may have forced moe_cache_size below 2*num_experts even with overlap on.
    overlap = overlap and moe_cache_size >= 2 * num_experts

    remaining = budget_bytes - moe_cache_size * per_expert_bytes
    num_pages = max(remaining // cache_per_page, kv_reserve_pages)
    # A tiny budget can floor num_pages at kv_reserve_pages even when ``remaining`` is below
    # the reserve (or negative), yielding a plan that exceeds budget_bytes. Reject here so
    # --moe-cache-auto fails in arithmetic instead of OOMing in a later CUDA allocation.
    total = moe_cache_size * per_expert_bytes + num_pages * cache_per_page
    assert total <= budget_bytes, (
        f"cache budget too small: minimum plan (moe={moe_cache_size} slots, "
        f"kv={num_pages} pages) needs {total} B > budget {budget_bytes} B "
        "(raise memory_ratio, lower kv_reserve_tokens, or free GPU memory)"
    )
    assert num_pages > 1, "not enough memory for KV cache after MoE allocation"
    return moe_cache_size, num_pages, overlap


def resolve_moe_cache_auto(
    *,
    baseline_free: int,
    weights_bytes: int,
    memory_ratio: float,
    cache_per_page: int,
    fixed_cache_size: int,
    per_expert_bytes: int,
    num_experts: int,
    total_experts: int,
    prefill_overlap: bool,
    kv_reserve_tokens: int,
    page_size: int,
    max_slots: int | None = None,
) -> tuple[int, int, bool]:
    """Resolve --moe-cache-auto into (moe_cache_size, num_pages, prefill_overlap).

    ``max_slots`` is the expert kernel's addressable slot limit; the plan never exceeds it.

    Applies memory_ratio to the persisted pre-model baseline exactly once, then defers
    the MoE-vs-KV split to plan_cache_budget. The (1-memory_ratio) remainder is the
    CUDA-graph/activation headroom (not subtracted here).
    """
    budget_bytes = net_cache_budget_bytes(memory_ratio, baseline_free, weights_bytes, fixed_cache_size)
    max_slots = total_experts if max_slots is None else min(max_slots, total_experts)
    kv_reserve_pages = div_ceil(kv_reserve_tokens, page_size)
    return plan_cache_budget(
        budget_bytes=budget_bytes,
        per_expert_bytes=per_expert_bytes,
        cache_per_page=cache_per_page,
        num_experts=num_experts,
        total_experts=total_experts,
        prefill_overlap=prefill_overlap,
        kv_reserve_pages=kv_reserve_pages,
        max_slots=max_slots,
    )


# prefill activation VRAM per token of the chunk, beyond a 256 MiB base
PREFILL_BYTES_PER_TOKEN = 230 * 1024


def prefill_workspace(model_config) -> tuple[int, int]:
    """(base bytes, bytes per chunk token) of prefill activations over the idle footprint: the
    model's own measurement (``ModelConfig.prefill_workspace``), else the Qwen3.8 figures below."""
    measured = getattr(model_config, "prefill_workspace", None)
    return measured if measured is not None else (256 << 20, PREFILL_BYTES_PER_TOKEN)


def prefill_reserve_bytes(
    prefill_reserve_gb: float | None, chunk_tokens: int, workspace: tuple[int, int] | None = None
) -> int:
    """VRAM kept back for prefill activations under elastic VRAM. Auto: 256 MiB + 230 KiB per
    token of the prefill chunk it covers (--prefill-batch-min). Qwen3.8-Flash-Next FP4 prefills at 261k
    tokens of depth peaked 526 / 947 / 2030 MiB over the idle footprint with 2048 / 4096 / 8192-
    token chunks (RTX 3080, 2026-10-27), the same on one unsplit GPU as on each TP=2 rank."""
    if prefill_reserve_gb is not None:
        return int(prefill_reserve_gb * 2**30)
    base, per_token = workspace if workspace is not None else (256 << 20, PREFILL_BYTES_PER_TOKEN)
    return base + per_token * chunk_tokens


def kv_session_pages(config) -> int:
    """KV pages of every running request at full context: the most a KV pool that trades VRAM
    with the experts ever backs. The prefixes of finished conversations stay cached only in
    what the running requests leave free, so they never cost the experts more than that."""
    return max(1, config.max_running_req) * div_ceil(config.max_seq_len, config.page_size)


def plan_elastic_geometry(
    *,
    budget_bytes: int,
    per_expert_bytes: int,
    cache_per_page: int,
    num_experts: int,
    total_experts: int,
    prefill_overlap: bool,
    floor_slots: int,
    min_pages: int,
    max_slots: int | None = None,
    lendable_bytes: int = 0,
) -> tuple[int, int]:
    """Upper bounds (cap_slots, cap_pages) for elastic VRAM's virtual reservations.

    ``budget_bytes`` is free VRAM before the expert banks, minus the fixed pools, the prefill
    reserve and the keep-free margin; the CUDA graphs and allocator slack land later, so the
    pool the engine finally builds is a little smaller and these caps are never all reachable
    at once. Experts at most fill the budget beside ``min_pages`` of KV, plus
    ``lendable_bytes`` (the prefill reserve, lent to them during long decodes); KV at most
    fills the budget beside ``floor_slots`` experts.
    """
    hard_floor = 2 * num_experts if prefill_overlap else num_experts
    if floor_slots < hard_floor:
        raise ValueError(
            f"--expert-cache-min-slots {floor_slots} is below {hard_floor}: "
            + ("prefill streams two whole expert layers through the slot cache"
               if prefill_overlap else "a prefill materializes a whole expert layer")
        )
    hi = total_experts if max_slots is None else min(total_experts, max_slots)
    cap_slots = min(hi, (budget_bytes + lendable_bytes - min_pages * cache_per_page) // per_expert_bytes)
    if cap_slots < floor_slots:
        raise ValueError(
            f"elastic VRAM budget {budget_bytes / 2**30:.2f} GiB holds only {max(cap_slots, 0)} "
            f"expert slots beside {min_pages} KV pages; --expert-cache-min-slots is {floor_slots}"
        )
    cap_pages = (budget_bytes - floor_slots * per_expert_bytes) // cache_per_page
    assert cap_pages >= min_pages
    return int(cap_slots), int(cap_pages)


def plan_multi_pool_elastic_geometry(
    *,
    budget_bytes: int,
    pool_specs: list[tuple[int, int, int, int]],
    cache_per_page: int,
    min_pages: int,
    floor_slots_total: int,
    stage_bytes: int = 0,
    lendable_bytes: int = 0,
) -> tuple[list[int], list[int], int]:
    """Per-pool ``(pool_floors, pool_caps, cap_pages)`` for multi-pool elastic VRAM.

    ``pool_specs`` is ``[(num_layers, max_slots, slot_bytes, decode_min_slots), ...]``.
    ``stage_bytes`` is the on-demand prefill staging reservation (0 when staging aliases pool 0).
    """
    floors = [min(max_s, min_s) for _, max_s, _, min_s in pool_specs]
    max_total = sum(max_s for _, max_s, _, _ in pool_specs)
    target_floor = min(max_total, max(sum(floors), floor_slots_total))
    while sum(floors) < target_floor:
        open_ = [p for p, (_, max_s, _, _) in enumerate(pool_specs) if floors[p] < max_s]
        if not open_:
            break
        p = min(open_, key=lambda j: (floors[j] / max(1, pool_specs[j][0]), j))
        floors[p] += 1

    floor_bytes = sum(f * sb for f, (_, _, sb, _) in zip(floors, pool_specs))
    need_min = floor_bytes + stage_bytes + min_pages * cache_per_page
    if need_min > budget_bytes:
        raise ValueError(
            f"elastic VRAM budget {budget_bytes / 2**30:.2f} GiB cannot hold "
            f"{sum(floors)} floor expert slots ({floor_bytes / 2**30:.2f} GiB)"
            + (f" + {stage_bytes / 2**30:.2f} GiB prefill staging" if stage_bytes else "")
            + f" + {min_pages} KV pages"
        )

    avail = budget_bytes + lendable_bytes - min_pages * cache_per_page - stage_bytes
    caps = []
    for p, (_, max_s, sb, _) in enumerate(pool_specs):
        other_floors = floor_bytes - floors[p] * sb
        cap = min(max_s, max(floors[p], (avail - other_floors) // sb))
        caps.append(int(cap))
    cap_pages = (budget_bytes - floor_bytes - stage_bytes) // cache_per_page
    assert cap_pages >= min_pages
    return floors, caps, int(cap_pages)
