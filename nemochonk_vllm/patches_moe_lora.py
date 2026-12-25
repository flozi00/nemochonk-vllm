# SPDX-License-Identifier: Apache-2.0
"""64-bit pointer arithmetic patch for vLLM's fused MoE LoRA Triton kernels.

Under Data-Parallel + Expert-Parallel MoE (e.g. DP=2/4 with max_num_batched_tokens=32768
and topk=10, expert_hidden_dim=4096), AgRsAll2AllManager gathers M_full = DP * 32768
tokens onto every EP rank. Then M_full * topk * stride_xm = 655,360 * 4,096 = 2.68e9
(DP=2) or 5.37e9 (DP=4), overflowing signed 32-bit integer arithmetic when
`offs_token` (loaded from int32 `sorted_token_ids`) is multiplied by `stride_xm` or
`stride_om` in `_fused_moe_lora_one_shot_kernel` and `_get_token_offs`.
Promoting token/expert/lora indices to `tl.int64` prevents the wrap-around illegal
memory access while keeping all math identical.
"""

from __future__ import annotations

from typing import Callable

from vllm.triton_utils import tl, triton


@triton.jit
def _get_token_offs_int64(
    sorted_token_ids_ptr,
    lora_id,
    pid_m,
    offs,
    stride_tl,
    max_loras,
    num_valid_tokens,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    """Returns int64 token offsets to avoid int32 overflow in stride products."""
    if naive_block_assignment:
        return tl.where(offs == 0, pid_m, num_valid_tokens).to(tl.int64)
    else:
        lora_id_64 = lora_id.to(tl.int64)
        offs_token_id = pid_m.to(tl.int64) * BLOCK_SIZE_M + offs.to(tl.int64)
        token_ind = lora_id_64 * stride_tl + offs_token_id
        max_len = tl.full((), max_loras, tl.int64) * stride_tl
        return tl.load(
            sorted_token_ids_ptr + token_ind,
            token_ind < max_len,
            0,
        ).to(tl.int64)


@triton.heuristics({"EVEN_K": lambda args: args["K"] % args["BLOCK_K"] == 0})
@triton.jit
def _fused_moe_lora_one_shot_kernel_int64(
    # ---- pointers ----
    x_ptr,
    A_ptrs,
    B_ptrs,
    out_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    token_lora_mapping_ptr,
    lora_ids_ptr,
    adapter_enabled_ptr,
    row_map_ptr,
    # ---- dims ----
    N,
    K,
    num_valid_tokens,
    top_k_num,
    max_loras,
    # ---- strides ----
    stride_xm,
    stride_xk,
    stride_A_lora,
    stride_A_expert,
    stride_A_r,
    stride_A_k,
    stride_B_lora,
    stride_B_expert,
    stride_B_n,
    stride_B_r,
    stride_om,
    stride_on,
    stride_tl_,
    stride_el,
    # ---- scalar ----
    slice_n_offset,
    # ---- constexpr (set per call) ----
    token_mapping_factor: tl.constexpr,
    naive_block_assignment: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    actual_rank: tl.constexpr,
    NPID_FACTOR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
    HAS_ROW_MAP: tl.constexpr,
):
    pid_full = tl.program_id(axis=0)
    pid_m = pid_full // NPID_FACTOR
    pid_n_outer = pid_full % NPID_FACTOR
    slice_id = tl.program_id(axis=1)
    lora_idx = tl.program_id(axis=2)

    # Resolve lora_id.
    if naive_block_assignment:
        token_idx_for_lora = pid_m // top_k_num
        lora_id = tl.load(token_lora_mapping_ptr + token_idx_for_lora)
    else:
        lora_id = tl.load(lora_ids_ptr + lora_idx)
    if lora_id < 0:
        return
    if lora_id >= max_loras:
        return
    enabled = tl.load(adapter_enabled_ptr + lora_id)
    if enabled == 0:
        return

    if not naive_block_assignment:
        ntpp = tl.load(num_tokens_post_padded_ptr + lora_id)
        if pid_m * BLOCK_M >= ntpp:
            return

    lora_id_64 = lora_id.to(tl.int64)
    pid_m_64 = pid_m.to(tl.int64)

    # Resolve expert_id.
    if naive_block_assignment:
        expert_id = tl.load(expert_ids_ptr + pid_m_64)
    else:
        ind = lora_id_64 * stride_el + pid_m_64
        max_el = tl.full((), max_loras, tl.int64) * stride_el
        expert_id = tl.load(
            expert_ids_ptr + ind, mask=ind < max_el, other=-1
        )
    if expert_id < 0:
        return
    expert_id_64 = expert_id.to(tl.int64)

    # Compute offs_token (flat token ids) in int64 to avoid int32 overflow in
    # `offs_x_row * stride_xm` and `offs_out_row * stride_om` under DP+EP.
    offs = tl.arange(0, BLOCK_M).to(tl.int64)
    if naive_block_assignment:
        offs_token = tl.where(offs == 0, pid_m_64, num_valid_tokens).to(tl.int64)
    else:
        offs_token_id = pid_m_64 * BLOCK_M + offs
        token_ind = lora_id_64 * stride_tl_ + offs_token_id
        max_tl = tl.full((), max_loras, tl.int64) * stride_tl_
        offs_token = tl.load(
            sorted_token_ids_ptr + token_ind,
            mask=token_ind < max_tl,
            other=num_valid_tokens,
        ).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    if HAS_ROW_MAP:
        offs_out_row = tl.load(row_map_ptr + offs_token, mask=token_mask, other=-1).to(
            tl.int64
        )
        token_mask = token_mask & (offs_out_row >= 0)
        offs_x_row = (
            offs_out_row
            if MUL_ROUTED_WEIGHT
            else (offs_token // token_mapping_factor).to(tl.int64)
        )
    else:
        offs_out_row = offs_token
        offs_x_row = offs_token // token_mapping_factor

    if MUL_ROUTED_WEIGHT:
        moe_w = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(
            tl.float32
        )

    n_per_outer = tl.cdiv(N, NPID_FACTOR)
    n_lo = pid_n_outer * n_per_outer
    n_hi = tl.minimum((pid_n_outer + 1) * n_per_outer, N)
    if n_lo >= N:
        return

    cur_A_ptr = tl.load(A_ptrs + slice_id).to(tl.pointer_type(out_ptr.dtype.element_ty))
    cur_B_ptr = tl.load(B_ptrs + slice_id).to(tl.pointer_type(out_ptr.dtype.element_ty))

    A_base = cur_A_ptr + lora_id_64 * stride_A_lora + expert_id_64 * stride_A_expert
    B_base = cur_B_ptr + lora_id_64 * stride_B_lora + expert_id_64 * stride_B_expert

    offs_r = tl.arange(0, BLOCK_R)
    rank_mask = offs_r < actual_rank
    safe_offs_r = (
        offs_r if actual_rank == BLOCK_R else tl.where(rank_mask, offs_r, 0)
    ).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)

    x_ptrs = x_ptr + offs_x_row[:, None] * stride_xm + offs_k[None, :] * stride_xk
    a_ptrs = A_base + offs_k[:, None] * stride_A_k + safe_offs_r[None, :] * stride_A_r

    tmp = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    if EVEN_K:
        for _ in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0)
            a = tl.load(a_ptrs, mask=rank_mask[None, :], other=0.0)
            tmp += tl.dot(x, a)
            x_ptrs += BLOCK_K * stride_xk
            a_ptrs += BLOCK_K * stride_A_k
    else:
        for kb in range(0, K, BLOCK_K):
            k_remain = K - kb
            k_mask = offs_k < k_remain
            x = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            a = tl.load(a_ptrs, mask=k_mask[:, None] & rank_mask[None, :], other=0.0)
            tmp += tl.dot(x, a)
            x_ptrs += BLOCK_K * stride_xk
            a_ptrs += BLOCK_K * stride_A_k

    tmp_typed = tmp.to(out_ptr.dtype.element_ty)

    out_slice_base = out_ptr + slice_id.to(tl.int64) * slice_n_offset

    for n_start in range(n_lo, n_hi, BLOCK_N):
        offs_n = (n_start + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = (offs_n < N) & (offs_n < n_hi)

        b_ptrs = (
            B_base + safe_offs_r[:, None] * stride_B_r + offs_n[None, :] * stride_B_n
        )
        b = tl.load(b_ptrs, mask=rank_mask[:, None] & n_mask[None, :], other=0.0)

        acc = tl.dot(tmp_typed, b)
        if MUL_ROUTED_WEIGHT:
            acc = acc * moe_w[:, None]

        out_ptrs = (
            out_slice_base
            + offs_out_row[:, None] * stride_om
            + offs_n[None, :] * stride_on
        )
        out_mask = token_mask[:, None] & n_mask[None, :]
        if ADD_INPUTS:
            prev = tl.load(out_ptrs, mask=out_mask, other=0.0)
            tl.store(out_ptrs, prev + acc.to(out_ptr.dtype.element_ty), mask=out_mask)
        else:
            tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def _unwrap_triton_fn(obj: object) -> object:
    cur = obj
    while hasattr(cur, "fn"):
        cur = getattr(cur, "fn")
    return cur


def install_fused_moe_lora_int64_patch(anchor_fn: Callable[[object, str], None]) -> None:
    """Replace vLLM's int32-indexing fused MoE LoRA Triton kernels with int64-safe ones."""
    import vllm.lora.ops.triton_ops.fused_moe_lora_op as fml

    one_shot = getattr(fml, "_fused_moe_lora_one_shot_kernel", None)
    if one_shot is not None:
        target = _unwrap_triton_fn(one_shot)
        anchor_fn(target, "offs_out_row = offs_token")
        anchor_fn(target, "offs_x_row = offs_token // token_mapping_factor")
        fml._fused_moe_lora_one_shot_kernel = _fused_moe_lora_one_shot_kernel_int64

    get_offs = getattr(fml, "_get_token_offs", None)
    if get_offs is not None:
        target_offs = _unwrap_triton_fn(get_offs)
        anchor_fn(target_offs, "sorted_token_ids_ptr + token_ind")
        fml._get_token_offs = _get_token_offs_int64
