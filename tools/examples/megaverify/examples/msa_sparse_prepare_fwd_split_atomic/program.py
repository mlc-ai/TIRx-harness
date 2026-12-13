# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MSA sparse-attention forward split-slot preparation decomposed into Tasks; see records/msa_sparse_prepare_fwd_split_atomic/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.msa.sparse_prepare_fwd_split_atomic import (
    NUM_THREADS,
    SLOT_MASK,
    SLOT_SHIFT,
    SROW_FIELDS,
    WORK_FIELDS,
    atom_add_global_i32,
    bar_sync,
    ld_global_i32,
    ld_shared_i32,
    st_global_i32,
    st_shared_i32,
)

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD


@txl.kernel()
def _kernel(
    k2q_row_ptr: txl.Tensor((txl.int64(),), "int32"),
    k2q_q_indices: txl.Tensor((txl.int64(),), "int32"),
    scheduler_metadata: txl.Tensor((txl.int64(),), "int32"),
    work_count: txl.Tensor((txl.int64(),), "int32"),
    k2q_qsplit_indices: txl.Tensor((txl.int64(),), "int32"),
    split_counts: txl.Tensor((txl.int64(),), "int32"),
    cu_seqlens_q: txl.Tensor((txl.int64(),), "int32"),
    total_rows: "int32",
    num_batches: "int32",
    work_capacity: "int32",
    nnz_capacity: "int32",
    total_q: "int32",
    num_heads_kv: "int32",
    max_seqlen_q: "int32",
    topk: "int32",
):
    # CUDA TRANSCRIPTION START
    # sketch: static ABI/launch, one CTA per work item -> :445-446.
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=work_capacity, block=NUM_THREADS // 32 * 32))

    block = txl.cta_id()
    tidx = txl.thread_id()

    # sketch: the row published through shared memory -> :360-364, :448-450.
    # The source's struct is allocated from the dynamic pool, not a static
    # `__shared__` array; the export shows `.extern .shared __dynamic_shmem__0`.
    pool = txl.smem_pool()
    srow = pool.alloc((SROW_FIELDS,), "int32", align=16)
    launcher = mk.link()
    # One Task per CTA (work item): its threads share the row's edges, a stride of NUM_THREADS apart.
    task = mk.task("split", block)
    task.__enter__()
    first = txl.if_then_else(tidx == 0, 1, 0)
    # Thread 0 reads the work item's five fields, the others its head.
    mk.take(launcher, block, owns=(
        R(work_count[0:1]),
        R(scheduler_metadata[block * WORK_FIELDS : block * WORK_FIELDS + txl.if_then_else(tidx == 0, 5, 1)]),
        W(srow[0 : first * SROW_FIELDS]),
        ADD(split_counts[:]),
    ))

    # sketch: the oversized-grid early-out -> :447.  The grid is sized by the
    # work list's capacity because `work_count` is device-resident, so the tail
    # CTAs retire here.  It precedes every shared access, so the barrier below
    # is never reached by a partial CTA.
    with txl.if_(block < ld_global_i32(work_count, 0)), txl.then_():
        # sketch: the one metadata field every thread needs -> :451.
        work_base = block * WORK_FIELDS
        head_kv_idx = ld_global_i32(scheduler_metadata, work_base)

        # sketch: thread 0 publishes the row -> :457-461.  The compiler sinks
        # the other four metadata loads into this block, which is what makes
        # all three shared slots load-bearing rather than redundant.
        with txl.if_(tidx == 0), txl.then_():
            batch_idx_t0 = ld_global_i32(scheduler_metadata, work_base + 4)
            q_count_t0 = ld_global_i32(scheduler_metadata, work_base + 3)
            q_begin_t0 = ld_global_i32(scheduler_metadata, work_base + 2)
            row_linear_t0 = ld_global_i32(scheduler_metadata, work_base + 1)
            row_at = head_kv_idx * (total_rows + 1) + row_linear_t0
            mk.take(launcher, block, owns=R(k2q_row_ptr[row_at : row_at + 1]))
            row_base_t0 = ld_global_i32(k2q_row_ptr, head_kv_idx * (total_rows + 1) + row_linear_t0)
            st_shared_i32(srow, 0, row_base_t0 + q_begin_t0)
            st_shared_i32(srow, 1, q_count_t0)
            st_shared_i32(srow, 2, batch_idx_t0)

        # sketch: the only synchronization in the kernel -> :462.
        # Every thread of the Task reads thread 0's row after it: a barrier inside the Task (records/msa_sparse_prepare_fwd_split_atomic/plan.md).
        bar_sync()

        # sketch: everyone reads the row back -> :463-465.  `q_count` first: it
        # is the loop guard, and the export reads it first for that reason.
        row_count = ld_shared_i32(srow, 1)
        row_start = ld_shared_i32(srow, 0)
        batch_idx = ld_shared_i32(srow, 2)
        # The row's edges: their q indices and split slots, which the threads stride over.
        edges = head_kv_idx * nnz_capacity + row_start
        mk.take(launcher, block, owns=(
            R(k2q_q_indices[edges : edges + txl.max(row_count, 0)]),
            W(k2q_qsplit_indices[edges : edges + txl.max(row_count, 0)]),
            R(cu_seqlens_q[batch_idx : batch_idx + 1]),
        ))

        # sketch: lane-strided edge emission -> :466-481.
        qi = txl.local_scalar("int32", init=tidx)
        with txl.while_(qi < row_count):
            edge = row_start + qi
            q_idx = ld_global_i32(k2q_q_indices, head_kv_idx * nnz_capacity + edge)
            # sketch: the validity guard -> :470.  Well-formed input never takes
            # it -- a CSR row covers only filled entries -- but the guard exists
            # because the GPU index builder leaves its tail uninitialized and the
            # reference builder fills it with -1.
            with txl.if_(txl.And(q_idx >= 0, q_idx < max_seqlen_q)), txl.then_():
                # The address of `cu_seqlens_q[batch_idx]` is loop-invariant, but
                # the export re-loads the value every edge: the atomic's memory
                # clobber prevents hoisting it. The port leaves it in the body.
                q_abs = ld_global_i32(cu_seqlens_q, batch_idx) + q_idx
                split_slot = atom_add_global_i32(
                    split_counts, q_abs * num_heads_kv + head_kv_idx, txl.uint32(1)
                )
                # sketch: the capacity guard -> :477.  Signed compare against the
                # value the atomic returned; also unreachable on well-formed
                # input, where a (q_abs, head) group holds at most `topk` edges.
                with txl.if_(split_slot < topk), txl.then_():
                    st_global_i32(
                        k2q_qsplit_indices,
                        head_kv_idx * nnz_capacity + edge,
                        txl.bitwise_or(
                            q_idx,
                            txl.shift_left(txl.bitwise_and(split_slot, SLOT_MASK), SLOT_SHIFT),
                        ),
                    )
            txl.assign(qi, qi + NUM_THREADS)
    task.__exit__(None, None, None)


def get_kernel(*, backend_config=None, **config):
    """Return the TIRx specialization of `SparseAttentionPrepareFwdSplitAtomicSm100`.

    Nothing about a config reaches the kernel as a compile-time constant: the
    source's compile cache key is a bare string tuple (:496-498), so one binary
    serves every shape and all extents and scalars stay runtime arguments.
    """
    config.pop("label", None)
    return _kernel.func
