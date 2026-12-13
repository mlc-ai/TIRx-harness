# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Native TIRx SM100a recurrent Kimi Delta Attention (KDA) decode, every official shape.

This replaces the pinned `kda-decode-d128-t1-b128-h16-hv32` kernel with the
`colreg-clc-ring` frontier member of the 2026-09-13 multi-shape KDA-decode
optimization run. It covers all thirty official rows: tokens per sequence T = 1..6,
sequence counts N = 1..128, H = 16 query/key heads, HV in {16, 32} value heads
and K = V = 128 -- standard single-token decode, speculative decode with
per-token state checkpoints and acceptance semantics, and the T = 3 rows whose
gate is a runtime lower-bound sigmoid rather than a precomputed log-space g.

Four device programs sit behind one shape dispatch, chosen from T and N only:

* **colreg-persist** (T <= 5): a persistent register-resident recurrence. A unit
  is (sequence, value head, column slice of CPT rows); a persistent 4-warp CTA
  walks units and keeps the fp32 state of its CPT rows x 128 k in registers
  across all T tokens, with the register chunk permuted by the k-slice so
  quarter-warp shared accesses on the staging tiles are bank-conflict free.
  Every warp runs its phases autonomously and issues its own `cp.async.bulk`
  checkpoint store; CTA barriers remain only at unit boundaries.
* **deferred publication** (T = 6): the same compute path with checkpoint
  publication deferred, which wins on the longest speculative rows.
* **dynamic ticket scheduler** (T = 4 with N >= 64, T = 2 with N = 128): again
  the same compute path, but every item beyond a CTA's first is taken from a
  global counter two items ahead, so fast CTAs absorb the late second launch
  wave and the per-SM speed variance that leave a 6-12% finish spread under a
  static stride. Paired A/B on the server: T=4 N=128 -6.7..-7.6%, T=4 N=64
  -0.7..-2.3%, T=2 N=128 -0.2..-1.6%; T=5 and T=6 lose 3-6% with the same code
  and stay on the static kernels.
* **CLC unit ring** (T = 1, N in {8, 32, 64, 128}): the grid has one CTA per
  state unit but only the resident CTAs run, each obtaining its next unit by
  cancelling a not-yet-launched CTA with `clusterlaunchcontrol.try_cancel`. The
  response lands asynchronously on an mbarrier, so the next unit's bulk load is
  issued while the current one computes and no L2 atomic sits on the issue path;
  load balancing is done by hardware at unit granularity.

Every threshold is a function of the row's token and sequence counts, never of
input values.

Measured over the thirty official rows on one GB200 through the kcoral
benchmark server, candidate and baseline in the same run: **1.325x geometric
mean, with no row below parity**. The arithmetic is fp32 throughout and the only
approximations are the hardware `rsqrt.approx.ftz.f32` used for the contract's
q/k L2 normalization and `ex2.approx.ftz.f32` for the decay; there is no
polynomial exponential on this path.
"""

from typing import Any
from unittest import SkipTest

import torch

from tirx_kernels.runner import backend_config_key, cuda_target, resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R as PR, W as PW


def _commit_store(give, carry):
    """Close a bulk-store group: a give of the store link when a later occurrence waits for it (`carry`), else a
    plain commit, since the Task that committed it waits for it (a give and its take belong to different Tile
    occurrences, records/kda_decode_multishape/plan.md)."""
    import tirx_kernels.tirx_lite as txl

    if carry is True:
        give()
    elif carry is False:
        txl.ptx.cp.async_.bulk.commit_group()
    else:
        with txl.if_(carry):
            with txl.then_():
                give()
            with txl.else_():
                txl.ptx.cp.async_.bulk.commit_group()


def _make_base(*, backend_config=None):
    """KDA recurrent decode, family "colreg-persist" (v4, warp-autonomous phases): persistent register-resident recurrence.

    Unit = (sequence n, value head hv, column slice of CPT rows). A persistent CTA (4 warps)
    walks units u = cta, cta + num_main, ... . For each unit the fp32 state of its CPT rows x
    128 k stays in registers across all T tokens: lane (ks = lane & 7, cw = lane >> 3) holds
    k-slice [16 ks, 16 ks + 16) of the J = CPT / 16 rows v = warp * CPT/4 + j * 4 + cw, with
    register chunk c holding k-chunk c ^ (ks >> 2) so quarter-warp shared accesses are
    bank-conflict free on the plain row-major staging tiles.

    Pipeline per unit (tile A = input, tiles B/C = checkpoint staging):
      1. wait raw vectors (TMA-prefetched during the previous unit) -> preprocess into the
         per-phase vector table; then issue the raw-vector prefetch of the next unit.
      2. wait the state tile (TMA-prefetched during the previous unit) -> registers; then
         issue the next unit's state load into tile A.
      3. phase 0: S <- alpha_0 S ; d1 += k_0 S ; d2 += q_0 S ; reduce-scatter -> u_0, out_0.
      4. phase p: S <- S + k_{p-1} u_{p-1} (checkpoint p-1 packed to bf16 into a staging tile
         and written with cp.async.bulk), S <- alpha_p S, dots, reduce -> u_p, out_p.
      5. final update + checkpoint T-1.
    Within a unit every warp runs its phases autonomously: its rows are contiguous in the staging
    tile and in the pool slot, so lane 0 of each warp issues the warp's own cp.async.bulk checkpoint
    store after a warp-level sync; CTA barriers remain only at unit boundaries (vector table, tile A).
    Untouched pool slots (the harness poisons final_state before every check) are copied by the
    same persistent CTAs: after its recurrence units a CTA processes tile-sized copy units
    (TMA load into tile A, TMA store out), prefetched exactly like state loads. Each CTA resolves
    the pool slots of its copy units once at start with a warp-parallel ballot scan over the
    touched-slot flags (built in tile B from ssm_state_indices).
    """

    import torch

    import tirx_kernels.tirx_lite as txl
    import tvm_tirx

    D = 128
    LOG2E = 1.4426950408889634
    FULL = 0xFFFFFFFF
    _BULK_G2S = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    _BULK_S2G = "cp.async.bulk.global.shared::cta.bulk_group"
    FST = 64 * 8 + 8 * 4
    RAW_TOK_B = 4 * 256 + 16
    GATE_B = 512 + 16
    MAXC = 16
    MAXH = 6
    IDX_PRE = 8

    def _shfl_bfly(val_f32, xor):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.uint32(xor),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _shfl_idx(val_f32, src_lane):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.cast(src_lane, "uint32"),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _f2(a, b):
        return txl.cuda.make_float2(a, b)

    def _rng(name):
        """IKET range token (stripped by the production pipeline)."""
        token = txl.alloc_local([1], "uint32")
        txl.assign(token[0], txl.cuda.iket.range_start(name))
        return token

    def _rng_end(token):
        txl.cuda.iket.range_end(token[0])

    def build_kernel(
        *,
        T,
        H,
        HV,
        gate_lb,
        cpt,
        num_units,
        num_main,
        per_sm,
        copy_est=0,
        allreduce=None,
        bar_arrive=False,
        warp_auto=True,
        vec_split=True,
        nw=4,
        l2pf=False,
        backend_config=None,
    ):
        assert D % cpt == 0 and cpt % (4 * nw) == 0, "each warp needs a multiple of 4 rows"
        G = HV // H
        NT = 32 * nw
        rows_per_warp = cpt // nw
        J = rows_per_warp // 4
        M = 2 * J
        R = max(1, M // 8)
        split = D // cpt
        tile_elems = cpt * D
        tile_bytes = tile_elems * 2
        raw_bytes = T * RAW_TOK_B + (GATE_B if gate_lb else 0)
        raw_elems = raw_bytes // 2
        nphase = T + 1
        load_piece = min(tile_bytes, 16384)
        assert tile_bytes % load_piece == 0
        n_pieces = tile_bytes // load_piece
        num_ctas = num_main
        pmax = tile_bytes // 4
        spec = T > 1
        DCU = HV * split
        if allreduce is None:
            allreduce = J <= 2
        if num_main > num_units:
            hole_base0 = num_units
        else:
            hole_base0 = num_units % num_main
        hole_cnt0 = num_main - hole_base0

        if hole_cnt0 == 0 or copy_est > hole_cnt0 * max(MAXH, T + 1):
            hole_base0, hole_cnt0 = 0, num_main

        @txl.kernel()
        def kda_decode_persist(
            q: txl.Tensor((txl.int64(),), "bfloat16"),
            k: txl.Tensor((txl.int64(),), "bfloat16"),
            v: txl.Tensor((txl.int64(),), "bfloat16"),
            g: txl.Tensor((txl.int64(),), "bfloat16"),
            beta: txl.Tensor((txl.int64(),), "bfloat16"),
            a_log: txl.Tensor((txl.int64(),), "float32"),
            dt_bias: txl.Tensor((txl.int64(),), "float32"),
            state_in: txl.Tensor((txl.int64(),), "bfloat16"),
            state_out: txl.Tensor((txl.int64(),), "bfloat16"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            ssm_idx: txl.Tensor((txl.int64(),), "int32"),
            num_accepted: txl.Tensor((txl.int64(),), "int32"),
            scale: "float32",
            lower_bound: "float32",
            num_slots: "int32",
            num_seqs: "int32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=num_ctas, block=nw * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=per_sm),
                backend_config=backend_config,
            )

            cta = txl.cta_id()
            tid = txl.thread_id()
            warp = txl.warp_id()
            lane = txl.lane_id()
            smem = txl.smem_pool()
            tiles = smem.alloc((3 * tile_elems,), "bfloat16", align=1024)
            raw = smem.alloc((raw_elems,), "bfloat16", align=128)
            ftab = smem.alloc((nphase * FST,), "float32", align=16)
            vtab = smem.alloc((T * D,), "float32", align=16)
            svec = smem.alloc((2 * T + 2,), "float32", align=16)
            cpslots = smem.alloc((MAXC + 4,), "int32", align=16)
            bar_state = txl.MBarrier(smem, 1)
            bar_state.init(1)
            bar_vec = txl.MBarrier(smem, 1)
            bar_vec.init(nw if vec_split else 1)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.cta_sync()
            # MK links (records/kda_decode_multishape/plan.md): the launch, the vector and state TMA barriers, the checkpoint bulk-store groups.
            launch = mk.link()
            l_vec = mk.link(mk.contracts.Mbarrier, bar_vec)
            l_state = mk.link(mk.contracts.Mbarrier, bar_state)
            l_store = mk.link(mk.contracts.BulkGroup)
            l_slots = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)
            l_drain = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)

            def main_role():
                ks = lane & 7
                cw = lane >> 3
                nmain_me = txl.max((num_units - cta + num_main - 1) // num_main, txl.int32(0))
                ck = txl.local_scalar("int32", init=txl.int32(0))
                scount = txl.local_scalar("int32", init=txl.int32(0))
                vcount = txl.local_scalar("int32", init=txl.int32(0))
                slot0_next = txl.local_scalar("int32", init=txl.int32(0))
                acc_next = txl.local_scalar("int32", init=txl.int32(1))
                acc_next2 = txl.local_scalar("int32", init=txl.int32(1))
                slot0_next2 = txl.local_scalar("int32", init=txl.int32(0))

                def unit_coords(uu):
                    head = uu // split
                    part = uu % split
                    hv = head % HV
                    n = head // HV
                    return head, part, hv, n, hv // G

                def staging(tile, on, kind=PW):
                    """MK: the staging rows one checkpoint issuer stores (its warp's rows, or the whole tile); none
                    unless `on`."""
                    r0 = tile * tile_elems + (warp * rows_per_warp * D if warp_auto else 0)
                    size = rows_per_warp * D if warp_auto else tile_elems
                    return (kind(tiles[r0 : r0 + txl.if_then_else(on, size, 0)]),)

                def vec_pieces(uu, toks, gate):
                    """MK: the `raw` slices the TMAs of tokens `toks` (and of the gate parameters) write, and their sources."""
                    _, _, hv, n, h = unit_coords(uu)
                    dst, src = [], []
                    for t in toks:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        b0 = txl.cast(tok, "int64") * HV + hv
                        b0 = b0 - b0 % 8
                        rb = t * (RAW_TOK_B // 2)
                        dst.append(PW(raw[rb : rb + RAW_TOK_B // 2]))
                        src += [PR(q[qk_off : qk_off + D]), PR(k[qk_off : qk_off + D]), PR(g[vg_off : vg_off + D]),
                                PR(v[vg_off : vg_off + D]), PR(beta[b0 : b0 + 8])]
                    if gate:
                        gb = T * (RAW_TOK_B // 2)
                        dst.append(PW(raw[gb : gb + GATE_B // 2]))
                        src += [PR(dt_bias[h * D : h * D + D]), PR(a_log[h - h % 4 : h - h % 4 + 4])]
                    return tuple(dst), tuple(src)

                def issue_vec(uu, vid, first=False):
                    """Lane 0 of warp w: TMA-prefetch tokens t = w, w+4, ... of unit uu's raw q/k/g/v/beta into `raw`;
                    warp 0 also fetches the gate parameters. Each issuing lane arrives with its own byte count."""
                    _, _, hv, n, h = unit_coords(uu)
                    nwi = nw if vec_split else 1
                    for w in range(nwi):
                        toks = [t for t in range(T) if t % nwi == w]
                        nbytes = len(toks) * RAW_TOK_B + (
                            (GATE_B if gate_lb else 0) if w == 0 else 0
                        )
                        with txl.if_(warp == w), txl.then_():
                            dst, src = vec_pieces(uu, toks, gate_lb and w == 0)
                            mk.take(launch, vid, owns=src + (dst if first else ()))
                            mk.give(l_vec, vid, at=(0,), owns=(), completion="target", tx=nbytes)
                            for t in toks:
                                _issue_vec_token(n, hv, h, t)
                            if gate_lb and w == 0:
                                gb = T * (RAW_TOK_B // 2)
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb]),
                                    dt_bias.ptr_to([h * D]),
                                    txl.uint32(512),
                                    bar_vec.ptr_to([0]),
                                )
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb + 256]),
                                    a_log.ptr_to([h - (h % 4)]),
                                    txl.uint32(16),
                                    bar_vec.ptr_to([0]),
                                )
                            mk.give(l_vec, vid, at=(0,), owns=dst, completion="target")

                def _issue_vec_token(n, hv, h, t):
                    if True:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        rb = t * (RAW_TOK_B // 2)
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb]),
                            q.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 128]),
                            k.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 256]),
                            g.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 384]),
                            v.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        bidx = txl.cast(tok, "int64") * HV + hv
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 512]),
                            beta.ptr_to([bidx - (bidx % 8)]),
                            txl.uint32(16),
                            bar_vec.ptr_to([0]),
                        )

                def tile_load(tile, slot, hv, part):
                    """Thread 0: TMA load of cpt rows of (slot, hv) from initial_state into `tile` (no expect_tx)."""
                    src0 = (txl.cast(slot, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, slot, owns=(PR(state_in[src0 : src0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )

                hole_base = hole_base0
                hole_cnt = hole_cnt0

                def copy_coords(kc):
                    c = kc * hole_cnt + (cta - hole_base)
                    return (c % DCU) // split, c % split

                def issue_state(uu, slot0, sid, first=False):
                    """Thread 0: TMA load of the unit's state rows into tile A."""
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, sid, owns=(PR(state_in[s0 : s0 + tile_elems]),)
                            + ((PW(tiles[0:tile_elems]),) if first else ()))
                    mk.give(l_state, sid, at=(0,), owns=(), completion="target", tx=tile_bytes)
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )
                    mk.give(l_state, sid, at=(0,), owns=(PW(tiles[0:tile_elems]),), completion="target")

                def start_slot(uu, acc_val):
                    _, _, _, n, _ = unit_coords(uu)
                    if not spec:
                        return n
                    mk.take(launch, uu, owns=(PR(ssm_idx[n * T : n * T + T]),))
                    acc_c = txl.max(txl.min(acc_val, txl.int32(T)), txl.int32(1))
                    s = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(s, ssm_idx.ptr_to([n * T + acc_c - 1]))
                    return s

                def load_acc(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next, num_accepted.ptr_to([n]))

                def load_acc2(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next2, num_accepted.ptr_to([n]))

                def prefetch_l2(uu, slot0):
                    """Thread 0: pull the state rows of unit uu (two units ahead) into L2 so the later TMA load
                    does not queue behind the checkpoint write stream in DRAM."""
                    if not l2pf:
                        return
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, uu, owns=(PR(state_in[s0 : s0 + tile_elems]),))
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    txl.ptx["cp.async.bulk.prefetch.L2.global"](
                        state_in.ptr_to([src0]), txl.uint32(tile_bytes)
                    )

                ncopy_me = txl.local_scalar("int32", init=txl.int32(0))
                copy_armed = txl.local_scalar("int32", init=txl.int32(0))
                if spec:
                    idx_pre = txl.alloc_local((IDX_PRE,), "int32")
                    cnt = txl.local_scalar("int32", init=txl.int32(0))
                    ucnt = txl.local_scalar("int32")
                prologue = mk.task("prologue", cta)
                prologue.__enter__()
                if spec:
                    total_idx = num_seqs * T
                    mk.take(launch, cta, owns=(PR(ssm_idx[0:total_idx]),))
                    for i in range(IDX_PRE):
                        txl.assign(idx_pre[i], txl.int32(-1))
                        with txl.if_(i * NT + tid < total_idx), txl.then_():
                            txl.ptx.ld.global_.s32(idx_pre[i], ssm_idx.ptr_to([i * NT + tid]))

                with (
                    txl.if_((lane == 0) & (cta < num_units) & (vec_split or (warp == 0))),
                    txl.then_(),
                ):
                    issue_vec(cta, 0, first=True)
                with txl.if_((tid == 0) & (cta < num_units)), txl.then_():
                    if spec:
                        n0 = unit_coords(cta)[3]
                        mk.take(launch, cta, owns=(PR(num_accepted[n0 : n0 + 1]),))
                        a0 = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(a0, num_accepted.ptr_to([n0]))
                        cands = txl.alloc_local((T,), "int32")
                        for t in range(T):
                            txl.ptx.ld.global_.s32(cands[t], ssm_idx.ptr_to([n0 * T + t]))
                        acc_c = txl.max(txl.min(a0, txl.int32(T)), txl.int32(1))
                        sel = cands[T - 1]
                        for t in range(T - 2, -1, -1):
                            sel = txl.if_then_else(acc_c == t + 1, cands[t], sel)
                        issue_state(cta, sel, 0, first=True)
                        with txl.if_(cta + num_main < num_units), txl.then_():
                            load_acc(cta + num_main)
                        if l2pf:
                            with txl.if_(cta + 2 * num_main < num_units), txl.then_():
                                load_acc2(cta + 2 * num_main)
                    else:
                        issue_state(cta, unit_coords(cta)[3], 0, first=True)

                def build_flags(cb):
                    """All threads: touched-slot flags for slots [cb, cb + pmax) as u32 in tile B."""
                    nz = txl.min(txl.int32(pmax), num_slots - cb)
                    with txl.serial(0, (nz + NT - 1) // NT, unroll=False) as i:
                        pz = i * NT + tid
                        with txl.if_(pz < nz), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * pz]), txl.uint32(0)
                            )
                    txl.cuda.cta_sync()
                    total = num_seqs * T
                    for i in range(IDX_PRE):
                        rel = idx_pre[i] - cb
                        with txl.if_((i * NT + tid < total) & (rel >= 0) & (rel < pmax)), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                            )
                    with txl.serial(IDX_PRE, (total + NT - 1) // NT, unroll=False) as i:
                        e = i * NT + tid
                        with txl.if_(e < total), txl.then_():
                            sidx = txl.local_scalar("int32")
                            txl.ptx.ld.global_.s32(sidx, ssm_idx.ptr_to([e]))
                            rel = sidx - cb
                            with txl.if_((rel >= 0) & (rel < pmax)), txl.then_():
                                txl.ptx.st.shared.b32(
                                    tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                                )
                    txl.cuda.cta_sync()

                def scan_untouched(cb, cnt, want_rank, dst_idx):
                    """Warp 0: walk the flags of chunk cb; record the slots of this CTA's copy units
                    (fast path, want_rank None), or the slot of `want_rank` into cpslots[dst_idx]."""
                    pend = txl.min(pmax, num_slots - cb)
                    with txl.serial(0, (pend + 31) // 32, unroll=False) as b:
                        pl = b * 32 + lane
                        valid = pl < pend
                        flag = txl.local_scalar("uint32", init=txl.uint32(1))
                        with txl.if_(valid), txl.then_():
                            txl.ptx.ld.shared.b32(flag, tiles.ptr_to([tile_elems + 2 * pl]))
                        untouched = flag == txl.uint32(0)
                        upred = txl.local_scalar(
                            "uint32", init=txl.if_then_else(untouched, txl.uint32(1), txl.uint32(0))
                        )
                        mask = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(mask, txl.ptx.pred(upred), txl.uint32(FULL))
                        below = txl.bitwise_and(
                            mask, (txl.uint32(1) << txl.cast(lane, "uint32")) - txl.uint32(1)
                        )
                        rank = cnt + txl.cast(txl.popcount(below), "int32")
                        with txl.if_(untouched), txl.then_():
                            slot = cb + pl
                            if want_rank is None:
                                lo = rank * DCU
                                hi = lo + DCU
                                me = cta - hole_base

                                c0 = txl.local_scalar(
                                    "int32", init=lo + ((me - lo) % hole_cnt + hole_cnt) % hole_cnt
                                )
                                with txl.if_(me >= 0), txl.then_():
                                    with txl.while_(c0 < hi):
                                        kk = (c0 - me) // hole_cnt
                                        with txl.if_(kk < MAXC), txl.then_():
                                            txl.ptx.st.shared.b32(
                                                cpslots.ptr_to([kk]),
                                                txl.reinterpret(slot, ty="uint32"),
                                            )
                                        txl.assign(c0, c0 + hole_cnt)
                            else:
                                with txl.if_((want_rank >= 0) & (rank == want_rank)), txl.then_():
                                    txl.ptx.st.shared.b32(
                                        cpslots.ptr_to([dst_idx]),
                                        txl.reinterpret(slot, ty="uint32"),
                                    )
                        txl.assign(cnt, cnt + txl.cast(txl.popcount(mask), "int32"))

                if spec:
                    # The copy-slot table and the flags (tile B) belong to the prologue until its last barrier.
                    mk.take(launch, cta, owns=(PW(cpslots[0 : MAXC + 4]), PW(tiles[tile_elems : 2 * tile_elems])))
                    with txl.if_(tid < MAXC + 4), txl.then_():
                        txl.ptx.st.shared.b32(cpslots.ptr_to([tid]), txl.uint32(0))
                    with txl.serial(0, (num_slots + pmax - 1) // pmax, unroll=False) as chunk:
                        cb = chunk * pmax
                        build_flags(cb)
                        with txl.if_(warp == 0), txl.then_():
                            scan_untouched(cb, cnt, None, 0)
                        txl.cuda.cta_sync()
                    with txl.if_(tid == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            cpslots.ptr_to([MAXC]), txl.reinterpret(cnt, ty="uint32")
                        )
                    mk.give(launch, cta, owns=(PW(cpslots[MAXC + 1 : MAXC + 4]), PW(tiles[tile_elems : 2 * tile_elems])))
                    # The CTA barrier publishes the table to every thread (thread 0 gives it, the others nothing).
                    mk.give(l_slots, 0, at=(0,), owns=(PW(cpslots[0 : txl.if_then_else(tid == 0, MAXC + 1, 0)]),))
                prologue.__exit__(None, None, None)
                if spec:
                    with mk.task("copy_count", tid):
                        mk.take(l_slots, 0, at=(0,), owns=(PR(cpslots[0 : MAXC + 1]),))
                        txl.ptx.ld.shared.b32(ucnt, cpslots.ptr_to([MAXC]))
                        mk.give(launch, tid, owns=(PR(cpslots[0 : MAXC + 1]),))
                    total_copy = ucnt * DCU
                    me0 = cta - hole_base
                    txl.assign(
                        ncopy_me,
                        txl.if_then_else(
                            (me0 >= 0) & (total_copy > me0),
                            (total_copy - me0 + hole_cnt - 1) // hole_cnt,
                            txl.int32(0),
                        ),
                    )

                def preprocess(t, hv, h):
                    """Warp-level: normalize q/k, decay, per-token scalars of token t from `raw`."""
                    rb = t * (RAW_TOK_B // 2)
                    qw = txl.alloc_local((2,), "uint32", align=8)
                    kw = txl.alloc_local((2,), "uint32", align=8)
                    gw = txl.alloc_local((2,), "uint32", align=8)
                    vw = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(qw[0], qw[1], raw.ptr_to([rb + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(kw[0], kw[1], raw.ptr_to([rb + 128 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(gw[0], gw[1], raw.ptr_to([rb + 256 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(vw[0], vw[1], raw.ptr_to([rb + 384 + lane * 4]))
                    bbits = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(bbits, raw.ptr_to([rb + 512 + (hv % 8)]))
                    qf = txl.alloc_local((4,), "float32")
                    kf = txl.alloc_local((4,), "float32")
                    gf = txl.alloc_local((4,), "float32")
                    vf = txl.alloc_local((4,), "float32")
                    for src, dst in ((qw, qf), (kw, kf), (gw, gf), (vw, vf)):
                        for p2 in range(2):
                            txl.assign(
                                dst[2 * p2],
                                txl.cuda.uint_as_float(txl.shift_left(src[p2], txl.uint32(16))),
                            )
                            txl.assign(
                                dst[2 * p2 + 1],
                                txl.cuda.uint_as_float(
                                    txl.bitwise_and(src[p2], txl.uint32(0xFFFF0000))
                                ),
                            )

                    sq = txl.local_scalar("float32", init=txl.float32(0.0))
                    sk = txl.local_scalar("float32", init=txl.float32(0.0))
                    cpart = txl.local_scalar("float32", init=txl.float32(0.0))
                    for e in range(4):
                        txl.ptx["fma.rn.f32"](sq, qf[e], qf[e], sq)
                        txl.ptx["fma.rn.f32"](sk, kf[e], kf[e], sk)
                        txl.ptx["fma.rn.f32"](cpart, qf[e], kf[e], cpart)
                    for x in (16, 8, 4, 2, 1):
                        txl.ptx["add.f32"](sq, sq, _shfl_bfly(sq, x))
                        txl.ptx["add.f32"](sk, sk, _shfl_bfly(sk, x))
                        txl.ptx["add.f32"](cpart, cpart, _shfl_bfly(cpart, x))
                    rq = txl.local_scalar("float32")
                    rk = txl.local_scalar("float32")
                    tmp = txl.local_scalar("float32")
                    txl.ptx["add.f32"](tmp, sq, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rq, tmp)
                    txl.ptx["mul.f32"](rq, rq, scale)
                    txl.ptx["add.f32"](tmp, sk, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rk, tmp)

                    txl.ptx["mul.f32"](cpart, cpart, rq)
                    txl.ptx["mul.f32"](cpart, cpart, rk)
                    for e in range(4):
                        txl.ptx["mul.f32"](qf[e], qf[e], rq)
                        txl.ptx["mul.f32"](kf[e], kf[e], rk)
                    if gate_lb:
                        gb = T * (RAW_TOK_B // 2)
                        ea = txl.local_scalar("float32")
                        alog = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(alog, raw.ptr_to([gb + 256 + (h % 4) * 2]))
                        txl.ptx["mul.f32"](
                            tmp, txl.reinterpret(alog, ty="float32"), txl.float32(LOG2E)
                        )
                        txl.ptx["ex2.approx.ftz.f32"](ea, tmp)
                        bias = txl.alloc_local((4,), "uint32", align=16)
                        txl.ptx.ld.shared.v4.b32(
                            bias[0], bias[1], bias[2], bias[3], raw.ptr_to([gb + lane * 8])
                        )
                        for e in range(4):
                            x = txl.local_scalar("float32")
                            txl.ptx["add.f32"](x, gf[e], txl.reinterpret(bias[e], ty="float32"))
                            txl.ptx["mul.f32"](x, x, ea)
                            txl.ptx["mul.f32"](x, x, txl.float32(-LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](x, x)
                            txl.ptx["add.f32"](x, x, txl.float32(1.0))
                            txl.ptx["rcp.approx.ftz.f32"](x, x)
                            txl.ptx["mul.f32"](x, x, lower_bound)
                            txl.ptx["mul.f32"](x, x, txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], x)
                    else:
                        for e in range(4):
                            txl.ptx["mul.f32"](gf[e], gf[e], txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], gf[e])
                    for pp in range(2):
                        pair = lane * 2 + pp
                        ent = t * FST + pair * 8 + (pair >> 3) * 4
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + 2]),
                            txl.reinterpret(gf[2 * pp], ty="uint32"),
                            txl.reinterpret(gf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v4.b32(
                            ftab.ptr_to([ent + 4]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                            txl.reinterpret(qf[2 * pp], ty="uint32"),
                            txl.reinterpret(qf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + FST]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                        )
                    txl.ptx.st.shared.v4.b32(
                        vtab.ptr_to([t * D + lane * 4]),
                        txl.reinterpret(vf[0], ty="uint32"),
                        txl.reinterpret(vf[1], ty="uint32"),
                        txl.reinterpret(vf[2], ty="uint32"),
                        txl.reinterpret(vf[3], ty="uint32"),
                    )
                    with txl.if_(lane == 0), txl.then_():
                        bf = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf, txl.cast(bbits, "uint16"))
                        txl.ptx.st.shared.v2.b32(
                            svec.ptr_to([2 * t]),
                            txl.reinterpret(bf, ty="uint32"),
                            txl.reinterpret(cpart, ty="uint32"),
                        )

                S = txl.alloc_local((J * 8,), "uint64", align=8)
                d1 = txl.alloc_local((J,), "uint64", align=8)
                d2 = txl.alloc_local((J,), "uint64", align=8)
                ub = txl.alloc_local((J,), "float32")
                zero2 = _f2(txl.float32(0.0), txl.float32(0.0))

                def vec_ptr(phase, i):
                    cs = txl.bitwise_xor(txl.int32(i // 4), ks >> 2)
                    pair = ks * 8 + cs * 4 + (i % 4)
                    return ftab.ptr_to([phase * FST + pair * 8 + ks * 4])

                def reduce_and_finish(t, hv, n, row0):
                    """Reduce-scatter d1/d2 over the 8 k-slice lanes; lane owns R columns; broadcast u."""
                    bc = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(bc[0], bc[1], svec.ptr_to([2 * t]))
                    beta_t = txl.reinterpret(bc[0], ty="float32")
                    c_t = txl.reinterpret(bc[1], ty="float32")
                    vals = []
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d1[j]), txl.cuda.float2_y(d1[j]))
                        vals.append(r)
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d2[j]), txl.cuda.float2_y(d2[j]))
                        vals.append(r)
                    if allreduce:
                        for s in (1, 2, 4):
                            for i in range(M):
                                txl.ptx["add.f32"](vals[i], vals[i], _shfl_bfly(vals[i], s))
                        tok = n * T + t
                        out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                        for j in range(J):
                            col = warp * rows_per_warp + j * 4 + cw
                            vv = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                            diff = txl.local_scalar("float32")
                            txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), vals[j])
                            txl.ptx["mul.f32"](ub[j], diff, beta_t)
                            o = txl.local_scalar("float32")
                            txl.ptx["fma.rn.f32"](o, c_t, ub[j], vals[J + j])
                            ob = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(ob, o)
                            txl.ptx.st.global_.b16(
                                output.ptr_to([out_base + col]), ob, pred=txl.EQ(ks, 0)
                            )
                        return
                    for s in (4, 2, 1):
                        if len(vals) > 1:
                            half = len(vals) // 2
                            b = ((ks // s) & 1) != 0
                            nxt = []
                            for i in range(half):
                                send = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i], vals[i + half])
                                )
                                keep = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i + half], vals[i])
                                )
                                r = txl.local_scalar("float32")
                                txl.ptx["add.f32"](r, keep, _shfl_bfly(send, s))
                                nxt.append(r)
                            vals = nxt
                        else:
                            txl.ptx["add.f32"](vals[0], vals[0], _shfl_bfly(vals[0], s))
                    assert len(vals) == R

                    is_d2 = (ks >> 2) != 0
                    jbase = ((ks & 3) * M) // 8
                    tok = n * T + t
                    out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                    uloc = txl.alloc_local((R,), "float32")
                    for i in range(R):
                        other = txl.local_scalar("float32", init=_shfl_bfly(vals[i], 4))
                        dd1 = txl.if_then_else(is_d2, other, vals[i])
                        dd2 = txl.if_then_else(is_d2, vals[i], other)
                        col = warp * rows_per_warp + (jbase + i) * 4 + cw
                        vv = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                        diff = txl.local_scalar("float32")
                        txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), dd1)
                        txl.ptx["mul.f32"](uloc[i], diff, beta_t)
                        o = txl.local_scalar("float32")
                        txl.ptx["fma.rn.f32"](o, c_t, uloc[i], dd2)
                        ob = txl.local_scalar("uint16")
                        txl.ptx.cvt.rn.bf16.f32(ob, o)
                        txl.ptx.st.global_.b16(
                            output.ptr_to([out_base + col]), ob, pred=txl.LT(ks, 4)
                        )
                    for j in range(J):
                        src = (lane & 0x18) | ((j * 8) // M)
                        txl.assign(ub[j], _shfl_idx(uloc[j % R], src))

                def update_pass(phase, tile, with_dots):
                    if with_dots:
                        for j in range(J):
                            txl.assign(d1[j], zero2)
                            txl.assign(d2[j], zero2)
                    u2 = txl.alloc_local((J,), "uint64", align=8)
                    for j in range(J):
                        txl.assign(u2[j], _f2(ub[j], ub[j]))
                    for c in range(2):
                        kp2 = txl.alloc_local((4,), "uint64", align=8)
                        a2 = txl.alloc_local((4,), "uint64", align=8)
                        k2 = txl.alloc_local((4,), "uint64", align=8)
                        q2 = txl.alloc_local((4,), "uint64", align=8)
                        for ii in range(4):
                            i = c * 4 + ii
                            if with_dots:
                                txl.ptx.ld.shared.v2.b64(kp2[ii], a2[ii], vec_ptr(phase, i))
                                txl.ptx.ld.shared.v2.b64(
                                    k2[ii], q2[ii], txl.ptx.addr(vec_ptr(phase, i), 16)
                                )
                            else:
                                txl.ptx.ld.shared.b64(kp2[ii], vec_ptr(phase, i))
                        for j in range(J):
                            packed = txl.alloc_local((4,), "uint32", align=16)
                            for ii in range(4):
                                i = c * 4 + ii
                                txl.ptx.fma.rn.f32x2(S[j * 8 + i], kp2[ii], u2[j], S[j * 8 + i])
                                txl.assign(
                                    packed[ii],
                                    txl.cuda.float22bfloat162_rn_from_float2(S[j * 8 + i]),
                                )
                                if with_dots:
                                    txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2[ii], S[j * 8 + i])
                                    txl.ptx.fma.rn.f32x2(d1[j], k2[ii], S[j * 8 + i], d1[j])
                                    txl.ptx.fma.rn.f32x2(d2[j], q2[ii], S[j * 8 + i], d2[j])
                            row = warp * rows_per_warp + j * 4 + cw
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.st.shared.v4.b32(
                                tiles.ptr_to([tile * tile_elems + row * D + ks * 16 + cs * 8]),
                                packed[0],
                                packed[1],
                                packed[2],
                                packed[3],
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()

                def store_barrier():
                    """All warps' staging writes complete -> warp 0 may issue the TMA store.

                    Warps 1..3 only arrive (named barrier 1, 128 threads) and continue; warp 0 waits.
                    """
                    if bar_arrive:
                        with txl.if_(warp == 0):
                            with txl.then_():
                                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NT))
                            with txl.else_():
                                txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(NT))
                    else:
                        txl.cuda.cta_sync()

                def store_checkpoint(tile, dst_slot, hv, row0, checkpoint=True, carry=True):
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + row0 * D
                    # The destination rows stay with the issuing task (the store runs to the launch's end).
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_S2G](
                            state_out.ptr_to([dst0 + pc * (load_piece // 2)]),
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                        )
                    if checkpoint:
                        _commit_store(lambda: mk.give(l_store, warp, owns=staging(tile, True, PR)), carry)
                    else:
                        txl.ptx.cp.async_.bulk.commit_group()

                def store_warp_rows(tile, dst_slot, hv, row0, carry=True):
                    """Lane 0 of the calling warp: bulk store of this warp's rows_per_warp rows of `tile`."""
                    wrow = row0 + warp * rows_per_warp
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + wrow * D
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + rows_per_warp * D]),))
                    txl.ptx[_BULK_S2G](
                        state_out.ptr_to([dst0]),
                        tiles.ptr_to([tile * tile_elems + warp * rows_per_warp * D]),
                        txl.uint32(rows_per_warp * D * 2),
                    )
                    _commit_store(lambda: mk.give(l_store, warp, owns=staging(tile, True, PR)), carry)

                with txl.serial(0, nmain_me, unroll=False) as sm:
                    u = cta + sm * num_main
                    head, part, hv, n, h = unit_coords(u)
                    row0 = part * cpt
                    has_next = u + num_main < num_units
                    cur_slot = txl.local_scalar("int32")
                    nxt_slot = txl.local_scalar("int32")
                    unit_task = mk.task("unit", u)
                    unit_task.__enter__()
                    # The unit's tables and its output columns of every token.
                    scratch = (PW(ftab[0 : nphase * FST]), PW(vtab[0 : T * D]), PW(svec[0 : 2 * T + 2]))
                    outputs = mk.permission.each(T, lambda t: PW(output[
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 :
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 + cpt]))
                    mk.take(launch, u, owns=scratch + (outputs,))

                    txl.cuda.iket.mark("unit-start")
                    tk = _rng("wait-vec")
                    mk.take(l_vec, vcount, at=(0, vcount & 1), owns=(PW(raw[0:raw_elems]),))
                    txl.assign(vcount, vcount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("preprocess")
                    with txl.if_(lane == 0 if warp_auto else tid == 0), txl.then_():
                        if spec:
                            mk.take(launch, u, owns=(PR(ssm_idx[n * T : n * T + T]),))
                            txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T]))
                        else:
                            txl.assign(nxt_slot, n)
                    with txl.if_(tid == 0), txl.then_():
                        if spec:
                            with txl.if_(has_next), txl.then_():
                                txl.assign(slot0_next, start_slot(u + num_main, acc_next))
                            if l2pf:
                                with txl.if_(u + 2 * num_main < num_units), txl.then_():
                                    txl.assign(slot0_next2, start_slot(u + 2 * num_main, acc_next2))
                                    prefetch_l2(u + 2 * num_main, slot0_next2)
                    for rnd in range((T + nw - 1) // nw):
                        t = rnd * nw + warp
                        if rnd * nw + nw <= T:
                            preprocess(t, hv, h)
                        else:
                            with txl.if_(t < T), txl.then_():
                                preprocess(t, hv, h)

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()
                    _rng_end(tk)
                    with txl.if_((lane == 0) & has_next & (vec_split or (warp == 0))), txl.then_():
                        issue_vec(u + num_main, vcount)

                    tk = _rng("wait-state")
                    mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0:tile_elems]),))
                    txl.assign(scount, scount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("ld-state")
                    for j in range(J):
                        row = warp * rows_per_warp + j * 4 + cw
                        for c in range(2):
                            wds = txl.alloc_local((4,), "uint32", align=16)
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.ld.shared.v4.b32(
                                wds[0],
                                wds[1],
                                wds[2],
                                wds[3],
                                tiles.ptr_to([row * D + ks * 16 + cs * 8]),
                            )
                            for i in range(4):
                                txl.assign(
                                    S[j * 8 + c * 4 + i],
                                    _f2(
                                        txl.cuda.uint_as_float(
                                            txl.shift_left(wds[i], txl.uint32(16))
                                        ),
                                        txl.cuda.uint_as_float(
                                            txl.bitwise_and(wds[i], txl.uint32(0xFFFF0000))
                                        ),
                                    ),
                                )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()
                    _rng_end(tk)
                    with txl.if_(tid == 0), txl.then_():
                        with txl.if_(has_next):
                            with txl.then_():
                                if spec:
                                    issue_state(u + num_main, slot0_next, scount)
                                    with txl.if_(u + 2 * num_main < num_units), txl.then_():
                                        load_acc(u + 2 * num_main)
                                    if l2pf:
                                        with txl.if_(u + 3 * num_main < num_units), txl.then_():
                                            load_acc2(u + 3 * num_main)
                                else:
                                    issue_state(u + num_main, unit_coords(u + num_main)[3], scount)
                                    with txl.if_(u + 2 * num_main < num_units), txl.then_():
                                        prefetch_l2(
                                            u + 2 * num_main, unit_coords(u + 2 * num_main)[3]
                                        )
                            if spec:
                                with txl.else_():
                                    with txl.if_(ncopy_me > 0), txl.then_():
                                        nb0 = txl.min(
                                            txl.int32(3), txl.min(ncopy_me, txl.int32(MAXC))
                                        )
                                        mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                                tx=txl.cast(nb0, "uint32") * txl.uint32(tile_bytes))
                                        hv_c, part_c = copy_coords(0)
                                        slot_c = txl.local_scalar("int32")
                                        mk.take(launch, u, owns=(PR(cpslots[0:1]),))
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([0]))
                                        tile_load(0, slot_c, hv_c, part_c)
                                        mk.give(l_state, scount, at=(0,), owns=(PW(tiles[0:tile_elems]),),
                                                completion="target")
                                        txl.assign(copy_armed, txl.int32(1))

                    tk = _rng("phase0")
                    for j in range(J):
                        txl.assign(d1[j], zero2)
                        txl.assign(d2[j], zero2)
                    for i in range(8):
                        a2 = txl.local_scalar("uint64")
                        k2 = txl.local_scalar("uint64")
                        q2 = txl.local_scalar("uint64")
                        txl.ptx.ld.shared.b64(a2, txl.ptx.addr(vec_ptr(0, i), 8))
                        txl.ptx.ld.shared.v2.b64(k2, q2, txl.ptx.addr(vec_ptr(0, i), 16))
                        for j in range(J):
                            txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2, S[j * 8 + i])
                            txl.ptx.fma.rn.f32x2(d1[j], k2, S[j * 8 + i], d1[j])
                            txl.ptx.fma.rn.f32x2(d2[j], q2, S[j * 8 + i], d2[j])
                    reduce_and_finish(0, hv, n, row0)
                    _rng_end(tk)

                    issuer = lane == 0 if warp_auto else tid == 0

                    def tile_free_wait(tile, in_unit):
                        """`in_unit`: the group two checkpoints back was committed in this unit, whose issuer
                        still holds the tile (no handoff, records/kda_decode_multishape/plan.md)."""
                        # Warp-uniform (one shuffle): a lane-varying branch costs the uniform datapath (records/kda_decode_multishape/plan.md).
                        later = txl.uniform(ck) >= 2
                        with txl.if_(issuer), txl.then_():
                            # The CTA's first two checkpoints take a fresh tile (their wait completes no group, a
                            # plain wait); later ones the tile their group two checkpoints back stored.
                            # A group this unit committed is its own (a plain commit): a plain wait (records/kda_decode_multishape/plan.md).
                            with txl.if_(later & txl.Not(in_unit)):
                                with txl.then_():
                                    mk.take(l_store, warp, at=(1, "read"), owns=staging(tile, True, PR))
                                    mk.give(launch, ck, owns=staging(tile, True, PR))
                                with txl.else_():
                                    txl.ptx.cp.async_.bulk.wait_group.read(1)
                            mk.take(launch, ck, owns=staging(tile, txl.Not(later & in_unit)))
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def store_done_sync():
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def issue_store(tile, slot, carry):
                        if warp_auto:
                            store_warp_rows(tile, slot, hv, row0, carry=carry)
                        else:
                            store_checkpoint(tile, slot, hv, row0, carry=carry)

                    if T > 1:
                        with txl.serial(1, T, unroll=False) as ph:
                            tile = 1 + (ck & 1)
                            tk = _rng("wait-tile")
                            tile_free_wait(tile, ph >= 3)
                            _rng_end(tk)
                            tk = _rng("update")
                            update_pass(ph, tile, True)
                            _rng_end(tk)
                            tk = _rng("sync-store")
                            store_done_sync()
                            with txl.if_(issuer), txl.then_():
                                txl.assign(cur_slot, nxt_slot)
                                if spec:
                                    txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T + ph]))
                                issue_store(tile, cur_slot, ph >= T - 1)
                            txl.assign(ck, ck + txl.int32(1))
                            _rng_end(tk)
                            tk = _rng("reduce")
                            reduce_and_finish(ph, hv, n, row0)
                            _rng_end(tk)

                    tile = 1 + (ck & 1)
                    tk = _rng("wait-tile")
                    tile_free_wait(tile, txl.bool(T >= 3))
                    _rng_end(tk)
                    tk = _rng("update")
                    update_pass(T, tile, False)
                    _rng_end(tk)
                    tk = _rng("sync-store")
                    store_done_sync()
                    with txl.if_(issuer), txl.then_():
                        issue_store(tile, nxt_slot, True)
                    txl.assign(ck, ck + txl.int32(1))

                    txl.cuda.cta_sync()
                    mk.give(launch, u, owns=scratch)
                    unit_task.__exit__(None, None, None)
                    _rng_end(tk)

                def tile_rows(first, count):
                    """MK: tiles [first, first + count) of the three."""
                    return PW(tiles[first * tile_elems : (first + count) * tile_elems])

                if spec:
                    with txl.if_(ncopy_me > 0), txl.then_():
                        with mk.task("copy_wait", cta):
                            # The staging rows of each issuing lane's last two checkpoint stores (a lane without
                            # checkpoint stores waits for no group: a plain wait), relayed to thread 0 by the CTA
                            # barrier.
                            mine = ((ck >= 1) & (warp == 0) if not warp_auto else ck >= 1) & (lane == 0)
                            with txl.if_(lane == 0), txl.then_():
                                with txl.if_(mine):
                                    with txl.then_():
                                        pending = staging(1, True, PR) + staging(2, ck >= 2, PR)
                                        mk.take(l_store, warp, at=(0, "read"), owns=pending)
                                    with txl.else_():
                                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                            mk.give(l_drain, 0, at=(0,), owns=staging(1, mine, PR) + staging(2, mine & (ck >= 2), PR))
                        # The relay's take: thread 0 gets the stored rows in a Task of its own, so the rendezvous's give
                        # and take are in different occurrences (records/kda_decode_multishape/plan.md).
                        with mk.task("copy_drain", cta):
                            stored = txl.if_then_else(tid == 0, txl.min(ck, 2), 0)
                            mk.take(l_drain, 0, at=(0,), owns=(PW(tiles[tile_elems : tile_elems + stored * tile_elems]),))
                            mk.give(launch, cta, owns=(PW(tiles[tile_elems : tile_elems + stored * tile_elems]),))
                        nfast = txl.min(ncopy_me, txl.int32(MAXC))
                        with txl.serial(0, (nfast + 2) // 3, unroll=False) as kb:
                            batch = mk.task("copy_batch", kb)
                            batch.__enter__()
                            tk = _rng("copy-batch")
                            k0 = kb * 3
                            nb = txl.min(txl.int32(3), nfast - k0)
                            with txl.if_(tid == 0), txl.then_():
                                pre = (kb == 0) & (copy_armed == 1)
                                # Tile 0 of the first batch comes armed and loaded from the CTA's last unit.
                                first = txl.if_then_else(pre, 1, 0)
                                mk.take(launch, kb, owns=(PW(tiles[first * tile_elems : nb * tile_elems]),
                                                          PR(cpslots[k0 : k0 + nb])))
                                with txl.if_(pre == False), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                    mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                            tx=txl.cast(nb, "uint32") * txl.uint32(tile_bytes))
                                for i in range(3):
                                    with txl.if_((i < nb) & ((i > 0) | (pre == False))), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        tile_load(i, slot_c, hv_c, part_c)
                                        loaded_tile = PW(tiles[i * tile_elems : (i + 1) * tile_elems])
                                        mk.give(l_state, scount, at=(0,), owns=(loaded_tile,), completion="target")
                                mk.give(launch, kb, owns=(PR(cpslots[k0 : k0 + nb]),))
                            # The batch's loads are waited for in a Task of its own (a give and its take belong to
                            # different Tile occurrences); the first batch's tile 0 comes from the last unit (records/kda_decode_multishape/plan.md).
                            batch.__exit__(None, None, None)
                            batch = mk.task("copy_batch_store", kb)
                            batch.__enter__()
                            mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0 : nb * tile_elems]),))
                            txl.assign(scount, scount + txl.int32(1))
                            with txl.if_(tid == 0), txl.then_():
                                mk.take(launch, kb, owns=(PR(cpslots[k0 : k0 + nb]),))
                                for i in range(3):
                                    with txl.if_(i < nb), txl.then_():
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        store_checkpoint(i, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                txl.ptx.cp.async_.bulk.wait_group.read(0)

                            txl.cuda.cta_sync()
                            mk.give(launch, kb, owns=(PW(tiles[0 : nb * tile_elems]),))
                            batch.__exit__(None, None, None)
                            _rng_end(tk)

                        with txl.if_(ncopy_me > MAXC), txl.then_():
                            txl.cuda.cta_sync()
                            with txl.serial(MAXC, ncopy_me, unroll=False) as kc:
                                slow = mk.task("copy_slow", kc)
                                slow.__enter__()
                                # The flags (tile B) and the scan's slot word; thread 0 also the copy's tile A.
                                slow_owns = (tile_rows(1, 1), PW(cpslots[MAXC + 1 : MAXC + 2]))
                                mk.take(launch, kc, owns=slow_owns + (PR(ssm_idx[0 : num_seqs * T]),))
                                rank = (kc * hole_cnt + (cta - hole_base)) // DCU
                                cnt3 = txl.local_scalar("int32", init=txl.int32(0))
                                with txl.serial(
                                    0, (num_slots + pmax - 1) // pmax, unroll=False
                                ) as chunk:
                                    cb = chunk * pmax
                                    build_flags(cb)
                                    with txl.if_(warp == 0), txl.then_():
                                        scan_untouched(cb, cnt3, rank, MAXC + 1)
                                    txl.cuda.cta_sync()
                                mk.give(launch, kc, owns=slow_owns)
                                # Thread 0 loads the copy's tile and the rest waits for it, each in a Task of its own
                                # (a give and its take belong to different Tile occurrences, records/kda_decode_multishape/plan.md).
                                slow.__exit__(None, None, None)
                                slow = mk.task("copy_slow_load", kc)
                                slow.__enter__()
                                with txl.if_(tid == 0), txl.then_():
                                    mk.take(launch, kc, owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    mk.give(l_state, scount, at=(0,), owns=(), completion="target", tx=tile_bytes)
                                    tile_load(0, slot_c, hv_c, part_c)
                                    mk.give(l_state, scount, at=(0,), completion="target",
                                            owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                slow.__exit__(None, None, None)
                                slow = mk.task("copy_slow_store", kc)
                                slow.__enter__()
                                mk.take(l_state, scount, at=(0, scount & 1),
                                        owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                txl.assign(scount, scount + txl.int32(1))
                                with txl.if_(tid == 0), txl.then_():
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    store_checkpoint(0, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.cuda.cta_sync()
                                mk.give(launch, kc, owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                slow.__exit__(None, None, None)
                tk = _rng("drain")
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                _rng_end(tk)

            main_role()

        return kda_decode_persist

    OVERRIDE = {}
    _COMPILED = {}

    def _pick_cpt(N, T, HV):
        heads = N * HV
        if heads <= 16:
            return 32
        return 64

    def _ctas_per_sm(cpt, T, gate_lb, nw=4):
        smem = (
            3 * cpt * D * 2
            + T * RAW_TOK_B
            + (GATE_B if gate_lb else 0)
            + (T + 1) * FST * 4
            + T * D * 4
            + 256
        )
        by_smem = (220 * 1024) // smem
        if nw == 4:
            by_regs = {16: 6, 32: 5, 64: 3, 128: 2}[cpt]
            if T == 1:
                by_regs = {16: 8, 32: 8, 64: 4, 128: 2}[cpt]
        else:
            by_regs = {32: 3, 64: 2, 128: 1}[cpt]
        return max(1, min(by_smem, by_regs))

    def _compile(*, backend_config=None, **kw):
        backend_config = resolve_backend_config(backend_config)
        cache_config = backend_config_key(backend_config)
        key = tuple(sorted(kw.items()))
        exe = _COMPILED.get((cache_config, key))
        if exe is None:
            kernel = build_kernel(**kw, backend_config=backend_config)
            target = cuda_target(backend_config=backend_config)
            exe = tvm_tirx.tirx.compile(kernel.mod, target=target, pipeline="tirx")
            _COMPILED[(cache_config, key)] = exe
        return exe

    def setup(data, N, T, *, backend_config=None):
        q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
        initial_state, final_state, output = (
            data["initial_state"],
            data["final_state"],
            data["output"],
        )
        H, HV = q.shape[-2], v.shape[-2]
        P = initial_state.shape[0]
        device = q.device
        gate_lb = data["A_log"] is not None
        spec = T > 1
        cpt = int(OVERRIDE.get("cpt", _pick_cpt(N, T, HV)))
        split = D // cpt
        num_units = N * HV * split
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        nw = int(OVERRIDE.get("nw", 4))
        per_sm = int(OVERRIDE.get("ctas_per_sm", _ctas_per_sm(cpt, T, gate_lb, nw)))
        copy_est = max(P - N * T, 0) * HV * split if spec else 0
        num_main = min(num_units + copy_est, per_sm * sms)
        per_sm = min(per_sm, max(1, -(-num_main // sms)))
        extra = {
            k: bool(OVERRIDE[k])
            for k in ("allreduce", "bar_arrive", "warp_auto", "vec_split")
            if k in OVERRIDE
        }
        if "warp_auto" not in extra:
            extra["warp_auto"] = (num_units + copy_est) <= 6 * num_main
        if "vec_split" not in extra:
            extra["vec_split"] = extra["warp_auto"] or (
                T == 6 and num_units + copy_est <= 10 * num_main
            )
        extra["nw"] = nw
        if "l2pf" in OVERRIDE:
            extra["l2pf"] = bool(OVERRIDE["l2pf"])
        else:
            extra["l2pf"] = T == 2 and num_units >= 8 * num_main
        exe = _compile(
            T=T,
            H=H,
            HV=HV,
            gate_lb=gate_lb,
            cpt=cpt,
            num_units=num_units,
            num_main=num_main,
            per_sm=per_sm,
            copy_est=copy_est,
            **extra,
            backend_config=backend_config,
        )

        dummy_f32 = torch.zeros(4, dtype=torch.float32, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        a_log = data["A_log"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        dt_bias = data["dt_bias"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        ssm = data["ssm_state_indices"].contiguous().view(-1) if spec else dummy_i32
        acc = data["num_accepted_tokens"].contiguous().view(-1) if spec else dummy_i32
        lower_bound = float(data["lower_bound"]) if data["lower_bound"] is not None else 0.0
        scale = float(data["scale"])
        args = (
            q.view(-1),
            k.view(-1),
            v.view(-1),
            g.view(-1),
            beta.view(-1),
            a_log,
            dt_bias,
            initial_state.view(-1),
            final_state.view(-1),
            output.view(-1),
            ssm,
            acc,
            scale,
            lower_bound,
            int(P),
            int(N),
        )
        keep = (q, k, v, g, beta, a_log, dt_bias, initial_state, final_state, output, ssm, acc)

        def run():
            exe(*args)

        run._keep = keep
        run()
        torch.cuda.synchronize(device)
        return run

    return setup


_BASE_SETUP = _make_base()
del _make_base


def _make_defer(*, backend_config=None):
    """KDA recurrent decode, family "colreg-persist" (v10: safe deferred checkpoint hand-off): persistent register-resident recurrence.

    Unit = (sequence n, value head hv, column slice of CPT rows). A persistent CTA (4 warps)
    walks units u = cta, cta + num_main, ... . For each unit the fp32 state of its CPT rows x
    128 k stays in registers across all T tokens: lane (ks = lane & 7, cw = lane >> 3) holds
    k-slice [16 ks, 16 ks + 16) of the J = CPT / 16 rows v = warp * CPT/4 + j * 4 + cw, with
    register chunk c holding k-chunk c ^ (ks >> 2) so quarter-warp shared accesses are
    bank-conflict free on the plain row-major tiles.

    Pipeline per unit (tile A = input, tiles B/C = checkpoint staging):
      1. wait raw vectors (TMA-prefetched during the previous unit) -> preprocess into the
         per-phase vector table; then issue the raw-vector prefetch of the next unit.
      2. wait the state tile (TMA-prefetched during the previous unit) -> registers; then
         issue the next unit's state load into tile A.
      3. phase 0: S <- alpha_0 S ; d1 += k_0 S ; d2 += q_0 S ; reduce -> u_0, out_0.
      4. phase p: hand off checkpoint p-2 (proxy fence + cp.async.bulk store of its staging tile,
         issued now that its shared-memory writes have long drained; wait_group.read(1) frees the
         tile of checkpoint p); S <- S + k_{p-1} u_{p-1} packed to bf16 into the staging tile;
         S <- alpha_p S, dots, reduce -> u_p, out_p.
      5. final update + hand-off of checkpoints T-2 and T-1.
    Deferring the proxy fence and the store issue by one phase takes them off the per-phase
    latency chain (measured: the fence right after the staging writes dominated the update range
    of a CTA running alone on its SM). Unlike v9, the running checkpoint counter advances only
    after the final hand-off: tirx-lite scalar expressions are lazy, so advancing it first made the
    store read the opposite, uninitialized ping-pong tile. Warps run their phases autonomously
    (warp-level syncs, per-warp contiguous-row stores) in the latency-bound regime; CTA-wide
    stores otherwise.
    Untouched pool slots (the harness poisons final_state before every check) are copied by the
    same persistent CTAs after their recurrence units as tile-sized copy units (TMA load into
    tiles A/B/C, TMA store out) in batches of three. Each CTA resolves the pool slots of its copy
    units in its prologue (touched-slot bitset from ssm_state_indices, built while the first
    index / state / vector loads are in flight) with a warp-parallel scan of the bitset.
    """

    import torch

    import tirx_kernels.tirx_lite as txl
    import tvm_tirx

    D = 128
    LOG2E = 1.4426950408889634
    FULL = 0xFFFFFFFF
    _BULK_G2S = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    _BULK_S2G = "cp.async.bulk.global.shared::cta.bulk_group"
    FST = 64 * 8 + 8 * 4
    RAW_TOK_B = 4 * 256 + 16
    GATE_B = 512 + 16
    MAXC = 16
    MAXH = 6
    IDX_PRE = 8
    FLAG_WORDS = 128

    def _shfl_bfly(val_f32, xor):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.uint32(xor),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _shfl_idx(val_f32, src_lane):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.cast(src_lane, "uint32"),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _f2(a, b):
        return txl.cuda.make_float2(a, b)

    def _rng(name):
        """IKET range token (stripped by the production pipeline)."""
        token = txl.alloc_local([1], "uint32")
        txl.assign(token[0], txl.cuda.iket.range_start(name))
        return token

    def _rng_end(token):
        txl.cuda.iket.range_end(token[0])

    def _ntiles(T):
        """Tiles: A = input state, B/C = checkpoint staging (also the copy batch buffers)."""
        return 3

    def _smem_bytes(T, cpt, gate_lb, ntiles):
        return (
            ntiles * cpt * D * 2
            + T * RAW_TOK_B
            + (GATE_B if gate_lb else 0)
            + (T + 1) * FST * 4
            + T * D * 4
            + FLAG_WORDS * 4
            + 512
        )

    def build_kernel(
        *,
        T,
        H,
        HV,
        gate_lb,
        cpt,
        num_units,
        num_main,
        per_sm,
        copy_est=0,
        allreduce=None,
        vec_split=True,
        nw=4,
        ntiles=None,
        warp_auto=True,
        bar_arrive=False,
        l2pf=False,
        backend_config=None,
    ):
        assert D % cpt == 0 and cpt % (4 * nw) == 0, "each warp needs a multiple of 4 rows"
        del bar_arrive
        G = HV // H
        NT = 32 * nw
        rows_per_warp = cpt // nw
        J = rows_per_warp // 4
        M = 2 * J
        R = max(1, M // 8)
        split = D // cpt
        tile_elems = cpt * D
        tile_bytes = tile_elems * 2
        raw_bytes = T * RAW_TOK_B + (GATE_B if gate_lb else 0)
        raw_elems = raw_bytes // 2
        nphase = T + 1
        load_piece = min(tile_bytes, 16384)
        assert tile_bytes % load_piece == 0
        n_pieces = tile_bytes // load_piece
        if ntiles is None:
            ntiles = _ntiles(T)
        assert ntiles == 3
        num_ctas = num_main
        pmax = FLAG_WORDS * 32
        spec = T > 1
        DCU = HV * split
        if allreduce is None:
            allreduce = J <= 2
        if num_main > num_units:
            hole_base0 = num_units
        else:
            hole_base0 = num_units % num_main
        hole_cnt0 = num_main - hole_base0

        if hole_cnt0 == 0 or copy_est > hole_cnt0 * max(MAXH, T + 1):
            hole_base0, hole_cnt0 = 0, num_main

        @txl.kernel()
        def kda_decode_persist(
            q: txl.Tensor((txl.int64(),), "bfloat16"),
            k: txl.Tensor((txl.int64(),), "bfloat16"),
            v: txl.Tensor((txl.int64(),), "bfloat16"),
            g: txl.Tensor((txl.int64(),), "bfloat16"),
            beta: txl.Tensor((txl.int64(),), "bfloat16"),
            a_log: txl.Tensor((txl.int64(),), "float32"),
            dt_bias: txl.Tensor((txl.int64(),), "float32"),
            state_in: txl.Tensor((txl.int64(),), "bfloat16"),
            state_out: txl.Tensor((txl.int64(),), "bfloat16"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            ssm_idx: txl.Tensor((txl.int64(),), "int32"),
            num_accepted: txl.Tensor((txl.int64(),), "int32"),
            scale: "float32",
            lower_bound: "float32",
            num_slots: "int32",
            num_seqs: "int32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=num_ctas, block=nw * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=per_sm),
                backend_config=backend_config,
            )

            cta = txl.cta_id()
            tid = txl.thread_id()
            warp = txl.warp_id()
            lane = txl.lane_id()
            smem = txl.smem_pool()
            tiles = smem.alloc((ntiles * tile_elems,), "bfloat16", align=1024)
            raw = smem.alloc((raw_elems,), "bfloat16", align=128)
            ftab = smem.alloc((nphase * FST,), "float32", align=16)
            vtab = smem.alloc((T * D,), "float32", align=16)
            svec = smem.alloc((2 * T + 2,), "float32", align=16)
            cpslots = smem.alloc((MAXC + 4,), "int32", align=16)
            flags = smem.alloc((FLAG_WORDS,), "uint32", align=16)
            bar_state = txl.MBarrier(smem, 1)
            bar_state.init(1)
            bar_vec = txl.MBarrier(smem, 1)
            bar_vec.init(nw if vec_split else 1)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.cta_sync()
            # MK links (records/kda_decode_multishape/plan.md): the launch, the vector and state TMA barriers, the checkpoint bulk-store groups.
            launch = mk.link()
            l_vec = mk.link(mk.contracts.Mbarrier, bar_vec)
            l_state = mk.link(mk.contracts.Mbarrier, bar_state)
            l_store = mk.link(mk.contracts.BulkGroup)
            l_slots = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)
            l_drain = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)

            def main_role():
                ks = lane & 7
                cw = lane >> 3
                nmain_me = txl.max((num_units - cta + num_main - 1) // num_main, txl.int32(0))
                ck = txl.local_scalar("int32", init=txl.int32(0))
                scount = txl.local_scalar("int32", init=txl.int32(0))
                vcount = txl.local_scalar("int32", init=txl.int32(0))
                slot0_next = txl.local_scalar("int32", init=txl.int32(0))
                acc_next = txl.local_scalar("int32", init=txl.int32(1))
                acc_next2 = txl.local_scalar("int32", init=txl.int32(1))
                slot0_next2 = txl.local_scalar("int32", init=txl.int32(0))

                def unit_coords(uu):
                    head = uu // split
                    part = uu % split
                    hv = head % HV
                    n = head // HV
                    return head, part, hv, n, hv // G

                def staging(tile, on, kind=PW):
                    """MK: the staging rows one checkpoint issuer stores (its warp's rows, or the whole tile); none
                    unless `on`."""
                    r0 = tile * tile_elems + (warp * rows_per_warp * D if warp_auto else 0)
                    size = rows_per_warp * D if warp_auto else tile_elems
                    return (kind(tiles[r0 : r0 + txl.if_then_else(on, size, 0)]),)

                def vec_pieces(uu, toks, gate):
                    """MK: the `raw` slices the TMAs of tokens `toks` (and of the gate parameters) write, and their sources."""
                    _, _, hv, n, h = unit_coords(uu)
                    dst, src = [], []
                    for t in toks:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        b0 = txl.cast(tok, "int64") * HV + hv
                        b0 = b0 - b0 % 8
                        rb = t * (RAW_TOK_B // 2)
                        dst.append(PW(raw[rb : rb + RAW_TOK_B // 2]))
                        src += [PR(q[qk_off : qk_off + D]), PR(k[qk_off : qk_off + D]), PR(g[vg_off : vg_off + D]),
                                PR(v[vg_off : vg_off + D]), PR(beta[b0 : b0 + 8])]
                    if gate:
                        gb = T * (RAW_TOK_B // 2)
                        dst.append(PW(raw[gb : gb + GATE_B // 2]))
                        src += [PR(dt_bias[h * D : h * D + D]), PR(a_log[h - h % 4 : h - h % 4 + 4])]
                    return tuple(dst), tuple(src)

                def issue_vec(uu, vid, first=False):
                    """Lane 0 of warp w: TMA-prefetch tokens t = w, w+4, ... of unit uu's raw q/k/g/v/beta into `raw`;
                    warp 0 also fetches the gate parameters. Each issuing lane arrives with its own byte count."""
                    _, _, hv, n, h = unit_coords(uu)
                    nwi = nw if vec_split else 1
                    for w in range(nwi):
                        toks = [t for t in range(T) if t % nwi == w]
                        nbytes = len(toks) * RAW_TOK_B + (
                            (GATE_B if gate_lb else 0) if w == 0 else 0
                        )
                        with txl.if_(warp == w), txl.then_():
                            dst, src = vec_pieces(uu, toks, gate_lb and w == 0)
                            mk.take(launch, vid, owns=src + (dst if first else ()))
                            mk.give(l_vec, vid, at=(0,), owns=(), completion="target", tx=nbytes)
                            for t in toks:
                                _issue_vec_token(n, hv, h, t)
                            if gate_lb and w == 0:
                                gb = T * (RAW_TOK_B // 2)
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb]),
                                    dt_bias.ptr_to([h * D]),
                                    txl.uint32(512),
                                    bar_vec.ptr_to([0]),
                                )
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb + 256]),
                                    a_log.ptr_to([h - (h % 4)]),
                                    txl.uint32(16),
                                    bar_vec.ptr_to([0]),
                                )
                            mk.give(l_vec, vid, at=(0,), owns=dst, completion="target")

                def _issue_vec_token(n, hv, h, t):
                    tok = n * T + t
                    qk_off = (txl.cast(tok, "int64") * H + h) * D
                    vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                    rb = t * (RAW_TOK_B // 2)
                    txl.ptx[_BULK_G2S](
                        raw.ptr_to([rb]), q.ptr_to([qk_off]), txl.uint32(256), bar_vec.ptr_to([0])
                    )
                    txl.ptx[_BULK_G2S](
                        raw.ptr_to([rb + 128]),
                        k.ptr_to([qk_off]),
                        txl.uint32(256),
                        bar_vec.ptr_to([0]),
                    )
                    txl.ptx[_BULK_G2S](
                        raw.ptr_to([rb + 256]),
                        g.ptr_to([vg_off]),
                        txl.uint32(256),
                        bar_vec.ptr_to([0]),
                    )
                    txl.ptx[_BULK_G2S](
                        raw.ptr_to([rb + 384]),
                        v.ptr_to([vg_off]),
                        txl.uint32(256),
                        bar_vec.ptr_to([0]),
                    )
                    bidx = txl.cast(tok, "int64") * HV + hv
                    txl.ptx[_BULK_G2S](
                        raw.ptr_to([rb + 512]),
                        beta.ptr_to([bidx - (bidx % 8)]),
                        txl.uint32(16),
                        bar_vec.ptr_to([0]),
                    )

                def tile_load(tile, slot, hv, part):
                    """Thread 0: TMA load of cpt rows of (slot, hv) from initial_state into `tile` (no expect_tx)."""
                    src0 = (txl.cast(slot, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, slot, owns=(PR(state_in[src0 : src0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )

                def tile_store(tile, dst_slot, hv, row0, checkpoint=True, carry=True):
                    """One thread: bulk store of `tile` (cpt rows) to (dst_slot, hv) rows [row0, row0 + cpt)."""
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + row0 * D
                    # The destination rows stay with the issuing task (the store runs to the launch's end).
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_S2G](
                            state_out.ptr_to([dst0 + pc * (load_piece // 2)]),
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                        )
                    if checkpoint:
                        _commit_store(lambda: mk.give(l_store, warp, owns=staging(tile, True, PR)), carry)
                    else:
                        txl.ptx.cp.async_.bulk.commit_group()

                hole_base = hole_base0
                hole_cnt = hole_cnt0

                def copy_coords(kc):
                    c = kc * hole_cnt + (cta - hole_base)
                    return (c % DCU) // split, c % split

                def issue_state(uu, slot0, sid, first=False):
                    """Thread 0: arm bar_state and TMA-load the unit's state rows into tile A."""
                    _, part, hv, n, _ = unit_coords(uu)
                    if first:
                        mk.take(launch, sid, owns=(PW(tiles[0:tile_elems]),))
                    mk.give(l_state, sid, at=(0,), owns=(), completion="target", tx=tile_bytes)
                    tile_load(0, slot0, hv, part)
                    mk.give(l_state, sid, at=(0,), owns=(PW(tiles[0:tile_elems]),), completion="target")

                def start_slot(uu, acc_val):
                    _, _, _, n, _ = unit_coords(uu)
                    if not spec:
                        return n
                    mk.take(launch, uu, owns=(PR(ssm_idx[n * T : n * T + T]),))
                    acc_c = txl.max(txl.min(acc_val, txl.int32(T)), txl.int32(1))
                    s = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(s, ssm_idx.ptr_to([n * T + acc_c - 1]))
                    return s

                def load_acc(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next, num_accepted.ptr_to([n]))

                def load_acc2(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next2, num_accepted.ptr_to([n]))

                def prefetch_l2(uu, slot0):
                    """Thread 0: pull the state rows of unit uu (two units ahead) into L2 so the later TMA load
                    does not queue behind the checkpoint write stream in DRAM."""
                    if not l2pf:
                        return
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, uu, owns=(PR(state_in[s0 : s0 + tile_elems]),))
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    txl.ptx["cp.async.bulk.prefetch.L2.global"](
                        state_in.ptr_to([src0]), txl.uint32(tile_bytes)
                    )

                def build_flags(cb):
                    """All threads: bitset of the touched slots [cb, cb + pmax) in `flags` (rescanning fallback:
                    reloads every index so the prologue's prefetched registers stay dead here)."""
                    with txl.if_(tid < FLAG_WORDS), txl.then_():
                        txl.ptx.st.shared.b32(flags.ptr_to([tid]), txl.uint32(0))
                    txl.cuda.cta_sync()
                    total = num_seqs * T
                    with txl.serial(0, (total + NT - 1) // NT, unroll=False) as i:
                        e = i * NT + tid
                        with txl.if_(e < total), txl.then_():
                            sidx = txl.local_scalar("int32")
                            txl.ptx.ld.global_.s32(sidx, ssm_idx.ptr_to([e]))
                            rel = sidx - cb
                            with txl.if_((rel >= 0) & (rel < pmax)), txl.then_():
                                txl.ptx.red.shared.or_.b32(
                                    flags.ptr_to([rel >> 5]),
                                    txl.uint32(1) << txl.cast(rel & 31, "uint32"),
                                )
                    txl.cuda.cta_sync()

                def scan_untouched(cb, cnt, want_rank, dst_idx):
                    """Warp 0: walk the bitset of chunk cb (one word of 32 slots per step, lane = slot within the word);
                    record the slots of this CTA's copy units (fast path, want_rank None), or the slot of `want_rank`
                    into cpslots[dst_idx]."""
                    pend = txl.min(pmax, num_slots - cb)
                    with txl.serial(0, (pend + 31) // 32, unroll=False) as b:
                        word = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(word, flags.ptr_to([b]))
                        nvalid = txl.min(txl.int32(32), pend - b * 32)
                        vmask = txl.if_then_else(
                            nvalid >= 32,
                            txl.uint32(FULL),
                            (txl.uint32(1) << txl.cast(nvalid, "uint32")) - txl.uint32(1),
                        )
                        mask = txl.bitwise_and(txl.bitwise_not(word), vmask)
                        untouched = txl.bitwise_and(
                            mask >> txl.cast(lane, "uint32"), txl.uint32(1)
                        ) != txl.uint32(0)
                        below = txl.bitwise_and(
                            mask, (txl.uint32(1) << txl.cast(lane, "uint32")) - txl.uint32(1)
                        )
                        rank = cnt + txl.cast(txl.popcount(below), "int32")
                        with txl.if_(untouched), txl.then_():
                            slot = cb + b * 32 + lane
                            if want_rank is None:
                                lo = rank * DCU
                                hi = lo + DCU
                                me = cta - hole_base

                                c0 = txl.local_scalar(
                                    "int32", init=lo + ((me - lo) % hole_cnt + hole_cnt) % hole_cnt
                                )
                                with txl.if_(me >= 0), txl.then_():
                                    with txl.while_(c0 < hi):
                                        kk = (c0 - me) // hole_cnt
                                        with txl.if_(kk < MAXC), txl.then_():
                                            txl.ptx.st.shared.b32(
                                                cpslots.ptr_to([kk]),
                                                txl.reinterpret(slot, ty="uint32"),
                                            )
                                        txl.assign(c0, c0 + hole_cnt)
                            else:
                                with txl.if_((want_rank >= 0) & (rank == want_rank)), txl.then_():
                                    txl.ptx.st.shared.b32(
                                        cpslots.ptr_to([dst_idx]),
                                        txl.reinterpret(slot, ty="uint32"),
                                    )
                        txl.assign(cnt, cnt + txl.cast(txl.popcount(mask), "int32"))

                ncopy_me = txl.local_scalar("int32", init=txl.int32(0))
                copy_armed = txl.local_scalar("int32", init=txl.int32(0))
                if spec:
                    idx_pre = txl.alloc_local((IDX_PRE,), "int32")
                    a0 = txl.local_scalar("int32", init=txl.int32(1))
                    cands = txl.alloc_local((T,), "int32")
                    cnt = txl.local_scalar("int32", init=txl.int32(0))
                    ucnt = txl.local_scalar("int32")
                prologue = mk.task("prologue", cta)
                prologue.__enter__()

                if spec:
                    total_idx = num_seqs * T
                    mk.take(launch, cta, owns=(PR(ssm_idx[0:total_idx]),))
                    for i in range(IDX_PRE):
                        txl.assign(idx_pre[i], txl.int32(-1))
                        with txl.if_(i * NT + tid < total_idx), txl.then_():
                            txl.ptx.ld.global_.s32(idx_pre[i], ssm_idx.ptr_to([i * NT + tid]))
                    for t in range(T):
                        txl.assign(cands[t], txl.int32(0))
                    with txl.if_((tid == 0) & (cta < num_units)), txl.then_():
                        n0 = unit_coords(cta)[3]
                        mk.take(launch, cta, owns=(PR(num_accepted[n0 : n0 + 1]),))
                        txl.ptx.ld.global_.s32(a0, num_accepted.ptr_to([n0]))
                        for t in range(T):
                            txl.ptx.ld.global_.s32(cands[t], ssm_idx.ptr_to([n0 * T + t]))
                with (
                    txl.if_((lane == 0) & (cta < num_units) & (vec_split or (warp == 0))),
                    txl.then_(),
                ):
                    issue_vec(cta, 0, first=True)

                def issue_first_state():
                    if spec:
                        acc_c = txl.max(txl.min(a0, txl.int32(T)), txl.int32(1))
                        sel = cands[T - 1]
                        for t in range(T - 2, -1, -1):
                            sel = txl.if_then_else(acc_c == t + 1, cands[t], sel)
                        issue_state(cta, sel, 0, first=True)
                        with txl.if_(cta + num_main < num_units), txl.then_():
                            load_acc(cta + num_main)
                        if l2pf:
                            with txl.if_(cta + 2 * num_main < num_units), txl.then_():
                                load_acc2(cta + 2 * num_main)
                    else:
                        issue_state(cta, unit_coords(cta)[3], 0, first=True)

                if spec:
                    # The copy-slot table and the touched-slot bitset belong to the prologue.
                    mk.take(launch, cta, owns=(PW(cpslots[0 : MAXC + 4]), PW(flags[0:FLAG_WORDS])))
                    with txl.if_(tid < MAXC + 4), txl.then_():
                        txl.ptx.st.shared.b32(cpslots.ptr_to([tid]), txl.uint32(0))
                    with txl.serial(0, (num_slots + pmax - 1) // pmax, unroll=False) as chunk:
                        cb = chunk * pmax
                        with txl.if_(tid < FLAG_WORDS), txl.then_():
                            txl.ptx.st.shared.b32(flags.ptr_to([tid]), txl.uint32(0))
                        txl.cuda.cta_sync()
                        with txl.if_((chunk == 0) & (tid == 0) & (cta < num_units)), txl.then_():
                            issue_first_state()
                        total = num_seqs * T
                        for i in range(IDX_PRE):
                            rel = idx_pre[i] - cb
                            with (
                                txl.if_((i * NT + tid < total) & (rel >= 0) & (rel < pmax)),
                                txl.then_(),
                            ):
                                txl.ptx.red.shared.or_.b32(
                                    flags.ptr_to([rel >> 5]),
                                    txl.uint32(1) << txl.cast(rel & 31, "uint32"),
                                )
                        with txl.serial(IDX_PRE, (total + NT - 1) // NT, unroll=False) as i:
                            e = i * NT + tid
                            with txl.if_(e < total), txl.then_():
                                sidx = txl.local_scalar("int32")
                                txl.ptx.ld.global_.s32(sidx, ssm_idx.ptr_to([e]))
                                rel = sidx - cb
                                with txl.if_((rel >= 0) & (rel < pmax)), txl.then_():
                                    txl.ptx.red.shared.or_.b32(
                                        flags.ptr_to([rel >> 5]),
                                        txl.uint32(1) << txl.cast(rel & 31, "uint32"),
                                    )
                        txl.cuda.cta_sync()
                        with txl.if_(warp == 0), txl.then_():
                            scan_untouched(cb, cnt, None, 0)
                        txl.cuda.cta_sync()
                    with txl.if_(tid == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            cpslots.ptr_to([MAXC]), txl.reinterpret(cnt, ty="uint32")
                        )
                    mk.give(launch, cta, owns=(PW(cpslots[MAXC + 1 : MAXC + 4]), PW(flags[0:FLAG_WORDS])))
                    # The CTA barrier publishes the table to every thread (thread 0 gives it, the others nothing).
                    mk.give(l_slots, 0, at=(0,), owns=(PW(cpslots[0 : txl.if_then_else(tid == 0, MAXC + 1, 0)]),))
                    prologue.__exit__(None, None, None)
                    with mk.task("copy_count", tid):
                        mk.take(l_slots, 0, at=(0,), owns=(PR(cpslots[0 : MAXC + 1]),))
                        txl.ptx.ld.shared.b32(ucnt, cpslots.ptr_to([MAXC]))
                        mk.give(launch, tid, owns=(PR(cpslots[0 : MAXC + 1]),))
                    total_copy = ucnt * DCU
                    me0 = cta - hole_base
                    txl.assign(
                        ncopy_me,
                        txl.if_then_else(
                            (me0 >= 0) & (total_copy > me0),
                            (total_copy - me0 + hole_cnt - 1) // hole_cnt,
                            txl.int32(0),
                        ),
                    )
                else:
                    with txl.if_((tid == 0) & (cta < num_units)), txl.then_():
                        issue_first_state()
                    prologue.__exit__(None, None, None)

                def preprocess(t, hv, h):
                    """Warp-level: normalize q/k, decay, per-token scalars of token t from `raw`."""
                    rb = t * (RAW_TOK_B // 2)
                    qw = txl.alloc_local((2,), "uint32", align=8)
                    kw = txl.alloc_local((2,), "uint32", align=8)
                    gw = txl.alloc_local((2,), "uint32", align=8)
                    vw = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(qw[0], qw[1], raw.ptr_to([rb + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(kw[0], kw[1], raw.ptr_to([rb + 128 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(gw[0], gw[1], raw.ptr_to([rb + 256 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(vw[0], vw[1], raw.ptr_to([rb + 384 + lane * 4]))
                    bbits = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(bbits, raw.ptr_to([rb + 512 + (hv % 8)]))
                    qf = txl.alloc_local((4,), "float32")
                    kf = txl.alloc_local((4,), "float32")
                    gf = txl.alloc_local((4,), "float32")
                    vf = txl.alloc_local((4,), "float32")
                    for src, dst in ((qw, qf), (kw, kf), (gw, gf), (vw, vf)):
                        for p2 in range(2):
                            txl.assign(
                                dst[2 * p2],
                                txl.cuda.uint_as_float(txl.shift_left(src[p2], txl.uint32(16))),
                            )
                            txl.assign(
                                dst[2 * p2 + 1],
                                txl.cuda.uint_as_float(
                                    txl.bitwise_and(src[p2], txl.uint32(0xFFFF0000))
                                ),
                            )

                    sq = txl.local_scalar("float32", init=txl.float32(0.0))
                    sk = txl.local_scalar("float32", init=txl.float32(0.0))
                    cpart = txl.local_scalar("float32", init=txl.float32(0.0))
                    for e in range(4):
                        txl.ptx["fma.rn.f32"](sq, qf[e], qf[e], sq)
                        txl.ptx["fma.rn.f32"](sk, kf[e], kf[e], sk)
                        txl.ptx["fma.rn.f32"](cpart, qf[e], kf[e], cpart)
                    for x in (16, 8, 4, 2, 1):
                        txl.ptx["add.f32"](sq, sq, _shfl_bfly(sq, x))
                        txl.ptx["add.f32"](sk, sk, _shfl_bfly(sk, x))
                        txl.ptx["add.f32"](cpart, cpart, _shfl_bfly(cpart, x))
                    rq = txl.local_scalar("float32")
                    rk = txl.local_scalar("float32")
                    tmp = txl.local_scalar("float32")
                    txl.ptx["add.f32"](tmp, sq, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rq, tmp)
                    txl.ptx["mul.f32"](rq, rq, scale)
                    txl.ptx["add.f32"](tmp, sk, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rk, tmp)

                    txl.ptx["mul.f32"](cpart, cpart, rq)
                    txl.ptx["mul.f32"](cpart, cpart, rk)
                    for e in range(4):
                        txl.ptx["mul.f32"](qf[e], qf[e], rq)
                        txl.ptx["mul.f32"](kf[e], kf[e], rk)
                    if gate_lb:
                        gb = T * (RAW_TOK_B // 2)
                        ea = txl.local_scalar("float32")
                        alog = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(alog, raw.ptr_to([gb + 256 + (h % 4) * 2]))
                        txl.ptx["mul.f32"](
                            tmp, txl.reinterpret(alog, ty="float32"), txl.float32(LOG2E)
                        )
                        txl.ptx["ex2.approx.ftz.f32"](ea, tmp)
                        bias = txl.alloc_local((4,), "uint32", align=16)
                        txl.ptx.ld.shared.v4.b32(
                            bias[0], bias[1], bias[2], bias[3], raw.ptr_to([gb + lane * 8])
                        )
                        for e in range(4):
                            x = txl.local_scalar("float32")
                            txl.ptx["add.f32"](x, gf[e], txl.reinterpret(bias[e], ty="float32"))
                            txl.ptx["mul.f32"](x, x, ea)
                            txl.ptx["mul.f32"](x, x, txl.float32(-LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](x, x)
                            txl.ptx["add.f32"](x, x, txl.float32(1.0))
                            txl.ptx["rcp.approx.ftz.f32"](x, x)
                            txl.ptx["mul.f32"](x, x, lower_bound)
                            txl.ptx["mul.f32"](x, x, txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], x)
                    else:
                        for e in range(4):
                            txl.ptx["mul.f32"](gf[e], gf[e], txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], gf[e])
                    for pp in range(2):
                        pair = lane * 2 + pp
                        ent = t * FST + pair * 8 + (pair >> 3) * 4
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + 2]),
                            txl.reinterpret(gf[2 * pp], ty="uint32"),
                            txl.reinterpret(gf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v4.b32(
                            ftab.ptr_to([ent + 4]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                            txl.reinterpret(qf[2 * pp], ty="uint32"),
                            txl.reinterpret(qf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + FST]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                        )
                    txl.ptx.st.shared.v4.b32(
                        vtab.ptr_to([t * D + lane * 4]),
                        txl.reinterpret(vf[0], ty="uint32"),
                        txl.reinterpret(vf[1], ty="uint32"),
                        txl.reinterpret(vf[2], ty="uint32"),
                        txl.reinterpret(vf[3], ty="uint32"),
                    )
                    with txl.if_(lane == 0), txl.then_():
                        bf = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf, txl.cast(bbits, "uint16"))
                        txl.ptx.st.shared.v2.b32(
                            svec.ptr_to([2 * t]),
                            txl.reinterpret(bf, ty="uint32"),
                            txl.reinterpret(cpart, ty="uint32"),
                        )

                S = txl.alloc_local((J * 8,), "uint64", align=8)
                d1 = txl.alloc_local((J,), "uint64", align=8)
                d2 = txl.alloc_local((J,), "uint64", align=8)
                u2 = txl.alloc_local((J,), "uint64", align=8)
                zero2 = _f2(txl.float32(0.0), txl.float32(0.0))

                def vec_ptr(phase, i):
                    cs = txl.bitwise_xor(txl.int32(i // 4), ks >> 2)
                    pair = ks * 8 + cs * 4 + (i % 4)
                    return ftab.ptr_to([phase * FST + pair * 8 + ks * 4])

                def ld_state():
                    for j in range(J):
                        row = warp * rows_per_warp + j * 4 + cw
                        for c in range(2):
                            wds = txl.alloc_local((4,), "uint32", align=16)
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.ld.shared.v4.b32(
                                wds[0],
                                wds[1],
                                wds[2],
                                wds[3],
                                tiles.ptr_to([row * D + ks * 16 + cs * 8]),
                            )
                            for i in range(4):
                                txl.assign(
                                    S[j * 8 + c * 4 + i],
                                    _f2(
                                        txl.cuda.uint_as_float(
                                            txl.shift_left(wds[i], txl.uint32(16))
                                        ),
                                        txl.cuda.uint_as_float(
                                            txl.bitwise_and(wds[i], txl.uint32(0xFFFF0000))
                                        ),
                                    ),
                                )

                def phase0_dots():
                    for j in range(J):
                        txl.assign(d1[j], zero2)
                        txl.assign(d2[j], zero2)
                    for i in range(8):
                        a2 = txl.local_scalar("uint64")
                        k2 = txl.local_scalar("uint64")
                        q2 = txl.local_scalar("uint64")
                        txl.ptx.ld.shared.b64(a2, txl.ptx.addr(vec_ptr(0, i), 8))
                        txl.ptx.ld.shared.v2.b64(k2, q2, txl.ptx.addr(vec_ptr(0, i), 16))
                        for j in range(J):
                            txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2, S[j * 8 + i])
                            txl.ptx.fma.rn.f32x2(d1[j], k2, S[j * 8 + i], d1[j])
                            txl.ptx.fma.rn.f32x2(d2[j], q2, S[j * 8 + i], d2[j])

                def reduce_and_finish(t, hv, n, row0):
                    """Reduce d1/d2 over the 8 k-slice lanes (all-reduce or reduce-scatter); u_t (into u2) and out_t."""
                    bc = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(bc[0], bc[1], svec.ptr_to([2 * t]))
                    beta_t = txl.reinterpret(bc[0], ty="float32")
                    c_t = txl.reinterpret(bc[1], ty="float32")
                    vals = []
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d1[j]), txl.cuda.float2_y(d1[j]))
                        vals.append(r)
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d2[j]), txl.cuda.float2_y(d2[j]))
                        vals.append(r)
                    tok = n * T + t
                    out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                    if allreduce:
                        for s in (1, 2, 4):
                            for i in range(M):
                                txl.ptx["add.f32"](vals[i], vals[i], _shfl_bfly(vals[i], s))
                        for j in range(J):
                            col = warp * rows_per_warp + j * 4 + cw
                            vv = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                            diff = txl.local_scalar("float32")
                            txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), vals[j])
                            uj = txl.local_scalar("float32")
                            txl.ptx["mul.f32"](uj, diff, beta_t)
                            txl.assign(u2[j], _f2(uj, uj))
                            o = txl.local_scalar("float32")
                            txl.ptx["fma.rn.f32"](o, c_t, uj, vals[J + j])
                            ob = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(ob, o)
                            txl.ptx.st.global_.b16(
                                output.ptr_to([out_base + col]), ob, pred=txl.EQ(ks, 0)
                            )
                        return
                    for s in (4, 2, 1):
                        if len(vals) > 1:
                            half = len(vals) // 2
                            b = ((ks // s) & 1) != 0
                            nxt = []
                            for i in range(half):
                                send = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i], vals[i + half])
                                )
                                keep = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i + half], vals[i])
                                )
                                r = txl.local_scalar("float32")
                                txl.ptx["add.f32"](r, keep, _shfl_bfly(send, s))
                                nxt.append(r)
                            vals = nxt
                        else:
                            txl.ptx["add.f32"](vals[0], vals[0], _shfl_bfly(vals[0], s))
                    assert len(vals) == R

                    is_d2 = (ks >> 2) != 0
                    jbase = ((ks & 3) * M) // 8
                    uloc = txl.alloc_local((R,), "float32")
                    for i in range(R):
                        other = txl.local_scalar("float32", init=_shfl_bfly(vals[i], 4))
                        dd1 = txl.if_then_else(is_d2, other, vals[i])
                        dd2 = txl.if_then_else(is_d2, vals[i], other)
                        col = warp * rows_per_warp + (jbase + i) * 4 + cw
                        vv = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                        diff = txl.local_scalar("float32")
                        txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), dd1)
                        txl.ptx["mul.f32"](uloc[i], diff, beta_t)
                        o = txl.local_scalar("float32")
                        txl.ptx["fma.rn.f32"](o, c_t, uloc[i], dd2)
                        ob = txl.local_scalar("uint16")
                        txl.ptx.cvt.rn.bf16.f32(ob, o)
                        txl.ptx.st.global_.b16(
                            output.ptr_to([out_base + col]), ob, pred=txl.LT(ks, 4)
                        )
                    for j in range(J):
                        src = (lane & 0x18) | ((j * 8) // M)
                        uj = txl.local_scalar("float32", init=_shfl_idx(uloc[j % R], src))
                        txl.assign(u2[j], _f2(uj, uj))

                def update_pass(phase, with_dots, tile):
                    """S += k_{phase-1} u_{phase-1}; checkpoint phase-1 packed to bf16 into staging `tile`; then, unless
                    this is the final pass, S <- alpha_phase S and the two dots of token `phase`. (No proxy fence here:
                    the hand-off of this tile happens one phase later.)"""
                    if with_dots:
                        for j in range(J):
                            txl.assign(d1[j], zero2)
                            txl.assign(d2[j], zero2)
                    for c in range(2):
                        kp2 = txl.alloc_local((4,), "uint64", align=8)
                        a2 = txl.alloc_local((4,), "uint64", align=8)
                        k2 = txl.alloc_local((4,), "uint64", align=8)
                        q2 = txl.alloc_local((4,), "uint64", align=8)
                        for ii in range(4):
                            i = c * 4 + ii
                            if with_dots:
                                txl.ptx.ld.shared.v2.b64(kp2[ii], a2[ii], vec_ptr(phase, i))
                                txl.ptx.ld.shared.v2.b64(
                                    k2[ii], q2[ii], txl.ptx.addr(vec_ptr(phase, i), 16)
                                )
                            else:
                                txl.ptx.ld.shared.b64(kp2[ii], vec_ptr(phase, i))
                        for j in range(J):
                            packed = txl.alloc_local((4,), "uint32", align=16)
                            for ii in range(4):
                                i = c * 4 + ii
                                txl.ptx.fma.rn.f32x2(S[j * 8 + i], kp2[ii], u2[j], S[j * 8 + i])
                                txl.assign(
                                    packed[ii],
                                    txl.cuda.float22bfloat162_rn_from_float2(S[j * 8 + i]),
                                )
                                if with_dots:
                                    txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2[ii], S[j * 8 + i])
                                    txl.ptx.fma.rn.f32x2(d1[j], k2[ii], S[j * 8 + i], d1[j])
                                    txl.ptx.fma.rn.f32x2(d2[j], q2[ii], S[j * 8 + i], d2[j])
                            row = warp * rows_per_warp + j * 4 + cw
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.st.shared.v4.b32(
                                tiles.ptr_to([tile * tile_elems + row * D + ks * 16 + cs * 8]),
                                packed[0],
                                packed[1],
                                packed[2],
                                packed[3],
                            )

                def store_warp_rows(tile, dst_slot, hv, row0, carry=True):
                    """Lane 0 of the calling warp: bulk store of this warp's rows_per_warp rows of `tile`."""
                    wrow = row0 + warp * rows_per_warp
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + wrow * D
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + rows_per_warp * D]),))
                    txl.ptx[_BULK_S2G](
                        state_out.ptr_to([dst0]),
                        tiles.ptr_to([tile * tile_elems + warp * rows_per_warp * D]),
                        txl.uint32(rows_per_warp * D * 2),
                    )
                    _commit_store(lambda: mk.give(l_store, warp, owns=staging(tile, True, PR)), carry)

                def early_copy_arm():
                    """Thread 0 after the CTA's last recurrence unit freed tile A: arm the first copy batch as a
                    whole and fetch its first tile now, so the copies overlap the unit's remaining phases."""
                    with txl.if_(ncopy_me > 0), txl.then_():
                        nb0 = txl.min(txl.int32(ntiles), txl.min(ncopy_me, txl.int32(MAXC)))
                        mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                tx=txl.cast(nb0, "uint32") * txl.uint32(tile_bytes))
                        hv_c, part_c = copy_coords(0)
                        slot_c = txl.local_scalar("int32")
                        mk.take(launch, scount, owns=(PR(cpslots[0:1]),))
                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([0]))
                        tile_load(0, slot_c, hv_c, part_c)
                        mk.give(l_state, scount, at=(0,), owns=(PW(tiles[0:tile_elems]),), completion="target")
                        txl.assign(copy_armed, txl.int32(1))

                with txl.serial(0, nmain_me, unroll=False) as sm:
                    u = cta + sm * num_main
                    head, part, hv, n, h = unit_coords(u)
                    row0 = part * cpt
                    has_next = u + num_main < num_units
                    nxt_slot = txl.local_scalar("int32")
                    unit_task = mk.task("unit", u)
                    unit_task.__enter__()
                    # The unit's tables, its output columns of every token and its slot indices.
                    scratch = (PW(ftab[0 : nphase * FST]), PW(vtab[0 : T * D]), PW(svec[0 : 2 * T + 2]))
                    outputs = mk.permission.each(T, lambda t: PW(output[
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 :
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 + cpt]))
                    indices = (PR(ssm_idx[n * T : n * T + T]),) if spec else ()
                    mk.take(launch, u, owns=scratch + (outputs,) + indices)

                    txl.cuda.iket.mark("unit-start")
                    tk = _rng("wait-vec")
                    mk.take(l_vec, vcount, at=(0, vcount & 1), owns=(PW(raw[0:raw_elems]),))
                    txl.assign(vcount, vcount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("preprocess")
                    if spec:
                        txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T]))
                        with txl.if_((tid == 0) & has_next), txl.then_():
                            txl.assign(slot0_next, start_slot(u + num_main, acc_next))
                        if l2pf:
                            with txl.if_((tid == 0) & (u + 2 * num_main < num_units)), txl.then_():
                                txl.assign(slot0_next2, start_slot(u + 2 * num_main, acc_next2))
                                prefetch_l2(u + 2 * num_main, slot0_next2)
                    else:
                        txl.assign(nxt_slot, n)
                    for rnd in range((T + nw - 1) // nw):
                        t = rnd * nw + warp
                        if rnd * nw + nw <= T:
                            preprocess(t, hv, h)
                        else:
                            with txl.if_(t < T), txl.then_():
                                preprocess(t, hv, h)

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()
                    _rng_end(tk)
                    with txl.if_((lane == 0) & has_next & (vec_split or (warp == 0))), txl.then_():
                        issue_vec(u + num_main, vcount)

                    tk = _rng("wait-state")
                    mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0:tile_elems]),))
                    txl.assign(scount, scount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("ld-state")
                    ld_state()

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()
                    _rng_end(tk)
                    with txl.if_(tid == 0), txl.then_():
                        with txl.if_(has_next):
                            with txl.then_():
                                if spec:
                                    issue_state(u + num_main, slot0_next, scount)
                                    with txl.if_(u + 2 * num_main < num_units), txl.then_():
                                        load_acc(u + 2 * num_main)
                                    if l2pf:
                                        with txl.if_(u + 3 * num_main < num_units), txl.then_():
                                            load_acc2(u + 3 * num_main)
                                else:
                                    issue_state(u + num_main, unit_coords(u + num_main)[3], scount)
                                    with txl.if_(u + 2 * num_main < num_units), txl.then_():
                                        prefetch_l2(
                                            u + 2 * num_main, unit_coords(u + 2 * num_main)[3]
                                        )
                            if spec:
                                with txl.else_():
                                    early_copy_arm()

                    tk = _rng("phase0")
                    phase0_dots()
                    reduce_and_finish(0, hv, n, row0)
                    _rng_end(tk)

                    issuer = lane == 0 if warp_auto else tid == 0
                    st_slot = txl.local_scalar("int32")

                    def group_sync():
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def issue_store(tile, carry):
                        if warp_auto:
                            store_warp_rows(tile, st_slot, hv, row0, carry=carry)
                        else:
                            tile_store(tile, st_slot, hv, row0, carry=carry)

                    def handoff(prev_tile, wait_free, carry=None, in_unit=None):
                        """Hand off the staging tile written last phase (fence + bulk store); optionally wait until the
                        tile written two checkpoints ago has been read out (it is about to be rewritten). `carry`: a
                        later occurrence waits for this store; `in_unit`: the group waited for was committed in this
                        unit, whose issuer still holds the tile (no handoff, records/kda_decode_multishape/plan.md)."""
                        txl.ptx.fence.proxy.async_.shared__cta()
                        group_sync()
                        if wait_free:
                            # Warp-uniform (one shuffle): a lane-varying branch costs the uniform datapath.
                            later = txl.uniform(ck) >= 2
                        with txl.if_(issuer), txl.then_():
                            if prev_tile is not None:
                                issue_store(prev_tile, carry)
                            if wait_free:
                                # The CTA's first two checkpoints take a fresh tile (their wait completes no group,
                                # a plain wait); later ones the tile their group two checkpoints back stored.
                                tile = 1 + (ck & 1)
                                # A group this unit committed is its own (a plain commit): a plain wait (records/kda_decode_multishape/plan.md).
                                with txl.if_(later & txl.Not(in_unit)):
                                    with txl.then_():
                                        mk.take(l_store, warp, at=(1, "read"), owns=staging(tile, True, PR))
                                        mk.give(launch, ck, owns=staging(tile, True, PR))
                                    with txl.else_():
                                        txl.ptx.cp.async_.bulk.wait_group.read(1)
                                mk.take(launch, ck, owns=staging(tile, txl.Not(later & in_unit)))
                        if wait_free:
                            group_sync()

                    if T > 1:
                        with txl.serial(1, T, unroll=False) as ph:
                            tile = 1 + (ck & 1)
                            tk = _rng("handoff")
                            with txl.if_(ph >= 2):
                                with txl.then_():
                                    handoff(1 + ((ck - 1) & 1), True, carry=False, in_unit=ph >= 3)
                                with txl.else_():
                                    handoff(None, True, in_unit=ph >= 3)
                            _rng_end(tk)
                            tk = _rng("update")
                            update_pass(ph, True, tile)
                            txl.assign(st_slot, nxt_slot)
                            if spec:
                                txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T + ph]))
                            txl.assign(ck, ck + txl.int32(1))
                            _rng_end(tk)
                            tk = _rng("reduce")
                            reduce_and_finish(ph, hv, n, row0)
                            _rng_end(tk)

                    tile = 1 + (ck & 1)
                    tk = _rng("handoff")
                    if T > 1:
                        handoff(1 + ((ck - 1) & 1), True, carry=True, in_unit=txl.bool(T >= 3))
                    else:
                        handoff(None, True, in_unit=txl.bool(False))
                    _rng_end(tk)
                    tk = _rng("update")
                    update_pass(T, False, tile)
                    txl.assign(st_slot, nxt_slot)
                    _rng_end(tk)
                    tk = _rng("handoff")
                    handoff(tile, False, carry=True)
                    txl.assign(ck, ck + txl.int32(1))
                    _rng_end(tk)

                    txl.cuda.cta_sync()
                    mk.give(launch, u, owns=scratch)
                    unit_task.__exit__(None, None, None)

                def tile_rows(first, count):
                    """MK: tiles [first, first + count)."""
                    return PW(tiles[first * tile_elems : (first + count) * tile_elems])

                if spec:
                    with txl.if_(ncopy_me > 0), txl.then_():
                        with mk.task("copy_wait", cta):
                            # The staging rows of each issuing lane's last two checkpoint stores (a lane without
                            # checkpoint stores waits for no group: a plain wait), relayed to thread 0 by the CTA
                            # barrier.
                            mine = ((ck >= 1) & (warp == 0) if not warp_auto else ck >= 1) & (lane == 0)
                            with txl.if_(lane == 0), txl.then_():
                                with txl.if_(mine):
                                    with txl.then_():
                                        pending = staging(1, True, PR) + staging(2, ck >= 2, PR)
                                        mk.take(l_store, warp, at=(0, "read"), owns=pending)
                                    with txl.else_():
                                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                            mk.give(l_drain, 0, at=(0,), owns=staging(1, mine, PR) + staging(2, mine & (ck >= 2), PR))
                        # The relay's take: thread 0 gets the stored rows in a Task of its own, so the rendezvous's give
                        # and take are in different occurrences (records/kda_decode_multishape/plan.md).
                        with mk.task("copy_drain", cta):
                            stored = txl.if_then_else(tid == 0, txl.min(ck, 2), 0)
                            mk.take(l_drain, 0, at=(0,), owns=(PW(tiles[tile_elems : tile_elems + stored * tile_elems]),))
                            mk.give(launch, cta, owns=(PW(tiles[tile_elems : tile_elems + stored * tile_elems]),))

                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.cuda.cta_sync()
                        nfast = txl.min(ncopy_me, txl.int32(MAXC))
                        with txl.serial(0, (nfast + ntiles - 1) // ntiles, unroll=False) as kb:
                            batch = mk.task("copy_batch", kb)
                            batch.__enter__()
                            tk = _rng("copy-batch")
                            k0 = kb * ntiles
                            nb = txl.min(txl.int32(ntiles), nfast - k0)
                            with txl.if_(tid == 0), txl.then_():
                                pre = (kb == 0) & (copy_armed == 1)
                                # Tile 0 of the first batch comes armed and loaded from the CTA's last unit.
                                first = txl.if_then_else(pre, 1, 0)
                                mk.take(launch, kb, owns=(PW(tiles[first * tile_elems : nb * tile_elems]),
                                                          PR(cpslots[k0 : k0 + nb])))
                                with txl.if_(pre == False), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                    mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                            tx=txl.cast(nb, "uint32") * txl.uint32(tile_bytes))
                                for i in range(ntiles):
                                    with txl.if_((i < nb) & ((i > 0) | (pre == False))), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        tile_load(i, slot_c, hv_c, part_c)
                                        loaded_tile = PW(tiles[i * tile_elems : (i + 1) * tile_elems])
                                        mk.give(l_state, scount, at=(0,), owns=(loaded_tile,), completion="target")
                                mk.give(launch, kb, owns=(PR(cpslots[k0 : k0 + nb]),))
                            # The batch's loads are waited for in a Task of its own (a give and its take belong to
                            # different Tile occurrences); the first batch's tile 0 comes from the last unit (records/kda_decode_multishape/plan.md).
                            batch.__exit__(None, None, None)
                            batch = mk.task("copy_batch_store", kb)
                            batch.__enter__()
                            mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0 : nb * tile_elems]),))
                            txl.assign(scount, scount + txl.int32(1))
                            with txl.if_(tid == 0), txl.then_():
                                mk.take(launch, kb, owns=(PR(cpslots[k0 : k0 + nb]),))
                                for i in range(ntiles):
                                    with txl.if_(i < nb), txl.then_():
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        tile_store(i, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                txl.ptx.cp.async_.bulk.wait_group.read(0)

                            txl.cuda.cta_sync()
                            mk.give(launch, kb, owns=(PW(tiles[0 : nb * tile_elems]),))
                            batch.__exit__(None, None, None)
                            _rng_end(tk)

                        with txl.if_(ncopy_me > MAXC), txl.then_():
                            txl.cuda.cta_sync()
                            with txl.serial(MAXC, ncopy_me, unroll=False) as kc:
                                slow = mk.task("copy_slow", kc)
                                slow.__enter__()
                                # The bitset and the scan's slot word; then thread 0 the copy's tile A.
                                slow_owns = (PW(flags[0:FLAG_WORDS]), PW(cpslots[MAXC + 1 : MAXC + 2]))
                                mk.take(launch, kc, owns=slow_owns + (PR(ssm_idx[0 : num_seqs * T]),))
                                rank = (kc * hole_cnt + (cta - hole_base)) // DCU
                                cnt3 = txl.local_scalar("int32", init=txl.int32(0))
                                with txl.serial(
                                    0, (num_slots + pmax - 1) // pmax, unroll=False
                                ) as chunk:
                                    cb = chunk * pmax
                                    build_flags(cb)
                                    with txl.if_(warp == 0), txl.then_():
                                        scan_untouched(cb, cnt3, rank, MAXC + 1)
                                    txl.cuda.cta_sync()
                                mk.give(launch, kc, owns=slow_owns)
                                # Thread 0 loads the copy's tile and the rest waits for it, each in a Task of its own
                                # (a give and its take belong to different Tile occurrences, records/kda_decode_multishape/plan.md).
                                slow.__exit__(None, None, None)
                                slow = mk.task("copy_slow_load", kc)
                                slow.__enter__()
                                with txl.if_(tid == 0), txl.then_():
                                    mk.take(launch, kc, owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    mk.give(l_state, scount, at=(0,), owns=(), completion="target", tx=tile_bytes)
                                    tile_load(0, slot_c, hv_c, part_c)
                                    mk.give(l_state, scount, at=(0,), completion="target",
                                            owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                slow.__exit__(None, None, None)
                                slow = mk.task("copy_slow_store", kc)
                                slow.__enter__()
                                mk.take(l_state, scount, at=(0, scount & 1),
                                        owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                txl.assign(scount, scount + txl.int32(1))
                                with txl.if_(tid == 0), txl.then_():
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    tile_store(0, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.cuda.cta_sync()
                                mk.give(launch, kc, owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                slow.__exit__(None, None, None)
                tk = _rng("drain")
                with txl.if_(tid == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                _rng_end(tk)

            main_role()

        return kda_decode_persist

    OVERRIDE = {}
    _COMPILED = {}

    def _pick_cpt(N, T, HV):
        heads = N * HV
        if heads <= 16:
            return 32
        return 64

    def _ctas_per_sm(cpt, T, gate_lb, nw=4):
        by_smem = (227 * 1024) // (_smem_bytes(T, cpt, gate_lb, _ntiles(T)) + 1024)
        if nw == 4:
            by_regs = {16: 6, 32: 5, 64: 3, 128: 2}[cpt]
            if T == 1:
                by_regs = {16: 8, 32: 8, 64: 4, 128: 2}[cpt]
        else:
            by_regs = {32: 3, 64: 2, 128: 1}[cpt]
        return max(1, min(by_smem, by_regs))

    def _compile(*, backend_config=None, **kw):
        backend_config = resolve_backend_config(backend_config)
        cache_config = backend_config_key(backend_config)
        key = tuple(sorted(kw.items()))
        exe = _COMPILED.get((cache_config, key))
        if exe is None:
            kernel = build_kernel(**kw, backend_config=backend_config)
            target = cuda_target(backend_config=backend_config)
            exe = tvm_tirx.tirx.compile(kernel.mod, target=target, pipeline="tirx")
            _COMPILED[(cache_config, key)] = exe
        return exe

    def setup(data, N, T, *, backend_config=None):
        q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
        initial_state, final_state, output = (
            data["initial_state"],
            data["final_state"],
            data["output"],
        )
        H, HV = q.shape[-2], v.shape[-2]
        P = initial_state.shape[0]
        device = q.device
        gate_lb = data["A_log"] is not None
        spec = T > 1
        cpt = int(OVERRIDE.get("cpt", _pick_cpt(N, T, HV)))
        split = D // cpt
        num_units = N * HV * split
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        nw = int(OVERRIDE.get("nw", 4))
        per_sm = int(OVERRIDE.get("ctas_per_sm", _ctas_per_sm(cpt, T, gate_lb, nw)))
        copy_est = max(P - N * T, 0) * HV * split if spec else 0
        num_main = min(num_units + copy_est, per_sm * sms)
        per_sm = min(per_sm, max(1, -(-num_main // sms)))
        extra = {
            k: bool(OVERRIDE[k]) for k in ("allreduce", "vec_split", "warp_auto") if k in OVERRIDE
        }
        if "warp_auto" not in extra:
            extra["warp_auto"] = (num_units + copy_est) <= 6 * num_main
        if "vec_split" not in extra:
            extra["vec_split"] = extra["warp_auto"] or (
                T == 6 and num_units + copy_est <= 10 * num_main
            )
        if "ntiles" in OVERRIDE:
            extra["ntiles"] = int(OVERRIDE["ntiles"])
        extra["nw"] = nw
        if "l2pf" in OVERRIDE:
            extra["l2pf"] = bool(OVERRIDE["l2pf"])
        else:
            extra["l2pf"] = T == 2 and num_units >= 8 * num_main
        exe = _compile(
            T=T,
            H=H,
            HV=HV,
            gate_lb=gate_lb,
            cpt=cpt,
            num_units=num_units,
            num_main=num_main,
            per_sm=per_sm,
            copy_est=copy_est,
            **extra,
            backend_config=backend_config,
        )

        dummy_f32 = torch.zeros(4, dtype=torch.float32, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        a_log = data["A_log"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        dt_bias = data["dt_bias"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        ssm = data["ssm_state_indices"].contiguous().view(-1) if spec else dummy_i32
        acc = data["num_accepted_tokens"].contiguous().view(-1) if spec else dummy_i32
        lower_bound = float(data["lower_bound"]) if data["lower_bound"] is not None else 0.0
        scale = float(data["scale"])
        args = (
            q.view(-1),
            k.view(-1),
            v.view(-1),
            g.view(-1),
            beta.view(-1),
            a_log,
            dt_bias,
            initial_state.view(-1),
            final_state.view(-1),
            output.view(-1),
            ssm,
            acc,
            scale,
            lower_bound,
            int(P),
            int(N),
        )
        keep = (q, k, v, g, beta, a_log, dt_bias, initial_state, final_state, output, ssm, acc)

        def run():
            exe(*args)

        run._keep = keep
        run()
        torch.cuda.synchronize(device)
        return run

    return setup


def _make_dyn(*, backend_config=None):
    """KDA recurrent decode, family "colreg-persist" (v4, warp-autonomous phases): persistent register-resident recurrence.

    Unit = (sequence n, value head hv, column slice of CPT rows). A persistent CTA (4 warps)
    walks units u = cta, cta + num_main, ... . For each unit the fp32 state of its CPT rows x
    128 k stays in registers across all T tokens: lane (ks = lane & 7, cw = lane >> 3) holds
    k-slice [16 ks, 16 ks + 16) of the J = CPT / 16 rows v = warp * CPT/4 + j * 4 + cw, with
    register chunk c holding k-chunk c ^ (ks >> 2) so quarter-warp shared accesses are
    bank-conflict free on the plain row-major staging tiles.

    Pipeline per unit (tile A = input, tiles B/C = checkpoint staging):
      1. wait raw vectors (TMA-prefetched during the previous unit) -> preprocess into the
         per-phase vector table; then issue the raw-vector prefetch of the next unit.
      2. wait the state tile (TMA-prefetched during the previous unit) -> registers; then
         issue the next unit's state load into tile A.
      3. phase 0: S <- alpha_0 S ; d1 += k_0 S ; d2 += q_0 S ; reduce-scatter -> u_0, out_0.
      4. phase p: S <- S + k_{p-1} u_{p-1} (checkpoint p-1 packed to bf16 into a staging tile
         and written with cp.async.bulk), S <- alpha_p S, dots, reduce -> u_p, out_p.
      5. final update + checkpoint T-1.
    Within a unit every warp runs its phases autonomously: its rows are contiguous in the staging
    tile and in the pool slot, so lane 0 of each warp issues the warp's own cp.async.bulk checkpoint
    store after a warp-level sync; CTA barriers remain only at unit boundaries (vector table, tile A).
    Untouched pool slots (the harness poisons final_state before every check) are copied by the
    same persistent CTAs: after its recurrence units a CTA processes tile-sized copy units
    (TMA load into tile A, TMA store out), prefetched exactly like state loads. Each CTA resolves
    the pool slots of its copy units once at start with a warp-parallel ballot scan over the
    touched-slot flags (built in tile B from ssm_state_indices).
    """

    import torch

    import tirx_kernels.tirx_lite as txl
    import tvm_tirx

    D = 128
    LOG2E = 1.4426950408889634
    FULL = 0xFFFFFFFF
    _BULK_G2S = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    _BULK_S2G = "cp.async.bulk.global.shared::cta.bulk_group"
    FST = 64 * 8 + 8 * 4
    RAW_TOK_B = 4 * 256 + 16
    GATE_B = 512 + 16
    MAXC = 16
    MAXR = 64
    MAXH = 6
    IDX_PRE = 8

    def _shfl_bfly(val_f32, xor):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.uint32(xor),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _shfl_idx(val_f32, src_lane):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.cast(src_lane, "uint32"),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _f2(a, b):
        return txl.cuda.make_float2(a, b)

    def _rng(name):
        """IKET range token (stripped by the production pipeline)."""
        token = txl.alloc_local([1], "uint32")
        txl.assign(token[0], txl.cuda.iket.range_start(name))
        return token

    def _rng_end(token):
        txl.cuda.iket.range_end(token[0])

    def build_kernel(
        *,
        T,
        H,
        HV,
        gate_lb,
        cpt,
        num_units,
        num_main,
        per_sm,
        copy_est=0,
        allreduce=None,
        bar_arrive=False,
        warp_auto=True,
        vec_split=True,
        nw=4,
        l2pf=False,
        backend_config=None,
    ):
        l2pf = False
        static_tickets = bool(OVERRIDE.get("static_tickets", False))
        assert D % cpt == 0 and cpt % (4 * nw) == 0, "each warp needs a multiple of 4 rows"
        G = HV // H
        NT = 32 * nw
        rows_per_warp = cpt // nw
        J = rows_per_warp // 4
        M = 2 * J
        R = max(1, M // 8)
        split = D // cpt
        tile_elems = cpt * D
        tile_bytes = tile_elems * 2
        raw_bytes = T * RAW_TOK_B + (GATE_B if gate_lb else 0)
        raw_elems = raw_bytes // 2
        nphase = T + 1
        load_piece = min(tile_bytes, 16384)
        assert tile_bytes % load_piece == 0
        n_pieces = tile_bytes // load_piece
        num_ctas = num_main
        pmax = tile_bytes // 4
        spec = T > 1
        DCU = HV * split
        if allreduce is None:
            allreduce = J <= 2
        if num_main > num_units:
            hole_base0 = num_units
        else:
            hole_base0 = num_units % num_main
        hole_cnt0 = num_main - hole_base0

        if hole_cnt0 == 0 or copy_est > hole_cnt0 * max(MAXH, T + 1):
            hole_base0, hole_cnt0 = 0, num_main

        @txl.kernel()
        def kda_decode_persist(
            q: txl.Tensor((txl.int64(),), "bfloat16"),
            k: txl.Tensor((txl.int64(),), "bfloat16"),
            v: txl.Tensor((txl.int64(),), "bfloat16"),
            g: txl.Tensor((txl.int64(),), "bfloat16"),
            beta: txl.Tensor((txl.int64(),), "bfloat16"),
            a_log: txl.Tensor((txl.int64(),), "float32"),
            dt_bias: txl.Tensor((txl.int64(),), "float32"),
            state_in: txl.Tensor((txl.int64(),), "bfloat16"),
            state_out: txl.Tensor((txl.int64(),), "bfloat16"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            ssm_idx: txl.Tensor((txl.int64(),), "int32"),
            num_accepted: txl.Tensor((txl.int64(),), "int32"),
            sched: txl.Tensor((txl.int64(),), "int32"),
            scale: "float32",
            lower_bound: "float32",
            num_slots: "int32",
            num_seqs: "int32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=num_ctas, block=nw * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=per_sm),
                backend_config=backend_config,
            )

            cta = txl.cta_id()
            tid = txl.thread_id()
            warp = txl.warp_id()
            lane = txl.lane_id()
            smem = txl.smem_pool()
            tiles = smem.alloc((3 * tile_elems,), "bfloat16", align=1024)
            raw = smem.alloc((raw_elems,), "bfloat16", align=128)
            ftab = smem.alloc((nphase * FST,), "float32", align=16)
            vtab = smem.alloc((T * D,), "float32", align=16)
            svec = smem.alloc((2 * T + 2,), "float32", align=16)
            cpslots = smem.alloc((MAXR + 4,), "int32", align=16)
            mailbox = smem.alloc((4,), "int32", align=16)
            bar_state = txl.MBarrier(smem, 1)
            bar_state.init(1)
            bar_vec = txl.MBarrier(smem, 1)
            bar_vec.init(nw if vec_split else 1)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.cta_sync()
            # MK links (records/kda_decode_multishape/plan.md): the launch, the vector and state TMA barriers, the checkpoint bulk-store groups.
            launch = mk.link()
            l_vec = mk.link(mk.contracts.Mbarrier, bar_vec)
            l_state = mk.link(mk.contracts.Mbarrier, bar_state)
            l_store = mk.link(mk.contracts.BulkGroup)
            l_slots = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)
            l_end = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)
            l_cend = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)

            def main_role():
                ks = lane & 7
                cw = lane >> 3
                nmain_me = txl.max((num_units - cta + num_main - 1) // num_main, txl.int32(0))
                ck = txl.local_scalar("int32", init=txl.int32(0))
                scount = txl.local_scalar("int32", init=txl.int32(0))
                vcount = txl.local_scalar("int32", init=txl.int32(0))
                slot0_next = txl.local_scalar("int32", init=txl.int32(0))
                acc_next = txl.local_scalar("int32", init=txl.int32(1))
                acc_next2 = txl.local_scalar("int32", init=txl.int32(1))
                slot0_next2 = txl.local_scalar("int32", init=txl.int32(0))

                def unit_coords(uu):
                    head = uu // split
                    part = uu % split
                    hv = head % HV
                    n = head // HV
                    return head, part, hv, n, hv // G

                def staging(tile, on, kind=PW):
                    """MK: the staging rows one checkpoint issuer stores (its warp's rows, or the whole tile); none
                    unless `on`."""
                    r0 = tile * tile_elems + (warp * rows_per_warp * D if warp_auto else 0)
                    size = rows_per_warp * D if warp_auto else tile_elems
                    return (kind(tiles[r0 : r0 + txl.if_then_else(on, size, 0)]),)

                def vec_pieces(uu, toks, gate):
                    """MK: the `raw` slices the TMAs of tokens `toks` (and of the gate parameters) write, and their sources."""
                    _, _, hv, n, h = unit_coords(uu)
                    dst, src = [], []
                    for t in toks:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        b0 = txl.cast(tok, "int64") * HV + hv
                        b0 = b0 - b0 % 8
                        rb = t * (RAW_TOK_B // 2)
                        dst.append(PW(raw[rb : rb + RAW_TOK_B // 2]))
                        src += [PR(q[qk_off : qk_off + D]), PR(k[qk_off : qk_off + D]), PR(g[vg_off : vg_off + D]),
                                PR(v[vg_off : vg_off + D]), PR(beta[b0 : b0 + 8])]
                    if gate:
                        gb = T * (RAW_TOK_B // 2)
                        dst.append(PW(raw[gb : gb + GATE_B // 2]))
                        src += [PR(dt_bias[h * D : h * D + D]), PR(a_log[h - h % 4 : h - h % 4 + 4])]
                    return tuple(dst), tuple(src)

                def issue_vec(uu, vid, first=False):
                    """Lane 0 of warp w: TMA-prefetch tokens t = w, w+4, ... of unit uu's raw q/k/g/v/beta into `raw`;
                    warp 0 also fetches the gate parameters. Each issuing lane arrives with its own byte count."""
                    _, _, hv, n, h = unit_coords(uu)
                    nwi = nw if vec_split else 1
                    for w in range(nwi):
                        toks = [t for t in range(T) if t % nwi == w]
                        nbytes = len(toks) * RAW_TOK_B + (
                            (GATE_B if gate_lb else 0) if w == 0 else 0
                        )
                        with txl.if_(warp == w), txl.then_():
                            dst, src = vec_pieces(uu, toks, gate_lb and w == 0)
                            mk.take(launch, vid, owns=src + (dst if first else ()))
                            mk.give(l_vec, vid, at=(0,), owns=(), completion="target", tx=nbytes)
                            for t in toks:
                                _issue_vec_token(n, hv, h, t)
                            if gate_lb and w == 0:
                                gb = T * (RAW_TOK_B // 2)
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb]),
                                    dt_bias.ptr_to([h * D]),
                                    txl.uint32(512),
                                    bar_vec.ptr_to([0]),
                                )
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb + 256]),
                                    a_log.ptr_to([h - (h % 4)]),
                                    txl.uint32(16),
                                    bar_vec.ptr_to([0]),
                                )
                            mk.give(l_vec, vid, at=(0,), owns=dst, completion="target")

                def _issue_vec_token(n, hv, h, t):
                    if True:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        rb = t * (RAW_TOK_B // 2)
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb]),
                            q.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 128]),
                            k.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 256]),
                            g.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 384]),
                            v.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        bidx = txl.cast(tok, "int64") * HV + hv
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 512]),
                            beta.ptr_to([bidx - (bidx % 8)]),
                            txl.uint32(16),
                            bar_vec.ptr_to([0]),
                        )

                def tile_load(tile, slot, hv, part):
                    """Thread 0: TMA load of cpt rows of (slot, hv) from initial_state into `tile` (no expect_tx)."""
                    src0 = (txl.cast(slot, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, slot, owns=(PR(state_in[src0 : src0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )

                def copy_item(cid):
                    """Copy item id (0-based over total_copy) -> (untouched-slot rank, hv, part)."""
                    return cid // DCU, (cid % DCU) // split, cid % split

                def issue_state(uu, slot0, sid, first=False):
                    """Thread 0: TMA load of the unit's state rows into tile A."""
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, sid, owns=(PR(state_in[s0 : s0 + tile_elems]),)
                            + ((PW(tiles[0:tile_elems]),) if first else ()))
                    mk.give(l_state, sid, at=(0,), owns=(), completion="target", tx=tile_bytes)
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )
                    mk.give(l_state, sid, at=(0,), owns=(PW(tiles[0:tile_elems]),), completion="target")

                def start_slot(uu, acc_val):
                    _, _, _, n, _ = unit_coords(uu)
                    if not spec:
                        return n
                    mk.take(launch, uu, owns=(PR(ssm_idx[n * T : n * T + T]),))
                    acc_c = txl.max(txl.min(acc_val, txl.int32(T)), txl.int32(1))
                    s = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(s, ssm_idx.ptr_to([n * T + acc_c - 1]))
                    return s

                def load_acc(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next, num_accepted.ptr_to([n]))

                def load_acc2(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next2, num_accepted.ptr_to([n]))

                def prefetch_copy(cid, sid, first=False):
                    """Thread 0: TMA load of copy item cid's tile into tile A (only for cached ranks)."""
                    rank_c, hv_c, part_c = copy_item(cid)
                    with txl.if_(rank_c < MAXR):
                        with txl.then_():
                            slot_c = txl.local_scalar("int32")
                            mk.take(launch, cid, owns=(PR(cpslots[rank_c : rank_c + 1]),)
                                    + ((PW(tiles[0:tile_elems]),) if first else ()))
                            txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([rank_c]))
                            mk.give(l_state, sid, at=(0,), owns=(), completion="target", tx=tile_bytes)
                            tile_load(0, slot_c, hv_c, part_c)
                            mk.give(l_state, sid, at=(0,), owns=(PW(tiles[0:tile_elems]),), completion="target")
                        if not first:
                            with txl.else_():
                                # A rescanning copy loads tile A itself: thread 0 returns it.
                                mk.give(launch, cid, owns=(PW(tiles[0:tile_elems]),))

                # ---- dynamic tickets: two items ahead of the (static) first item ------------------------------
                tk1 = txl.local_scalar("int32", init=txl.int32(0))
                tk2 = txl.local_scalar("int32", init=txl.int32(0))
                if static_tickets:
                    txl.assign(tk1, cta)
                    txl.assign(tk2, cta + num_main)
                else:
                    with txl.if_(tid == 0), txl.then_():
                        txl.ptx.atom.global_.add.s32(tk1, sched.ptr_to([0]), txl.int32(1))
                        txl.ptx.atom.global_.add.s32(tk2, sched.ptr_to([0]), txl.int32(1))

                total_copy = txl.local_scalar("int32", init=txl.int32(0))
                if spec:
                    idx_pre = txl.alloc_local((IDX_PRE,), "int32")
                    cnt = txl.local_scalar("int32", init=txl.int32(0))
                    ucnt = txl.local_scalar("int32")
                nxt = txl.local_scalar("int32")
                nxt2 = txl.local_scalar("int32")
                prologue = mk.task("prologue", cta)
                prologue.__enter__()
                if spec:
                    total_idx = num_seqs * T
                    mk.take(launch, cta, owns=(PR(ssm_idx[0:total_idx]),))
                    for i in range(IDX_PRE):
                        txl.assign(idx_pre[i], txl.int32(-1))
                        with txl.if_(i * NT + tid < total_idx), txl.then_():
                            txl.ptx.ld.global_.s32(idx_pre[i], ssm_idx.ptr_to([i * NT + tid]))

                with (
                    txl.if_((lane == 0) & (cta < num_units) & (vec_split or (warp == 0))),
                    txl.then_(),
                ):
                    issue_vec(cta, 0, first=True)
                with txl.if_((tid == 0) & (cta < num_units)), txl.then_():
                    if spec:
                        n0 = unit_coords(cta)[3]
                        mk.take(launch, cta, owns=(PR(num_accepted[n0 : n0 + 1]),))
                        a0 = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(a0, num_accepted.ptr_to([n0]))
                        cands = txl.alloc_local((T,), "int32")
                        for t in range(T):
                            txl.ptx.ld.global_.s32(cands[t], ssm_idx.ptr_to([n0 * T + t]))
                        acc_c = txl.max(txl.min(a0, txl.int32(T)), txl.int32(1))
                        sel = cands[T - 1]
                        for t in range(T - 2, -1, -1):
                            sel = txl.if_then_else(acc_c == t + 1, cands[t], sel)
                        issue_state(cta, sel, 0, first=True)
                    else:
                        issue_state(cta, unit_coords(cta)[3], 0, first=True)

                def build_flags(cb):
                    """All threads: touched-slot flags for slots [cb, cb + pmax) as u32 in tile B."""
                    nz = txl.min(txl.int32(pmax), num_slots - cb)
                    with txl.serial(0, (nz + NT - 1) // NT, unroll=False) as i:
                        pz = i * NT + tid
                        with txl.if_(pz < nz), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * pz]), txl.uint32(0)
                            )
                    txl.cuda.cta_sync()
                    total = num_seqs * T
                    for i in range(IDX_PRE):
                        rel = idx_pre[i] - cb
                        with txl.if_((i * NT + tid < total) & (rel >= 0) & (rel < pmax)), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                            )
                    with txl.serial(IDX_PRE, (total + NT - 1) // NT, unroll=False) as i:
                        e = i * NT + tid
                        with txl.if_(e < total), txl.then_():
                            sidx = txl.local_scalar("int32")
                            txl.ptx.ld.global_.s32(sidx, ssm_idx.ptr_to([e]))
                            rel = sidx - cb
                            with txl.if_((rel >= 0) & (rel < pmax)), txl.then_():
                                txl.ptx.st.shared.b32(
                                    tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                                )
                    txl.cuda.cta_sync()

                def scan_untouched(cb, cnt, want_rank, dst_idx):
                    """Warp 0: walk the flags of chunk cb.  want_rank None: cache the slots of ranks < MAXR in
                    cpslots[rank]; otherwise record the slot of `want_rank` into cpslots[dst_idx]."""
                    pend = txl.min(pmax, num_slots - cb)
                    with txl.serial(0, (pend + 31) // 32, unroll=False) as b:
                        pl = b * 32 + lane
                        valid = pl < pend
                        flag = txl.local_scalar("uint32", init=txl.uint32(1))
                        with txl.if_(valid), txl.then_():
                            txl.ptx.ld.shared.b32(flag, tiles.ptr_to([tile_elems + 2 * pl]))
                        untouched = flag == txl.uint32(0)
                        upred = txl.local_scalar(
                            "uint32", init=txl.if_then_else(untouched, txl.uint32(1), txl.uint32(0))
                        )
                        mask = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(mask, txl.ptx.pred(upred), txl.uint32(FULL))
                        below = txl.bitwise_and(
                            mask, (txl.uint32(1) << txl.cast(lane, "uint32")) - txl.uint32(1)
                        )
                        rank = cnt + txl.cast(txl.popcount(below), "int32")
                        with txl.if_(untouched), txl.then_():
                            slot = cb + pl
                            if want_rank is None:
                                with txl.if_(rank < MAXR), txl.then_():
                                    txl.ptx.st.shared.b32(
                                        cpslots.ptr_to([rank]), txl.reinterpret(slot, ty="uint32")
                                    )
                            else:
                                with txl.if_((want_rank >= 0) & (rank == want_rank)), txl.then_():
                                    txl.ptx.st.shared.b32(
                                        cpslots.ptr_to([dst_idx]),
                                        txl.reinterpret(slot, ty="uint32"),
                                    )
                        txl.assign(cnt, cnt + txl.cast(txl.popcount(mask), "int32"))

                if spec:
                    # The copy-slot table, the ticket words and the flags (tile B) belong to the prologue.
                    mk.take(launch, cta, owns=(PW(cpslots[0 : MAXR + 4]), PW(mailbox[0:2]),
                                               PW(tiles[tile_elems : 2 * tile_elems])))
                    with txl.serial(0, (num_slots + pmax - 1) // pmax, unroll=False) as chunk:
                        cb = chunk * pmax
                        build_flags(cb)
                        with txl.if_(warp == 0), txl.then_():
                            scan_untouched(cb, cnt, None, 0)
                        txl.cuda.cta_sync()
                    with txl.if_(tid == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            cpslots.ptr_to([MAXR + 1]), txl.reinterpret(cnt, ty="uint32")
                        )
                        txl.ptx.st.shared.b32(
                            mailbox.ptr_to([0]), txl.reinterpret(tk1, ty="uint32")
                        )
                        txl.ptx.st.shared.b32(
                            mailbox.ptr_to([1]), txl.reinterpret(tk2, ty="uint32")
                        )
                    mk.give(launch, cta, owns=(PW(cpslots[MAXR : MAXR + 1]), PW(cpslots[MAXR + 2 : MAXR + 4]),
                                               PW(tiles[tile_elems : 2 * tile_elems])))
                    # The CTA barrier publishes the table and the first tickets to every thread (thread 0 gives
                    # them, the others nothing).
                    published = (PW(cpslots[0 : txl.if_then_else(tid == 0, MAXR, 0)]),
                                 PW(cpslots[MAXR + 1 : MAXR + 1 + txl.if_then_else(tid == 0, 1, 0)]),
                                 PW(mailbox[0 : txl.if_then_else(tid == 0, 2, 0)]))
                    mk.give(l_slots, 0, at=(0,), owns=published)
                    prologue.__exit__(None, None, None)
                    copy_count = mk.task("copy_count", tid)
                    copy_count.__enter__()
                    slots_read = (PR(cpslots[0:MAXR]), PR(cpslots[MAXR + 1 : MAXR + 2]), PR(mailbox[0:2]))
                    mk.take(l_slots, 0, at=(0,), owns=slots_read)
                    txl.ptx.ld.shared.b32(ucnt, cpslots.ptr_to([MAXR + 1]))
                    txl.assign(total_copy, txl.uniform(ucnt) * DCU)
                else:
                    with txl.if_(tid == 0), txl.then_():
                        mk.take(launch, cta, owns=(PW(mailbox[0:2]),))
                        txl.ptx.st.shared.b32(
                            mailbox.ptr_to([0]), txl.reinterpret(tk1, ty="uint32")
                        )
                        txl.ptx.st.shared.b32(
                            mailbox.ptr_to([1]), txl.reinterpret(tk2, ty="uint32")
                        )
                    published = (PW(mailbox[0 : txl.if_then_else(tid == 0, 2, 0)]),)
                    mk.give(l_slots, 0, at=(0,), owns=published)
                    prologue.__exit__(None, None, None)
                    copy_count = mk.task("copy_count", tid)
                    copy_count.__enter__()
                    slots_read = (PR(mailbox[0:2]),)
                    mk.take(l_slots, 0, at=(0,), owns=slots_read)
                total_items = num_units + total_copy
                txl.ptx.ld.shared.b32(nxt, mailbox.ptr_to([0]))
                txl.ptx.ld.shared.b32(nxt2, mailbox.ptr_to([1]))
                mk.give(launch, tid, owns=slots_read)
                copy_count.__exit__(None, None, None)
                txl.assign(nxt, txl.uniform(nxt) + num_main)
                txl.assign(nxt2, txl.uniform(nxt2) + num_main)
                cur = txl.local_scalar("int32", init=txl.uniform(cta))
                with txl.if_(tid == 0), txl.then_():
                    with mk.task("first_copy", cta):
                        if spec:
                            with txl.if_(nxt < num_units), txl.then_():
                                load_acc(nxt)
                            with txl.if_((cta >= num_units) & (cta < total_items)), txl.then_():
                                prefetch_copy(cta - num_units, 0, first=True)

                def preprocess(t, hv, h):
                    """Warp-level: normalize q/k, decay, per-token scalars of token t from `raw`."""
                    rb = t * (RAW_TOK_B // 2)
                    qw = txl.alloc_local((2,), "uint32", align=8)
                    kw = txl.alloc_local((2,), "uint32", align=8)
                    gw = txl.alloc_local((2,), "uint32", align=8)
                    vw = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(qw[0], qw[1], raw.ptr_to([rb + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(kw[0], kw[1], raw.ptr_to([rb + 128 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(gw[0], gw[1], raw.ptr_to([rb + 256 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(vw[0], vw[1], raw.ptr_to([rb + 384 + lane * 4]))
                    bbits = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(bbits, raw.ptr_to([rb + 512 + (hv % 8)]))
                    qf = txl.alloc_local((4,), "float32")
                    kf = txl.alloc_local((4,), "float32")
                    gf = txl.alloc_local((4,), "float32")
                    vf = txl.alloc_local((4,), "float32")
                    for src, dst in ((qw, qf), (kw, kf), (gw, gf), (vw, vf)):
                        for p2 in range(2):
                            txl.assign(
                                dst[2 * p2],
                                txl.cuda.uint_as_float(txl.shift_left(src[p2], txl.uint32(16))),
                            )
                            txl.assign(
                                dst[2 * p2 + 1],
                                txl.cuda.uint_as_float(
                                    txl.bitwise_and(src[p2], txl.uint32(0xFFFF0000))
                                ),
                            )

                    sq = txl.local_scalar("float32", init=txl.float32(0.0))
                    sk = txl.local_scalar("float32", init=txl.float32(0.0))
                    cpart = txl.local_scalar("float32", init=txl.float32(0.0))
                    for e in range(4):
                        txl.ptx["fma.rn.f32"](sq, qf[e], qf[e], sq)
                        txl.ptx["fma.rn.f32"](sk, kf[e], kf[e], sk)
                        txl.ptx["fma.rn.f32"](cpart, qf[e], kf[e], cpart)
                    for x in (16, 8, 4, 2, 1):
                        txl.ptx["add.f32"](sq, sq, _shfl_bfly(sq, x))
                        txl.ptx["add.f32"](sk, sk, _shfl_bfly(sk, x))
                        txl.ptx["add.f32"](cpart, cpart, _shfl_bfly(cpart, x))
                    rq = txl.local_scalar("float32")
                    rk = txl.local_scalar("float32")
                    tmp = txl.local_scalar("float32")
                    txl.ptx["add.f32"](tmp, sq, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rq, tmp)
                    txl.ptx["mul.f32"](rq, rq, scale)
                    txl.ptx["add.f32"](tmp, sk, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rk, tmp)

                    txl.ptx["mul.f32"](cpart, cpart, rq)
                    txl.ptx["mul.f32"](cpart, cpart, rk)
                    for e in range(4):
                        txl.ptx["mul.f32"](qf[e], qf[e], rq)
                        txl.ptx["mul.f32"](kf[e], kf[e], rk)
                    if gate_lb:
                        gb = T * (RAW_TOK_B // 2)
                        ea = txl.local_scalar("float32")
                        alog = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(alog, raw.ptr_to([gb + 256 + (h % 4) * 2]))
                        txl.ptx["mul.f32"](
                            tmp, txl.reinterpret(alog, ty="float32"), txl.float32(LOG2E)
                        )
                        txl.ptx["ex2.approx.ftz.f32"](ea, tmp)
                        bias = txl.alloc_local((4,), "uint32", align=16)
                        txl.ptx.ld.shared.v4.b32(
                            bias[0], bias[1], bias[2], bias[3], raw.ptr_to([gb + lane * 8])
                        )
                        for e in range(4):
                            x = txl.local_scalar("float32")
                            txl.ptx["add.f32"](x, gf[e], txl.reinterpret(bias[e], ty="float32"))
                            txl.ptx["mul.f32"](x, x, ea)
                            txl.ptx["mul.f32"](x, x, txl.float32(-LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](x, x)
                            txl.ptx["add.f32"](x, x, txl.float32(1.0))
                            txl.ptx["rcp.approx.ftz.f32"](x, x)
                            txl.ptx["mul.f32"](x, x, lower_bound)
                            txl.ptx["mul.f32"](x, x, txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], x)
                    else:
                        for e in range(4):
                            txl.ptx["mul.f32"](gf[e], gf[e], txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], gf[e])
                    for pp in range(2):
                        pair = lane * 2 + pp
                        ent = t * FST + pair * 8 + (pair >> 3) * 4
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + 2]),
                            txl.reinterpret(gf[2 * pp], ty="uint32"),
                            txl.reinterpret(gf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v4.b32(
                            ftab.ptr_to([ent + 4]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                            txl.reinterpret(qf[2 * pp], ty="uint32"),
                            txl.reinterpret(qf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + FST]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                        )
                    txl.ptx.st.shared.v4.b32(
                        vtab.ptr_to([t * D + lane * 4]),
                        txl.reinterpret(vf[0], ty="uint32"),
                        txl.reinterpret(vf[1], ty="uint32"),
                        txl.reinterpret(vf[2], ty="uint32"),
                        txl.reinterpret(vf[3], ty="uint32"),
                    )
                    with txl.if_(lane == 0), txl.then_():
                        bf = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf, txl.cast(bbits, "uint16"))
                        txl.ptx.st.shared.v2.b32(
                            svec.ptr_to([2 * t]),
                            txl.reinterpret(bf, ty="uint32"),
                            txl.reinterpret(cpart, ty="uint32"),
                        )

                S = txl.alloc_local((J * 8,), "uint64", align=8)
                d1 = txl.alloc_local((J,), "uint64", align=8)
                d2 = txl.alloc_local((J,), "uint64", align=8)
                ub = txl.alloc_local((J,), "float32")
                zero2 = _f2(txl.float32(0.0), txl.float32(0.0))

                def vec_ptr(phase, i):
                    cs = txl.bitwise_xor(txl.int32(i // 4), ks >> 2)
                    pair = ks * 8 + cs * 4 + (i % 4)
                    return ftab.ptr_to([phase * FST + pair * 8 + ks * 4])

                def reduce_and_finish(t, hv, n, row0):
                    """Reduce-scatter d1/d2 over the 8 k-slice lanes; lane owns R columns; broadcast u."""
                    bc = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(bc[0], bc[1], svec.ptr_to([2 * t]))
                    beta_t = txl.reinterpret(bc[0], ty="float32")
                    c_t = txl.reinterpret(bc[1], ty="float32")
                    vals = []
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d1[j]), txl.cuda.float2_y(d1[j]))
                        vals.append(r)
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d2[j]), txl.cuda.float2_y(d2[j]))
                        vals.append(r)
                    if allreduce:
                        for s in (1, 2, 4):
                            for i in range(M):
                                txl.ptx["add.f32"](vals[i], vals[i], _shfl_bfly(vals[i], s))
                        tok = n * T + t
                        out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                        for j in range(J):
                            col = warp * rows_per_warp + j * 4 + cw
                            vv = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                            diff = txl.local_scalar("float32")
                            txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), vals[j])
                            txl.ptx["mul.f32"](ub[j], diff, beta_t)
                            o = txl.local_scalar("float32")
                            txl.ptx["fma.rn.f32"](o, c_t, ub[j], vals[J + j])
                            ob = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(ob, o)
                            txl.ptx.st.global_.b16(
                                output.ptr_to([out_base + col]), ob, pred=txl.EQ(ks, 0)
                            )
                        return
                    for s in (4, 2, 1):
                        if len(vals) > 1:
                            half = len(vals) // 2
                            b = ((ks // s) & 1) != 0
                            nxt = []
                            for i in range(half):
                                send = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i], vals[i + half])
                                )
                                keep = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i + half], vals[i])
                                )
                                r = txl.local_scalar("float32")
                                txl.ptx["add.f32"](r, keep, _shfl_bfly(send, s))
                                nxt.append(r)
                            vals = nxt
                        else:
                            txl.ptx["add.f32"](vals[0], vals[0], _shfl_bfly(vals[0], s))
                    assert len(vals) == R

                    is_d2 = (ks >> 2) != 0
                    jbase = ((ks & 3) * M) // 8
                    tok = n * T + t
                    out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                    uloc = txl.alloc_local((R,), "float32")
                    for i in range(R):
                        other = txl.local_scalar("float32", init=_shfl_bfly(vals[i], 4))
                        dd1 = txl.if_then_else(is_d2, other, vals[i])
                        dd2 = txl.if_then_else(is_d2, vals[i], other)
                        col = warp * rows_per_warp + (jbase + i) * 4 + cw
                        vv = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                        diff = txl.local_scalar("float32")
                        txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), dd1)
                        txl.ptx["mul.f32"](uloc[i], diff, beta_t)
                        o = txl.local_scalar("float32")
                        txl.ptx["fma.rn.f32"](o, c_t, uloc[i], dd2)
                        ob = txl.local_scalar("uint16")
                        txl.ptx.cvt.rn.bf16.f32(ob, o)
                        txl.ptx.st.global_.b16(
                            output.ptr_to([out_base + col]), ob, pred=txl.LT(ks, 4)
                        )
                    for j in range(J):
                        src = (lane & 0x18) | ((j * 8) // M)
                        txl.assign(ub[j], _shfl_idx(uloc[j % R], src))

                def update_pass(phase, tile, with_dots):
                    if with_dots:
                        for j in range(J):
                            txl.assign(d1[j], zero2)
                            txl.assign(d2[j], zero2)
                    u2 = txl.alloc_local((J,), "uint64", align=8)
                    for j in range(J):
                        txl.assign(u2[j], _f2(ub[j], ub[j]))
                    for c in range(2):
                        kp2 = txl.alloc_local((4,), "uint64", align=8)
                        a2 = txl.alloc_local((4,), "uint64", align=8)
                        k2 = txl.alloc_local((4,), "uint64", align=8)
                        q2 = txl.alloc_local((4,), "uint64", align=8)
                        for ii in range(4):
                            i = c * 4 + ii
                            if with_dots:
                                txl.ptx.ld.shared.v2.b64(kp2[ii], a2[ii], vec_ptr(phase, i))
                                txl.ptx.ld.shared.v2.b64(
                                    k2[ii], q2[ii], txl.ptx.addr(vec_ptr(phase, i), 16)
                                )
                            else:
                                txl.ptx.ld.shared.b64(kp2[ii], vec_ptr(phase, i))
                        for j in range(J):
                            packed = txl.alloc_local((4,), "uint32", align=16)
                            for ii in range(4):
                                i = c * 4 + ii
                                txl.ptx.fma.rn.f32x2(S[j * 8 + i], kp2[ii], u2[j], S[j * 8 + i])
                                txl.assign(
                                    packed[ii],
                                    txl.cuda.float22bfloat162_rn_from_float2(S[j * 8 + i]),
                                )
                                if with_dots:
                                    txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2[ii], S[j * 8 + i])
                                    txl.ptx.fma.rn.f32x2(d1[j], k2[ii], S[j * 8 + i], d1[j])
                                    txl.ptx.fma.rn.f32x2(d2[j], q2[ii], S[j * 8 + i], d2[j])
                            row = warp * rows_per_warp + j * 4 + cw
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.st.shared.v4.b32(
                                tiles.ptr_to([tile * tile_elems + row * D + ks * 16 + cs * 8]),
                                packed[0],
                                packed[1],
                                packed[2],
                                packed[3],
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()

                def store_barrier():
                    """All warps' staging writes complete -> warp 0 may issue the TMA store.

                    Warps 1..3 only arrive (named barrier 1, 128 threads) and continue; warp 0 waits.
                    """
                    if bar_arrive:
                        with txl.if_(warp == 0):
                            with txl.then_():
                                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NT))
                            with txl.else_():
                                txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(NT))
                    else:
                        txl.cuda.cta_sync()

                def store_checkpoint(tile, dst_slot, hv, row0, checkpoint=True, carry=True):
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + row0 * D
                    # The destination rows stay with the issuing task (the store runs to the launch's end).
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_S2G](
                            state_out.ptr_to([dst0 + pc * (load_piece // 2)]),
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                        )
                    if checkpoint:
                        _commit_store(lambda: mk.give(l_store, warp, owns=staging(tile, True, PR)), carry)
                    else:
                        txl.ptx.cp.async_.bulk.commit_group()

                def store_warp_rows(tile, dst_slot, hv, row0, carry=True):
                    """Lane 0 of the calling warp: bulk store of this warp's rows_per_warp rows of `tile`."""
                    wrow = row0 + warp * rows_per_warp
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + wrow * D
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + rows_per_warp * D]),))
                    txl.ptx[_BULK_S2G](
                        state_out.ptr_to([dst0]),
                        tiles.ptr_to([tile * tile_elems + warp * rows_per_warp * D]),
                        txl.uint32(rows_per_warp * D * 2),
                    )
                    _commit_store(lambda: mk.give(l_store, warp, owns=staging(tile, True, PR)), carry)

                with txl.while_(cur < total_items):
                    with txl.if_(cur < num_units):
                        with txl.then_():
                            u = cur
                            head, part, hv, n, h = unit_coords(u)
                            row0 = part * cpt
                            has_next = nxt < num_units
                            has_copy_next = (nxt >= num_units) & (nxt < total_items)
                            tk3 = txl.local_scalar("int32", init=txl.int32(0))
                            if static_tickets:
                                txl.assign(tk3, nxt2)
                            else:
                                with txl.if_(tid == 0), txl.then_():
                                    txl.ptx.atom.global_.add.s32(
                                        tk3, sched.ptr_to([0]), txl.int32(1)
                                    )
                            cur_slot = txl.local_scalar("int32")
                            nxt_slot = txl.local_scalar("int32")
                            unit_task = mk.task("unit", u)
                            unit_task.__enter__()
                            # The unit's tables and its output columns of every token.
                            scratch = (PW(ftab[0 : nphase * FST]), PW(vtab[0 : T * D]), PW(svec[0 : 2 * T + 2]))
                            outputs = mk.permission.each(T, lambda t: PW(output[
                                (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 :
                                (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 + cpt]))
                            mk.take(launch, u, owns=scratch + (outputs,))

                            txl.cuda.iket.mark("unit-start")
                            tk = _rng("wait-vec")
                            mk.take(l_vec, vcount, at=(0, vcount & 1), owns=(PW(raw[0:raw_elems]),))
                            txl.assign(vcount, vcount + txl.int32(1))
                            _rng_end(tk)
                            tk = _rng("preprocess")
                            with txl.if_(lane == 0 if warp_auto else tid == 0), txl.then_():
                                if spec:
                                    mk.take(launch, u, owns=(PR(ssm_idx[n * T : n * T + T]),))
                                    txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T]))
                                else:
                                    txl.assign(nxt_slot, n)
                            with txl.if_(tid == 0), txl.then_():
                                if spec:
                                    with txl.if_(has_next), txl.then_():
                                        txl.assign(slot0_next, start_slot(nxt, acc_next))
                            for rnd in range((T + nw - 1) // nw):
                                t = rnd * nw + warp
                                if rnd * nw + nw <= T:
                                    preprocess(t, hv, h)
                                else:
                                    with txl.if_(t < T), txl.then_():
                                        preprocess(t, hv, h)

                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.cuda.cta_sync()
                            _rng_end(tk)
                            with txl.if_(tid == 0), txl.then_():
                                if spec:
                                    with txl.if_(nxt2 < num_units), txl.then_():
                                        load_acc2(nxt2)
                            with (
                                txl.if_((lane == 0) & has_next & (vec_split or (warp == 0))),
                                txl.then_(),
                            ):
                                issue_vec(nxt, vcount)

                            tk = _rng("wait-state")
                            mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0:tile_elems]),))
                            txl.assign(scount, scount + txl.int32(1))
                            _rng_end(tk)
                            tk = _rng("ld-state")
                            for j in range(J):
                                row = warp * rows_per_warp + j * 4 + cw
                                for c in range(2):
                                    wds = txl.alloc_local((4,), "uint32", align=16)
                                    cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                                    txl.ptx.ld.shared.v4.b32(
                                        wds[0],
                                        wds[1],
                                        wds[2],
                                        wds[3],
                                        tiles.ptr_to([row * D + ks * 16 + cs * 8]),
                                    )
                                    for i in range(4):
                                        txl.assign(
                                            S[j * 8 + c * 4 + i],
                                            _f2(
                                                txl.cuda.uint_as_float(
                                                    txl.shift_left(wds[i], txl.uint32(16))
                                                ),
                                                txl.cuda.uint_as_float(
                                                    txl.bitwise_and(wds[i], txl.uint32(0xFFFF0000))
                                                ),
                                            ),
                                        )

                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.cuda.cta_sync()
                            _rng_end(tk)
                            with txl.if_(tid == 0), txl.then_():
                                with txl.if_(has_next):
                                    with txl.then_():
                                        if spec:
                                            issue_state(nxt, slot0_next, scount)
                                        else:
                                            issue_state(nxt, unit_coords(nxt)[3], scount)
                                    if spec:
                                        with txl.else_():
                                            with txl.if_(has_copy_next), txl.then_():
                                                prefetch_copy(nxt - num_units, scount)

                            tk = _rng("phase0")
                            for j in range(J):
                                txl.assign(d1[j], zero2)
                                txl.assign(d2[j], zero2)
                            for i in range(8):
                                a2 = txl.local_scalar("uint64")
                                k2 = txl.local_scalar("uint64")
                                q2 = txl.local_scalar("uint64")
                                txl.ptx.ld.shared.b64(a2, txl.ptx.addr(vec_ptr(0, i), 8))
                                txl.ptx.ld.shared.v2.b64(k2, q2, txl.ptx.addr(vec_ptr(0, i), 16))
                                for j in range(J):
                                    txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2, S[j * 8 + i])
                                    txl.ptx.fma.rn.f32x2(d1[j], k2, S[j * 8 + i], d1[j])
                                    txl.ptx.fma.rn.f32x2(d2[j], q2, S[j * 8 + i], d2[j])
                            reduce_and_finish(0, hv, n, row0)
                            _rng_end(tk)

                            issuer = lane == 0 if warp_auto else tid == 0

                            def tile_free_wait(tile, in_unit):
                                """`in_unit`: the group two checkpoints back was committed in this unit, whose issuer
                                still holds the tile (no handoff, records/kda_decode_multishape/plan.md)."""
                                # Warp-uniform (one shuffle): a lane-varying branch costs the uniform datapath (records/kda_decode_multishape/plan.md).
                                later = txl.uniform(ck) >= 2
                                with txl.if_(issuer), txl.then_():
                                    # The CTA's first two checkpoints take a fresh tile (their wait completes no
                                    # group, a plain wait); later ones the tile their group two checkpoints back
                                    # stored.
                                    # A group this unit committed is its own (a plain commit): a plain wait (records/kda_decode_multishape/plan.md).
                                    with txl.if_(later & txl.Not(in_unit)):
                                        with txl.then_():
                                            mk.take(l_store, warp, at=(1, "read"),
                                                    owns=staging(tile, True, PR))
                                            mk.give(launch, ck, owns=staging(tile, True, PR))
                                        with txl.else_():
                                            txl.ptx.cp.async_.bulk.wait_group.read(1)
                                    mk.take(launch, ck, owns=staging(tile, txl.Not(later & in_unit)))
                                if warp_auto:
                                    txl.cuda.warp_sync()
                                else:
                                    txl.cuda.cta_sync()

                            def store_done_sync():
                                if warp_auto:
                                    txl.cuda.warp_sync()
                                else:
                                    txl.cuda.cta_sync()

                            def issue_store(tile, slot, carry):
                                if warp_auto:
                                    store_warp_rows(tile, slot, hv, row0, carry=carry)
                                else:
                                    store_checkpoint(tile, slot, hv, row0, carry=carry)

                            if T > 1:
                                with txl.serial(1, T, unroll=False) as ph:
                                    tile = 1 + (ck & 1)
                                    tk = _rng("wait-tile")
                                    tile_free_wait(tile, ph >= 3)
                                    _rng_end(tk)
                                    tk = _rng("update")
                                    update_pass(ph, tile, True)
                                    _rng_end(tk)
                                    tk = _rng("sync-store")
                                    store_done_sync()
                                    with txl.if_(issuer), txl.then_():
                                        txl.assign(cur_slot, nxt_slot)
                                        if spec:
                                            txl.ptx.ld.global_.s32(
                                                nxt_slot, ssm_idx.ptr_to([n * T + ph])
                                            )
                                        issue_store(tile, cur_slot, ph >= T - 1)
                                    txl.assign(ck, ck + txl.int32(1))
                                    _rng_end(tk)
                                    tk = _rng("reduce")
                                    reduce_and_finish(ph, hv, n, row0)
                                    _rng_end(tk)

                            tile = 1 + (ck & 1)
                            tk = _rng("wait-tile")
                            tile_free_wait(tile, txl.bool(T >= 3))
                            _rng_end(tk)
                            tk = _rng("update")
                            update_pass(T, tile, False)
                            _rng_end(tk)
                            tk = _rng("sync-store")
                            store_done_sync()
                            with txl.if_(issuer), txl.then_():
                                issue_store(tile, nxt_slot, True)
                            txl.assign(ck, ck + txl.int32(1))
                            # The CTA barrier ends the unit: every thread gives the tables (the barrier joins them).
                            mk.give(l_end, 0, at=(0,), owns=scratch)
                            unit_task.__exit__(None, None, None)
                            with txl.if_(tid == 0), txl.then_():
                                txl.ptx.st.shared.b32(
                                    mailbox.ptr_to([2]), txl.reinterpret(tk3, ty="uint32")
                                )
                            with mk.task("unit_end", u):
                                mk.take(l_end, 0, at=(0,), owns=scratch)
                                mk.give(launch, u, owns=scratch)
                            _rng_end(tk)

                        if spec:
                            with txl.else_():
                                cid = cur - num_units
                                rank_c, hv_c, part_c = copy_item(cid)
                                tk3 = txl.local_scalar("int32", init=txl.int32(0))
                                if static_tickets:
                                    txl.assign(tk3, nxt2)
                                else:
                                    with txl.if_(tid == 0), txl.then_():
                                        txl.ptx.atom.global_.add.s32(
                                            tk3, sched.ptr_to([0]), txl.int32(1)
                                        )
                                tk = _rng("copy-batch")
                                copy_task = mk.task("copy", cid)
                                copy_task.__enter__()
                                # A rank past the cached table rescans the flags (the first words of tile B) for its
                                # slot word.
                                flag_words = 2 * txl.min(txl.int32(pmax), num_slots)
                                # The CTA's first copy: thread 0's last two checkpoint stores may still read tiles B/C.
                                # Warp-uniform (one shuffle): a lane-varying test costs the uniform datapath (records/kda_decode_multishape/plan.md).
                                first_copy = txl.uniform(txl.if_then_else((scount == vcount) & (ck >= 1), 1, 0)) != 0
                                rescan_first = (rank_c >= MAXR) & first_copy
                                rows0 = rows_per_warp * D if warp_auto else tile_elems
                                drained_rows = (
                                    PW(tiles[tile_elems : tile_elems + txl.if_then_else(rescan_first, rows0, 0)]),
                                    PW(tiles[2 * tile_elems : 2 * tile_elems
                                             + txl.if_then_else(rescan_first & (ck >= 2), rows0, 0)]))
                                slow = (PW(tiles[tile_elems : tile_elems + txl.if_then_else(
                                            (rank_c >= MAXR) & (first_copy == False), flag_words, 0)]),  # noqa: E712
                                        PW(cpslots[MAXR : MAXR + txl.if_then_else(rank_c >= MAXR, 1, 0)]))
                                # A rescan scans and loads in Tasks of its own, and the copy waits for the tile (a give
                                # and its take belong to different Tile occurrences, records/kda_decode_multishape/plan.md); Task scopes nest in the
                                # branch.
                                copy_task.__exit__(None, None, None)
                                with txl.if_(rank_c >= MAXR), txl.then_():
                                    with mk.task("copy_scan", cid):
                                        # Repair (records/kda_decode_multishape/plan.md): the flags overwrite tile B, which thread 0's checkpoint
                                        # stores read until its read wait; the CTA barrier orders the wait before the
                                        # flags.
                                        with txl.if_(tid == 0), txl.then_():
                                            with txl.if_(first_copy):
                                                with txl.then_():
                                                    # The stores' read share is the stage's only one: thread 0
                                                    # takes W, and the CTA barrier orders the rows' writes after it.
                                                    mk.take(l_store, warp, at=(0, "read"),
                                                            owns=staging(1, True, PW) + staging(2, ck >= 2, PW))
                                                with txl.else_():
                                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                        txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(NT))
                                        mk.take(launch, cid, owns=slow + (PR(ssm_idx[0 : num_seqs * T]),))
                                        cnt3 = txl.local_scalar("int32", init=txl.int32(0))
                                        with txl.serial(
                                            0, (num_slots + pmax - 1) // pmax, unroll=False
                                        ) as chunk:
                                            cb = chunk * pmax
                                            build_flags(cb)
                                            with txl.if_(warp == 0), txl.then_():
                                                scan_untouched(cb, cnt3, rank_c, MAXR)
                                            txl.cuda.cta_sync()
                                        mk.give(launch, cid, owns=slow + drained_rows)
                                    with mk.task("copy_load", cid):
                                        with txl.if_(tid == 0), txl.then_():
                                            mk.take(launch, cid, owns=(PW(cpslots[MAXR : MAXR + 1]),))
                                            slot_c = txl.local_scalar("int32")
                                            txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXR]))
                                            mk.take(launch, cid, owns=(PW(tiles[0:tile_elems]),))
                                            mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                                    tx=tile_bytes)
                                            tile_load(0, slot_c, hv_c, part_c)
                                            mk.give(l_state, scount, at=(0,), completion="target",
                                                    owns=(PW(tiles[0:tile_elems]), PW(cpslots[MAXR : MAXR + 1])))
                                copy_task = mk.task("copy", cid)
                                copy_task.__enter__()
                                # The tile, and a rescan's slot word with it.
                                loaded = (PW(tiles[0:tile_elems]),
                                          PW(cpslots[MAXR : MAXR + txl.if_then_else(rank_c >= MAXR, 1, 0)]))
                                mk.take(l_state, scount, at=(0, scount & 1), owns=loaded)
                                txl.assign(scount, scount + txl.int32(1))
                                txl.cuda.cta_sync()
                                mk.give(launch, cid, owns=loaded)
                                copy_task.__exit__(None, None, None)
                                with txl.if_(tid == 0), txl.then_():
                                    copy_store = mk.task("copy_store", cid)
                                    copy_store.__enter__()
                                    rank_r = txl.min(rank_c, txl.int32(MAXR))
                                    mk.take(launch, cid, owns=(PW(tiles[0:tile_elems]), PR(cpslots[rank_r : rank_r + 1])))
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(
                                        slot_c, cpslots.ptr_to([txl.min(rank_c, txl.int32(MAXR))])
                                    )
                                    store_checkpoint(0, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                    # The CTA's first copy also completes thread 0's last two checkpoint stores.
                                    drained = (scount == vcount + 1) & (ck >= 1) & (rank_c < MAXR)
                                    with txl.if_(drained):
                                        with txl.then_():
                                            pending = staging(1, True, PR) + staging(2, ck >= 2, PR)
                                            mk.take(l_store, warp, at=(0, "read"), owns=pending)
                                        with txl.else_():
                                            txl.ptx.cp.async_.bulk.wait_group.read(0)
                                    with txl.if_(nxt < total_items), txl.then_():
                                        prefetch_copy(nxt - num_units, scount)
                                    # The drained staging rows and the rescan's slot word go to every thread through the
                                    # CTA barrier; a cached slot word returns to the launch.
                                    mk.give(l_cend, 0, at=(0,), owns=staging(1, drained, PR) + staging(2, drained & (ck >= 2), PR)
                                            + (PR(cpslots[MAXR : MAXR + txl.if_then_else(rank_c >= MAXR, 1, 0)]),))
                                    mk.give(launch, cid, owns=(PR(cpslots[rank_c : rank_c + txl.if_then_else(rank_c < MAXR, 1, 0)]),))
                                    copy_store.__exit__(None, None, None)
                                    txl.ptx.st.shared.b32(
                                        mailbox.ptr_to([2]), txl.reinterpret(tk3, ty="uint32")
                                    )
                                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                                # belong to different Tile occurrences).
                                with mk.task("copy_end_arrive", cid):
                                    mk.give(l_cend, 0, at=(0,), owns=())
                                with mk.task("copy_end", cid):
                                    # The CTA barrier relays thread 0's drained staging rows (its first copy) to every
                                    # thread: a later rescan writes flags into tile B.
                                    drained = (scount == vcount + 1) & (ck >= 1) & (rank_c < MAXR)
                                    rows0 = rows_per_warp * D if warp_auto else tile_elems
                                    relayed = (PW(tiles[tile_elems : tile_elems + txl.if_then_else(drained, rows0, 0)]),
                                               PW(tiles[2 * tile_elems : 2 * tile_elems + txl.if_then_else(drained & (ck >= 2), rows0, 0)]))
                                    relayed += (PW(cpslots[MAXR : MAXR + txl.if_then_else(rank_c >= MAXR, 1, 0)]),)
                                    mk.take(l_cend, 0, at=(0,), owns=relayed)
                                    mk.give(launch, cid, owns=relayed)
                                _rng_end(tk)
                    txl.assign(cur, nxt)
                    txl.assign(nxt, nxt2)
                    txl.ptx.ld.shared.b32(nxt2, mailbox.ptr_to([2]))
                    txl.assign(nxt2, txl.uniform(nxt2) + num_main)
                    if spec:
                        txl.assign(acc_next, acc_next2)
                tk = _rng("drain")
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                _rng_end(tk)
                txl.cuda.cta_sync()
                with txl.if_(tid == 0), txl.then_():
                    done = txl.local_scalar("int32")
                    txl.ptx.atom.acq_rel.gpu.global_.add.s32(done, sched.ptr_to([1]), txl.int32(1))
                    with txl.if_(done == txl.int32(num_main - 1)), txl.then_():
                        # Strong stores (records/kda_decode_multishape/plan.md): other CTAs reach these words with atomics.
                        txl.ptx.st.relaxed.gpu.global_.s32(sched.ptr_to([0]), txl.int32(0))
                        txl.ptx.st.relaxed.gpu.global_.s32(sched.ptr_to([1]), txl.int32(0))

            main_role()

        return kda_decode_persist

    OVERRIDE = {}
    _COMPILED = {}

    def _pick_cpt(N, T, HV):
        heads = N * HV
        if heads <= 16:
            return 32
        return 64

    def _ctas_per_sm(cpt, T, gate_lb, nw=4):
        smem = (
            3 * cpt * D * 2
            + T * RAW_TOK_B
            + (GATE_B if gate_lb else 0)
            + (T + 1) * FST * 4
            + T * D * 4
            + 256
        )
        by_smem = (220 * 1024) // smem
        if nw == 4:
            by_regs = {16: 6, 32: 5, 64: 3, 128: 2}[cpt]
            if T == 1:
                by_regs = {16: 8, 32: 8, 64: 4, 128: 2}[cpt]
        else:
            by_regs = {32: 3, 64: 2, 128: 1}[cpt]
        return max(1, min(by_smem, by_regs))

    def _compile(*, backend_config=None, **kw):
        backend_config = resolve_backend_config(backend_config)
        cache_config = backend_config_key(backend_config)
        key = tuple(sorted(kw.items()))
        exe = _COMPILED.get((cache_config, key))
        if exe is None:
            kernel = build_kernel(**kw, backend_config=backend_config)
            target = cuda_target(backend_config=backend_config)
            exe = tvm_tirx.tirx.compile(kernel.mod, target=target, pipeline="tirx")
            _COMPILED[(cache_config, key)] = exe
        return exe

    def setup(data, N, T, *, backend_config=None):
        q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
        initial_state, final_state, output = (
            data["initial_state"],
            data["final_state"],
            data["output"],
        )
        H, HV = q.shape[-2], v.shape[-2]
        P = initial_state.shape[0]
        device = q.device
        gate_lb = data["A_log"] is not None
        spec = T > 1
        cpt = int(OVERRIDE.get("cpt", _pick_cpt(N, T, HV)))
        split = D // cpt
        num_units = N * HV * split
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        nw = int(OVERRIDE.get("nw", 4))
        per_sm = int(OVERRIDE.get("ctas_per_sm", _ctas_per_sm(cpt, T, gate_lb, nw)))
        copy_est = max(P - N * T, 0) * HV * split if spec else 0
        num_main = min(num_units + copy_est, per_sm * sms)
        per_sm = min(per_sm, max(1, -(-num_main // sms)))
        extra = {
            k: bool(OVERRIDE[k])
            for k in ("allreduce", "bar_arrive", "warp_auto", "vec_split")
            if k in OVERRIDE
        }
        if "warp_auto" not in extra:
            extra["warp_auto"] = (num_units + copy_est) <= 6 * num_main
        if "vec_split" not in extra:
            extra["vec_split"] = extra["warp_auto"] or (
                T == 6 and num_units + copy_est <= 10 * num_main
            )
        extra["nw"] = nw
        extra["l2pf"] = False
        exe = _compile(
            T=T,
            H=H,
            HV=HV,
            gate_lb=gate_lb,
            cpt=cpt,
            num_units=num_units,
            num_main=num_main,
            per_sm=per_sm,
            copy_est=copy_est,
            **extra,
            backend_config=backend_config,
        )

        dummy_f32 = torch.zeros(4, dtype=torch.float32, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        a_log = data["A_log"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        dt_bias = data["dt_bias"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        ssm = data["ssm_state_indices"].contiguous().view(-1) if spec else dummy_i32
        acc = data["num_accepted_tokens"].contiguous().view(-1) if spec else dummy_i32
        sched = torch.zeros(4, dtype=torch.int32, device=device)
        lower_bound = float(data["lower_bound"]) if data["lower_bound"] is not None else 0.0
        scale = float(data["scale"])
        args = (
            q.view(-1),
            k.view(-1),
            v.view(-1),
            g.view(-1),
            beta.view(-1),
            a_log,
            dt_bias,
            initial_state.view(-1),
            final_state.view(-1),
            output.view(-1),
            ssm,
            acc,
            sched,
            scale,
            lower_bound,
            int(P),
            int(N),
        )
        keep = (
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            initial_state,
            final_state,
            output,
            ssm,
            acc,
            sched,
        )

        def run():
            exe(*args)

        run._keep = keep
        run()
        torch.cuda.synchronize(device)
        return run

    return setup


_DEFER_SETUP = _make_defer()
del _make_defer
_DYN_SETUP = _make_dyn()
del _make_dyn

DYN_RULE = {4: 8.0, 2: 16.0}


def _items_per_cta(data, N, T):
    import torch

    HV = data["v"].shape[-2]
    P = data["initial_state"].shape[0]
    cpt = 32 if N * HV <= 16 else 64
    split = 128 // cpt
    units = N * HV * split
    copies = max(P - N * T, 0) * HV * split if T > 1 else 0
    sms = torch.cuda.get_device_properties(data["q"].device).multi_processor_count
    num_main = min(units + copies, 3 * sms)
    return (units + copies) / max(1, num_main)


def _incumbent_setup(data, N, T, *, backend_config=None):
    if T in DYN_RULE and _items_per_cta(data, N, T) >= DYN_RULE[T]:
        return _DYN_SETUP(data, N, T, backend_config=backend_config)
    return (_DEFER_SETUP if T == 6 else _BASE_SETUP)(data, N, T, backend_config=backend_config)


"""KDA recurrent decode, family colreg-persist (split-tail candidate): the v4c persistent column-register
schedule where the partial last round of 64-row units is processed as 32-row half units (same tokens, same
vector tables, half the rows and registers), so no CTA carries a whole extra unit as its tail; copies go to the
CTAs without a half unit.  Half units reuse the phase code through a geometry factory (J rows per lane group).
"""


def _make_split(*, backend_config=None):
    """KDA recurrent decode, family "colreg-persist" (v4, warp-autonomous phases): persistent register-resident recurrence.

    Unit = (sequence n, value head hv, column slice of CPT rows). A persistent CTA (4 warps)
    walks units u = cta, cta + num_main, ... . For each unit the fp32 state of its CPT rows x
    128 k stays in registers across all T tokens: lane (ks = lane & 7, cw = lane >> 3) holds
    k-slice [16 ks, 16 ks + 16) of the J = CPT / 16 rows v = warp * CPT/4 + j * 4 + cw, with
    register chunk c holding k-chunk c ^ (ks >> 2) so quarter-warp shared accesses are
    bank-conflict free on the plain row-major staging tiles.

    Pipeline per unit (tile A = input, tiles B/C = checkpoint staging):
      1. wait raw vectors (TMA-prefetched during the previous unit) -> preprocess into the
         per-phase vector table; then issue the raw-vector prefetch of the next unit.
      2. wait the state tile (TMA-prefetched during the previous unit) -> registers; then
         issue the next unit's state load into tile A.
      3. phase 0: S <- alpha_0 S ; d1 += k_0 S ; d2 += q_0 S ; reduce-scatter -> u_0, out_0.
      4. phase p: S <- S + k_{p-1} u_{p-1} (checkpoint p-1 packed to bf16 into a staging tile
         and written with cp.async.bulk), S <- alpha_p S, dots, reduce -> u_p, out_p.
      5. final update + checkpoint T-1.
    Within a unit every warp runs its phases autonomously: its rows are contiguous in the staging
    tile and in the pool slot, so lane 0 of each warp issues the warp's own cp.async.bulk checkpoint
    store after a warp-level sync; CTA barriers remain only at unit boundaries (vector table, tile A).
    Untouched pool slots (the harness poisons final_state before every check) are copied by the
    same persistent CTAs: after its recurrence units a CTA processes tile-sized copy units
    (TMA load into tile A, TMA store out), prefetched exactly like state loads. Each CTA resolves
    the pool slots of its copy units once at start with a warp-parallel ballot scan over the
    touched-slot flags (built in tile B from ssm_state_indices).
    """

    import torch

    import tirx_kernels.tirx_lite as txl
    import tvm_tirx

    D = 128
    LOG2E = 1.4426950408889634
    FULL = 0xFFFFFFFF
    _BULK_G2S = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    _BULK_S2G = "cp.async.bulk.global.shared::cta.bulk_group"
    FST = 64 * 8 + 8 * 4
    RAW_TOK_B = 4 * 256 + 16
    GATE_B = 512 + 16
    MAXC = 16
    MAXH = 6
    IDX_PRE = 8

    def _shfl_bfly(val_f32, xor):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.uint32(xor),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _shfl_idx(val_f32, src_lane):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.cast(src_lane, "uint32"),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _f2(a, b):
        return txl.cuda.make_float2(a, b)

    def _rng(name):
        """IKET range token (stripped by the production pipeline)."""
        token = txl.alloc_local([1], "uint32")
        txl.assign(token[0], txl.cuda.iket.range_start(name))
        return token

    def _rng_end(token):
        txl.cuda.iket.range_end(token[0])

    def build_kernel(
        *,
        T,
        H,
        HV,
        gate_lb,
        cpt,
        num_units,
        num_main,
        per_sm,
        copy_est=0,
        allreduce=None,
        bar_arrive=False,
        warp_auto=True,
        vec_split=True,
        nw=4,
        l2pf=False,
        backend_config=None,
    ):
        assert D % cpt == 0 and cpt % (4 * nw) == 0, "each warp needs a multiple of 4 rows"
        G = HV // H
        NT = 32 * nw
        rows_per_warp = cpt // nw
        J = rows_per_warp // 4
        M = 2 * J
        R = max(1, M // 8)
        JH = J // 2
        assert JH >= 1
        RPW_H = JH * 4
        HALF_ROWS = RPW_H * nw
        HALF_BYTES = HALF_ROWS * D * 2
        MH = 2 * JH
        RH = max(1, MH // 8)
        k_full = num_units // num_main
        F_units = k_full * num_main
        NHALF = 2 * (num_units - F_units)
        l2pf = False
        split = D // cpt
        tile_elems = cpt * D
        tile_bytes = tile_elems * 2
        raw_bytes = T * RAW_TOK_B + (GATE_B if gate_lb else 0)
        raw_elems = raw_bytes // 2
        nphase = T + 1
        load_piece = min(tile_bytes, 16384)
        assert tile_bytes % load_piece == 0
        n_pieces = tile_bytes // load_piece
        num_ctas = num_main
        pmax = tile_bytes // 4
        spec = T > 1
        DCU = HV * split
        if allreduce is None:
            allreduce = J <= 2
        hole_base0 = NHALF % num_main
        hole_cnt0 = num_main - hole_base0

        if hole_cnt0 == 0 or copy_est > hole_cnt0 * max(MAXH, T + 1):
            hole_base0, hole_cnt0 = 0, num_main

        @txl.kernel()
        def kda_decode_persist(
            q: txl.Tensor((txl.int64(),), "bfloat16"),
            k: txl.Tensor((txl.int64(),), "bfloat16"),
            v: txl.Tensor((txl.int64(),), "bfloat16"),
            g: txl.Tensor((txl.int64(),), "bfloat16"),
            beta: txl.Tensor((txl.int64(),), "bfloat16"),
            a_log: txl.Tensor((txl.int64(),), "float32"),
            dt_bias: txl.Tensor((txl.int64(),), "float32"),
            state_in: txl.Tensor((txl.int64(),), "bfloat16"),
            state_out: txl.Tensor((txl.int64(),), "bfloat16"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            ssm_idx: txl.Tensor((txl.int64(),), "int32"),
            num_accepted: txl.Tensor((txl.int64(),), "int32"),
            scale: "float32",
            lower_bound: "float32",
            num_slots: "int32",
            num_seqs: "int32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=num_ctas, block=nw * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=per_sm),
                backend_config=backend_config,
            )

            cta = txl.cta_id()
            tid = txl.thread_id()
            warp = txl.warp_id()
            lane = txl.lane_id()
            smem = txl.smem_pool()
            tiles = smem.alloc((3 * tile_elems,), "bfloat16", align=1024)
            raw = smem.alloc((raw_elems,), "bfloat16", align=128)
            ftab = smem.alloc((nphase * FST,), "float32", align=16)
            vtab = smem.alloc((T * D,), "float32", align=16)
            svec = smem.alloc((2 * T + 2,), "float32", align=16)
            cpslots = smem.alloc((MAXC + 4,), "int32", align=16)
            bar_state = txl.MBarrier(smem, 1)
            bar_state.init(1)
            bar_vec = txl.MBarrier(smem, 1)
            bar_vec.init(nw if vec_split else 1)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.cta_sync()
            # MK links (records/kda_decode_multishape/plan.md): the launch, the vector and state TMA barriers, the checkpoint bulk-store groups.
            launch = mk.link()
            l_vec = mk.link(mk.contracts.Mbarrier, bar_vec)
            l_state = mk.link(mk.contracts.Mbarrier, bar_state)
            l_store = mk.link(mk.contracts.BulkGroup)
            l_slots = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)
            l_drain = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)
            l_switch = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)

            def main_role():
                ks = lane & 7
                cw = lane >> 3
                nhalf_me = txl.max(
                    (txl.int32(NHALF) - cta + num_main - 1) // num_main, txl.int32(0)
                )
                ck = txl.local_scalar("int32", init=txl.int32(0))
                scount = txl.local_scalar("int32", init=txl.int32(0))
                vcount = txl.local_scalar("int32", init=txl.int32(0))
                slot0_next = txl.local_scalar("int32", init=txl.int32(0))
                acc_next = txl.local_scalar("int32", init=txl.int32(1))
                acc_next2 = txl.local_scalar("int32", init=txl.int32(1))
                slot0_next2 = txl.local_scalar("int32", init=txl.int32(0))

                def unit_coords(uu):
                    head = uu // split
                    part = uu % split
                    hv = head % HV
                    n = head // HV
                    return head, part, hv, n, hv // G

                def staging(tile, on, kind=PW, rows=rows_per_warp, ubytes=tile_bytes):
                    """MK: the staging rows one checkpoint issuer stores (its warp's `rows`, or the unit's first
                    `ubytes`); none unless `on`."""
                    r0 = tile * tile_elems + (warp * rows * D if warp_auto else 0)
                    size = rows * D if warp_auto else ubytes // 2
                    return (kind(tiles[r0 : r0 + txl.if_then_else(on, size, 0)]),)

                def vec_pieces(uu, toks, gate):
                    """MK: the `raw` slices the TMAs of tokens `toks` (and of the gate parameters) write, and their sources."""
                    _, _, hv, n, h = unit_coords(uu)
                    dst, src = [], []
                    for t in toks:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        b0 = txl.cast(tok, "int64") * HV + hv
                        b0 = b0 - b0 % 8
                        rb = t * (RAW_TOK_B // 2)
                        dst.append(PW(raw[rb : rb + RAW_TOK_B // 2]))
                        src += [PR(q[qk_off : qk_off + D]), PR(k[qk_off : qk_off + D]), PR(g[vg_off : vg_off + D]),
                                PR(v[vg_off : vg_off + D]), PR(beta[b0 : b0 + 8])]
                    if gate:
                        gb = T * (RAW_TOK_B // 2)
                        dst.append(PW(raw[gb : gb + GATE_B // 2]))
                        src += [PR(dt_bias[h * D : h * D + D]), PR(a_log[h - h % 4 : h - h % 4 + 4])]
                    return tuple(dst), tuple(src)

                def issue_vec(uu, vid, first=False):
                    """Lane 0 of warp w: TMA-prefetch tokens t = w, w+4, ... of unit uu's raw q/k/g/v/beta into `raw`;
                    warp 0 also fetches the gate parameters. Each issuing lane arrives with its own byte count."""
                    _, _, hv, n, h = unit_coords(uu)
                    nwi = nw if vec_split else 1
                    for w in range(nwi):
                        toks = [t for t in range(T) if t % nwi == w]
                        nbytes = len(toks) * RAW_TOK_B + (
                            (GATE_B if gate_lb else 0) if w == 0 else 0
                        )
                        with txl.if_(warp == w), txl.then_():
                            dst, src = vec_pieces(uu, toks, gate_lb and w == 0)
                            mk.take(launch, vid, owns=src + (dst if first else ()))
                            mk.give(l_vec, vid, at=(0,), owns=(), completion="target", tx=nbytes)
                            for t in toks:
                                _issue_vec_token(n, hv, h, t)
                            if gate_lb and w == 0:
                                gb = T * (RAW_TOK_B // 2)
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb]),
                                    dt_bias.ptr_to([h * D]),
                                    txl.uint32(512),
                                    bar_vec.ptr_to([0]),
                                )
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb + 256]),
                                    a_log.ptr_to([h - (h % 4)]),
                                    txl.uint32(16),
                                    bar_vec.ptr_to([0]),
                                )
                            mk.give(l_vec, vid, at=(0,), owns=dst, completion="target")

                def _issue_vec_token(n, hv, h, t):
                    if True:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        rb = t * (RAW_TOK_B // 2)
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb]),
                            q.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 128]),
                            k.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 256]),
                            g.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 384]),
                            v.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([0]),
                        )
                        bidx = txl.cast(tok, "int64") * HV + hv
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 512]),
                            beta.ptr_to([bidx - (bidx % 8)]),
                            txl.uint32(16),
                            bar_vec.ptr_to([0]),
                        )

                def tile_load(tile, slot, hv, part):
                    """Thread 0: TMA load of cpt rows of (slot, hv) from initial_state into `tile` (no expect_tx)."""
                    src0 = (txl.cast(slot, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, slot, owns=(PR(state_in[src0 : src0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )

                hole_base = hole_base0
                hole_cnt = hole_cnt0

                def copy_coords(kc):
                    c = kc * hole_cnt + (cta - hole_base)
                    return (c % DCU) // split, c % split

                def issue_state(uu, slot0, sid, first=False):
                    """Thread 0: TMA load of the unit's state rows into tile A."""
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, sid, owns=(PR(state_in[s0 : s0 + tile_elems]),)
                            + ((PW(tiles[0:tile_elems]),) if first else ()))
                    mk.give(l_state, sid, at=(0,), owns=(), completion="target", tx=tile_bytes)
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )
                    mk.give(l_state, sid, at=(0,), owns=(PW(tiles[0:tile_elems]),), completion="target")

                def half_coords(hq_id):
                    """Half-unit id hq_id -> (head unit id, part, hv, n, h, row0)."""
                    uu = F_units + hq_id // 2
                    head, part, hv, n, h = unit_coords(uu)
                    return uu, part, hv, n, h, part * cpt + (hq_id % 2) * HALF_ROWS

                def issue_state_half(hq_id, slot0, sid, first=False):
                    """Thread 0: TMA load of half-unit hq_id's HALF_ROWS rows into the front of tile A."""
                    _, part, hv, n, _, row0h = half_coords(hq_id)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + row0h * D
                    mk.take(launch, sid, owns=(PR(state_in[s0 : s0 + HALF_ROWS * D]),)
                            + ((PW(tiles[0 : HALF_ROWS * D]),) if first else ()))
                    mk.give(l_state, sid, at=(0,), owns=(), completion="target", tx=HALF_BYTES)
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + row0h * D
                    txl.ptx[_BULK_G2S](
                        tiles.ptr_to([0]),
                        state_in.ptr_to([src0]),
                        txl.uint32(HALF_BYTES),
                        bar_state.ptr_to([0]),
                    )
                    mk.give(l_state, sid, at=(0,), owns=(PW(tiles[0 : HALF_ROWS * D]),), completion="target")

                def start_slot(uu, acc_val):
                    _, _, _, n, _ = unit_coords(uu)
                    if not spec:
                        return n
                    mk.take(launch, uu, owns=(PR(ssm_idx[n * T : n * T + T]),))
                    acc_c = txl.max(txl.min(acc_val, txl.int32(T)), txl.int32(1))
                    s = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(s, ssm_idx.ptr_to([n * T + acc_c - 1]))
                    return s

                def load_acc(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next, num_accepted.ptr_to([n]))

                def load_acc2(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    mk.take(launch, uu, owns=(PR(num_accepted[n : n + 1]),))
                    txl.ptx.ld.global_.s32(acc_next2, num_accepted.ptr_to([n]))

                def prefetch_l2(uu, slot0):
                    """Thread 0: pull the state rows of unit uu (two units ahead) into L2 so the later TMA load
                    does not queue behind the checkpoint write stream in DRAM."""
                    if not l2pf:
                        return
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    mk.take(launch, uu, owns=(PR(state_in[s0 : s0 + tile_elems]),))
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    txl.ptx["cp.async.bulk.prefetch.L2.global"](
                        state_in.ptr_to([src0]), txl.uint32(tile_bytes)
                    )

                ncopy_me = txl.local_scalar("int32", init=txl.int32(0))
                copy_armed = txl.local_scalar("int32", init=txl.int32(0))
                if spec:
                    idx_pre = txl.alloc_local((IDX_PRE,), "int32")
                    cnt = txl.local_scalar("int32", init=txl.int32(0))
                    ucnt = txl.local_scalar("int32")
                prologue = mk.task("prologue", cta)
                prologue.__enter__()
                if spec:
                    total_idx = num_seqs * T
                    mk.take(launch, cta, owns=(PR(ssm_idx[0:total_idx]),))
                    for i in range(IDX_PRE):
                        txl.assign(idx_pre[i], txl.int32(-1))
                        with txl.if_(i * NT + tid < total_idx), txl.then_():
                            txl.ptx.ld.global_.s32(idx_pre[i], ssm_idx.ptr_to([i * NT + tid]))

                first_head = txl.local_scalar(
                    "int32", init=cta if k_full > 0 else (F_units + cta // 2)
                )
                first_is_item = (cta < num_units) if k_full > 0 else (cta < NHALF)
                with txl.if_((lane == 0) & first_is_item & (vec_split or (warp == 0))), txl.then_():
                    issue_vec(first_head, 0, first=True)
                with txl.if_((tid == 0) & first_is_item), txl.then_():
                    if spec:
                        n0 = unit_coords(first_head)[3]
                        mk.take(launch, cta, owns=(PR(num_accepted[n0 : n0 + 1]),))
                        a0 = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(a0, num_accepted.ptr_to([n0]))
                        cands = txl.alloc_local((T,), "int32")
                        for t in range(T):
                            txl.ptx.ld.global_.s32(cands[t], ssm_idx.ptr_to([n0 * T + t]))
                        acc_c = txl.max(txl.min(a0, txl.int32(T)), txl.int32(1))
                        sel = cands[T - 1]
                        for t in range(T - 2, -1, -1):
                            sel = txl.if_then_else(acc_c == t + 1, cands[t], sel)
                        if k_full > 0:
                            issue_state(cta, sel, 0, first=True)
                        if k_full > 1:
                            with txl.if_(cta + num_main < num_units), txl.then_():
                                load_acc(cta + num_main)
                        elif k_full == 1:
                            with txl.if_(nhalf_me > 0), txl.then_():
                                load_acc(F_units + cta // 2)
                        else:
                            issue_state_half(cta, sel, 0, first=True)
                            with txl.if_(nhalf_me > 1), txl.then_():
                                load_acc(F_units + (cta + num_main) // 2)
                    else:
                        if k_full > 0:
                            issue_state(cta, unit_coords(cta)[3], 0, first=True)
                        else:
                            issue_state_half(cta, half_coords(cta)[3], 0, first=True)

                def build_flags(cb):
                    """All threads: touched-slot flags for slots [cb, cb + pmax) as u32 in tile B."""
                    nz = txl.min(txl.int32(pmax), num_slots - cb)
                    with txl.serial(0, (nz + NT - 1) // NT, unroll=False) as i:
                        pz = i * NT + tid
                        with txl.if_(pz < nz), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * pz]), txl.uint32(0)
                            )
                    txl.cuda.cta_sync()
                    total = num_seqs * T
                    for i in range(IDX_PRE):
                        rel = idx_pre[i] - cb
                        with txl.if_((i * NT + tid < total) & (rel >= 0) & (rel < pmax)), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                            )
                    with txl.serial(IDX_PRE, (total + NT - 1) // NT, unroll=False) as i:
                        e = i * NT + tid
                        with txl.if_(e < total), txl.then_():
                            sidx = txl.local_scalar("int32")
                            txl.ptx.ld.global_.s32(sidx, ssm_idx.ptr_to([e]))
                            rel = sidx - cb
                            with txl.if_((rel >= 0) & (rel < pmax)), txl.then_():
                                txl.ptx.st.shared.b32(
                                    tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                                )
                    txl.cuda.cta_sync()

                def scan_untouched(cb, cnt, want_rank, dst_idx):
                    """Warp 0: walk the flags of chunk cb; record the slots of this CTA's copy units
                    (fast path, want_rank None), or the slot of `want_rank` into cpslots[dst_idx]."""
                    pend = txl.min(pmax, num_slots - cb)
                    with txl.serial(0, (pend + 31) // 32, unroll=False) as b:
                        pl = b * 32 + lane
                        valid = pl < pend
                        flag = txl.local_scalar("uint32", init=txl.uint32(1))
                        with txl.if_(valid), txl.then_():
                            txl.ptx.ld.shared.b32(flag, tiles.ptr_to([tile_elems + 2 * pl]))
                        untouched = flag == txl.uint32(0)
                        upred = txl.local_scalar(
                            "uint32", init=txl.if_then_else(untouched, txl.uint32(1), txl.uint32(0))
                        )
                        mask = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(mask, txl.ptx.pred(upred), txl.uint32(FULL))
                        below = txl.bitwise_and(
                            mask, (txl.uint32(1) << txl.cast(lane, "uint32")) - txl.uint32(1)
                        )
                        rank = cnt + txl.cast(txl.popcount(below), "int32")
                        with txl.if_(untouched), txl.then_():
                            slot = cb + pl
                            if want_rank is None:
                                lo = rank * DCU
                                hi = lo + DCU
                                me = cta - hole_base

                                c0 = txl.local_scalar(
                                    "int32", init=lo + ((me - lo) % hole_cnt + hole_cnt) % hole_cnt
                                )
                                with txl.if_(me >= 0), txl.then_():
                                    with txl.while_(c0 < hi):
                                        kk = (c0 - me) // hole_cnt
                                        with txl.if_(kk < MAXC), txl.then_():
                                            txl.ptx.st.shared.b32(
                                                cpslots.ptr_to([kk]),
                                                txl.reinterpret(slot, ty="uint32"),
                                            )
                                        txl.assign(c0, c0 + hole_cnt)
                            else:
                                with txl.if_((want_rank >= 0) & (rank == want_rank)), txl.then_():
                                    txl.ptx.st.shared.b32(
                                        cpslots.ptr_to([dst_idx]),
                                        txl.reinterpret(slot, ty="uint32"),
                                    )
                        txl.assign(cnt, cnt + txl.cast(txl.popcount(mask), "int32"))

                if spec:
                    # The copy-slot table and the flags (tile B) belong to the prologue until its last barrier.
                    mk.take(launch, cta, owns=(PW(cpslots[0 : MAXC + 4]), PW(tiles[tile_elems : 2 * tile_elems])))
                    with txl.if_(tid < MAXC + 4), txl.then_():
                        txl.ptx.st.shared.b32(cpslots.ptr_to([tid]), txl.uint32(0))
                    with txl.serial(0, (num_slots + pmax - 1) // pmax, unroll=False) as chunk:
                        cb = chunk * pmax
                        build_flags(cb)
                        with txl.if_(warp == 0), txl.then_():
                            scan_untouched(cb, cnt, None, 0)
                        txl.cuda.cta_sync()
                    with txl.if_(tid == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            cpslots.ptr_to([MAXC]), txl.reinterpret(cnt, ty="uint32")
                        )
                    mk.give(launch, cta, owns=(PW(cpslots[MAXC + 1 : MAXC + 4]), PW(tiles[tile_elems : 2 * tile_elems])))
                    # The CTA barrier publishes the table to every thread (thread 0 gives it, the others nothing).
                    mk.give(l_slots, 0, at=(0,), owns=(PW(cpslots[0 : txl.if_then_else(tid == 0, MAXC + 1, 0)]),))
                prologue.__exit__(None, None, None)
                if spec:
                    with mk.task("copy_count", tid):
                        mk.take(l_slots, 0, at=(0,), owns=(PR(cpslots[0 : MAXC + 1]),))
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.ld.shared.b32(ucnt, cpslots.ptr_to([MAXC]))
                        mk.give(launch, tid, owns=(PR(cpslots[0 : MAXC + 1]),))
                    total_copy = ucnt * DCU
                    me0 = cta - hole_base
                    txl.assign(
                        ncopy_me,
                        txl.if_then_else(
                            (me0 >= 0) & (total_copy > me0),
                            (total_copy - me0 + hole_cnt - 1) // hole_cnt,
                            txl.int32(0),
                        ),
                    )

                def preprocess(t, hv, h):
                    """Warp-level: normalize q/k, decay, per-token scalars of token t from `raw`."""
                    rb = t * (RAW_TOK_B // 2)
                    qw = txl.alloc_local((2,), "uint32", align=8)
                    kw = txl.alloc_local((2,), "uint32", align=8)
                    gw = txl.alloc_local((2,), "uint32", align=8)
                    vw = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(qw[0], qw[1], raw.ptr_to([rb + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(kw[0], kw[1], raw.ptr_to([rb + 128 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(gw[0], gw[1], raw.ptr_to([rb + 256 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(vw[0], vw[1], raw.ptr_to([rb + 384 + lane * 4]))
                    bbits = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(bbits, raw.ptr_to([rb + 512 + (hv % 8)]))
                    qf = txl.alloc_local((4,), "float32")
                    kf = txl.alloc_local((4,), "float32")
                    gf = txl.alloc_local((4,), "float32")
                    vf = txl.alloc_local((4,), "float32")
                    for src, dst in ((qw, qf), (kw, kf), (gw, gf), (vw, vf)):
                        for p2 in range(2):
                            txl.assign(
                                dst[2 * p2],
                                txl.cuda.uint_as_float(txl.shift_left(src[p2], txl.uint32(16))),
                            )
                            txl.assign(
                                dst[2 * p2 + 1],
                                txl.cuda.uint_as_float(
                                    txl.bitwise_and(src[p2], txl.uint32(0xFFFF0000))
                                ),
                            )

                    sq = txl.local_scalar("float32", init=txl.float32(0.0))
                    sk = txl.local_scalar("float32", init=txl.float32(0.0))
                    cpart = txl.local_scalar("float32", init=txl.float32(0.0))
                    for e in range(4):
                        txl.ptx["fma.rn.f32"](sq, qf[e], qf[e], sq)
                        txl.ptx["fma.rn.f32"](sk, kf[e], kf[e], sk)
                        txl.ptx["fma.rn.f32"](cpart, qf[e], kf[e], cpart)
                    for x in (16, 8, 4, 2, 1):
                        txl.ptx["add.f32"](sq, sq, _shfl_bfly(sq, x))
                        txl.ptx["add.f32"](sk, sk, _shfl_bfly(sk, x))
                        txl.ptx["add.f32"](cpart, cpart, _shfl_bfly(cpart, x))
                    rq = txl.local_scalar("float32")
                    rk = txl.local_scalar("float32")
                    tmp = txl.local_scalar("float32")
                    txl.ptx["add.f32"](tmp, sq, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rq, tmp)
                    txl.ptx["mul.f32"](rq, rq, scale)
                    txl.ptx["add.f32"](tmp, sk, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rk, tmp)

                    txl.ptx["mul.f32"](cpart, cpart, rq)
                    txl.ptx["mul.f32"](cpart, cpart, rk)
                    for e in range(4):
                        txl.ptx["mul.f32"](qf[e], qf[e], rq)
                        txl.ptx["mul.f32"](kf[e], kf[e], rk)
                    if gate_lb:
                        gb = T * (RAW_TOK_B // 2)
                        ea = txl.local_scalar("float32")
                        alog = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(alog, raw.ptr_to([gb + 256 + (h % 4) * 2]))
                        txl.ptx["mul.f32"](
                            tmp, txl.reinterpret(alog, ty="float32"), txl.float32(LOG2E)
                        )
                        txl.ptx["ex2.approx.ftz.f32"](ea, tmp)
                        bias = txl.alloc_local((4,), "uint32", align=16)
                        txl.ptx.ld.shared.v4.b32(
                            bias[0], bias[1], bias[2], bias[3], raw.ptr_to([gb + lane * 8])
                        )
                        for e in range(4):
                            x = txl.local_scalar("float32")
                            txl.ptx["add.f32"](x, gf[e], txl.reinterpret(bias[e], ty="float32"))
                            txl.ptx["mul.f32"](x, x, ea)
                            txl.ptx["mul.f32"](x, x, txl.float32(-LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](x, x)
                            txl.ptx["add.f32"](x, x, txl.float32(1.0))
                            txl.ptx["rcp.approx.ftz.f32"](x, x)
                            txl.ptx["mul.f32"](x, x, lower_bound)
                            txl.ptx["mul.f32"](x, x, txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], x)
                    else:
                        for e in range(4):
                            txl.ptx["mul.f32"](gf[e], gf[e], txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], gf[e])
                    for pp in range(2):
                        pair = lane * 2 + pp
                        ent = t * FST + pair * 8 + (pair >> 3) * 4
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + 2]),
                            txl.reinterpret(gf[2 * pp], ty="uint32"),
                            txl.reinterpret(gf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v4.b32(
                            ftab.ptr_to([ent + 4]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                            txl.reinterpret(qf[2 * pp], ty="uint32"),
                            txl.reinterpret(qf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + FST]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                        )
                    txl.ptx.st.shared.v4.b32(
                        vtab.ptr_to([t * D + lane * 4]),
                        txl.reinterpret(vf[0], ty="uint32"),
                        txl.reinterpret(vf[1], ty="uint32"),
                        txl.reinterpret(vf[2], ty="uint32"),
                        txl.reinterpret(vf[3], ty="uint32"),
                    )
                    with txl.if_(lane == 0), txl.then_():
                        bf = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf, txl.cast(bbits, "uint16"))
                        txl.ptx.st.shared.v2.b32(
                            svec.ptr_to([2 * t]),
                            txl.reinterpret(bf, ty="uint32"),
                            txl.reinterpret(cpart, ty="uint32"),
                        )

                S = txl.alloc_local((J * 8,), "uint64", align=8)
                d1 = txl.alloc_local((J,), "uint64", align=8)
                d2 = txl.alloc_local((J,), "uint64", align=8)
                ub = txl.alloc_local((J,), "float32")
                zero2 = _f2(txl.float32(0.0), txl.float32(0.0))

                def make_unit_fns(J, rows_per_warp, M, R, allreduce, ubytes):
                    """Phase code for one unit geometry (J rows per lane group)."""
                    n_pieces_u = (ubytes + load_piece - 1) // load_piece
                    piece_u = min(load_piece, ubytes)

                    def vec_ptr(phase, i):
                        cs = txl.bitwise_xor(txl.int32(i // 4), ks >> 2)
                        pair = ks * 8 + cs * 4 + (i % 4)
                        return ftab.ptr_to([phase * FST + pair * 8 + ks * 4])

                    def reduce_and_finish(t, hv, n, row0):
                        """Reduce-scatter d1/d2 over the 8 k-slice lanes; lane owns R columns; broadcast u."""
                        bc = txl.alloc_local((2,), "uint32", align=8)
                        txl.ptx.ld.shared.v2.b32(bc[0], bc[1], svec.ptr_to([2 * t]))
                        beta_t = txl.reinterpret(bc[0], ty="float32")
                        c_t = txl.reinterpret(bc[1], ty="float32")
                        vals = []
                        for j in range(J):
                            r = txl.local_scalar("float32")
                            txl.ptx["add.f32"](
                                r, txl.cuda.float2_x(d1[j]), txl.cuda.float2_y(d1[j])
                            )
                            vals.append(r)
                        for j in range(J):
                            r = txl.local_scalar("float32")
                            txl.ptx["add.f32"](
                                r, txl.cuda.float2_x(d2[j]), txl.cuda.float2_y(d2[j])
                            )
                            vals.append(r)
                        if allreduce:
                            for s in (1, 2, 4):
                                for i in range(M):
                                    txl.ptx["add.f32"](vals[i], vals[i], _shfl_bfly(vals[i], s))
                            tok = n * T + t
                            out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                            for j in range(J):
                                col = warp * rows_per_warp + j * 4 + cw
                                vv = txl.local_scalar("uint32")
                                txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                                diff = txl.local_scalar("float32")
                                txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), vals[j])
                                txl.ptx["mul.f32"](ub[j], diff, beta_t)
                                o = txl.local_scalar("float32")
                                txl.ptx["fma.rn.f32"](o, c_t, ub[j], vals[J + j])
                                ob = txl.local_scalar("uint16")
                                txl.ptx.cvt.rn.bf16.f32(ob, o)
                                txl.ptx.st.global_.b16(
                                    output.ptr_to([out_base + col]), ob, pred=txl.EQ(ks, 0)
                                )
                            return
                        for s in (4, 2, 1):
                            if len(vals) > 1:
                                half = len(vals) // 2
                                b = ((ks // s) & 1) != 0
                                nxt = []
                                for i in range(half):
                                    send = txl.local_scalar(
                                        "float32", init=txl.if_then_else(b, vals[i], vals[i + half])
                                    )
                                    keep = txl.local_scalar(
                                        "float32", init=txl.if_then_else(b, vals[i + half], vals[i])
                                    )
                                    r = txl.local_scalar("float32")
                                    txl.ptx["add.f32"](r, keep, _shfl_bfly(send, s))
                                    nxt.append(r)
                                vals = nxt
                            else:
                                txl.ptx["add.f32"](vals[0], vals[0], _shfl_bfly(vals[0], s))
                        assert len(vals) == R

                        is_d2 = (ks >> 2) != 0
                        jbase = ((ks & 3) * M) // 8
                        tok = n * T + t
                        out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                        uloc = txl.alloc_local((R,), "float32")
                        for i in range(R):
                            other = txl.local_scalar("float32", init=_shfl_bfly(vals[i], 4))
                            dd1 = txl.if_then_else(is_d2, other, vals[i])
                            dd2 = txl.if_then_else(is_d2, vals[i], other)
                            col = warp * rows_per_warp + (jbase + i) * 4 + cw
                            vv = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                            diff = txl.local_scalar("float32")
                            txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), dd1)
                            txl.ptx["mul.f32"](uloc[i], diff, beta_t)
                            o = txl.local_scalar("float32")
                            txl.ptx["fma.rn.f32"](o, c_t, uloc[i], dd2)
                            ob = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(ob, o)
                            txl.ptx.st.global_.b16(
                                output.ptr_to([out_base + col]), ob, pred=txl.LT(ks, 4)
                            )
                        for j in range(J):
                            src = (lane & 0x18) | ((j * 8) // M)
                            txl.assign(ub[j], _shfl_idx(uloc[j % R], src))

                    def update_pass(phase, tile, with_dots):
                        if with_dots:
                            for j in range(J):
                                txl.assign(d1[j], zero2)
                                txl.assign(d2[j], zero2)
                        u2 = txl.alloc_local((J,), "uint64", align=8)
                        for j in range(J):
                            txl.assign(u2[j], _f2(ub[j], ub[j]))
                        for c in range(2):
                            kp2 = txl.alloc_local((4,), "uint64", align=8)
                            a2 = txl.alloc_local((4,), "uint64", align=8)
                            k2 = txl.alloc_local((4,), "uint64", align=8)
                            q2 = txl.alloc_local((4,), "uint64", align=8)
                            for ii in range(4):
                                i = c * 4 + ii
                                if with_dots:
                                    txl.ptx.ld.shared.v2.b64(kp2[ii], a2[ii], vec_ptr(phase, i))
                                    txl.ptx.ld.shared.v2.b64(
                                        k2[ii], q2[ii], txl.ptx.addr(vec_ptr(phase, i), 16)
                                    )
                                else:
                                    txl.ptx.ld.shared.b64(kp2[ii], vec_ptr(phase, i))
                            for j in range(J):
                                packed = txl.alloc_local((4,), "uint32", align=16)
                                for ii in range(4):
                                    i = c * 4 + ii
                                    txl.ptx.fma.rn.f32x2(S[j * 8 + i], kp2[ii], u2[j], S[j * 8 + i])
                                    txl.assign(
                                        packed[ii],
                                        txl.cuda.float22bfloat162_rn_from_float2(S[j * 8 + i]),
                                    )
                                    if with_dots:
                                        txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2[ii], S[j * 8 + i])
                                        txl.ptx.fma.rn.f32x2(d1[j], k2[ii], S[j * 8 + i], d1[j])
                                        txl.ptx.fma.rn.f32x2(d2[j], q2[ii], S[j * 8 + i], d2[j])
                                row = warp * rows_per_warp + j * 4 + cw
                                cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                                txl.ptx.st.shared.v4.b32(
                                    tiles.ptr_to([tile * tile_elems + row * D + ks * 16 + cs * 8]),
                                    packed[0],
                                    packed[1],
                                    packed[2],
                                    packed[3],
                                )
                        txl.ptx.fence.proxy.async_.shared__cta()

                    def store_barrier():
                        """All warps' staging writes complete -> warp 0 may issue the TMA store.

                        Warps 1..3 only arrive (named barrier 1, 128 threads) and continue; warp 0 waits.
                        """
                        if bar_arrive:
                            with txl.if_(warp == 0):
                                with txl.then_():
                                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NT))
                                with txl.else_():
                                    txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(NT))
                        else:
                            txl.cuda.cta_sync()

                    def g_staging(tile, on, kind=PW):
                        return staging(tile, on, kind, rows_per_warp, ubytes)

                    def store_checkpoint(tile, dst_slot, hv, row0, checkpoint=True, carry=True):
                        dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + row0 * D
                        # The destination rows stay with the issuing task (the store runs to the launch's end).
                        mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + ubytes // 2]),))
                        for pc in range(n_pieces_u):
                            txl.ptx[_BULK_S2G](
                                state_out.ptr_to([dst0 + pc * (piece_u // 2)]),
                                tiles.ptr_to([tile * tile_elems + pc * (piece_u // 2)]),
                                txl.uint32(piece_u),
                            )
                        if checkpoint:
                            _commit_store(lambda: mk.give(l_store, warp, owns=g_staging(tile, True, PR)), carry)
                        else:
                            txl.ptx.cp.async_.bulk.commit_group()

                    def store_warp_rows(tile, dst_slot, hv, row0, carry=True):
                        """Lane 0 of the calling warp: bulk store of this warp's rows_per_warp rows of `tile`."""
                        wrow = row0 + warp * rows_per_warp
                        dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + wrow * D
                        mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + rows_per_warp * D]),))
                        txl.ptx[_BULK_S2G](
                            state_out.ptr_to([dst0]),
                            tiles.ptr_to([tile * tile_elems + warp * rows_per_warp * D]),
                            txl.uint32(rows_per_warp * D * 2),
                        )
                        _commit_store(lambda: mk.give(l_store, warp, owns=g_staging(tile, True, PR)), carry)

                    def ld_state():
                        for j in range(J):
                            row = warp * rows_per_warp + j * 4 + cw
                            for c in range(2):
                                wds = txl.alloc_local((4,), "uint32", align=16)
                                cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                                txl.ptx.ld.shared.v4.b32(
                                    wds[0],
                                    wds[1],
                                    wds[2],
                                    wds[3],
                                    tiles.ptr_to([row * D + ks * 16 + cs * 8]),
                                )
                                for i in range(4):
                                    txl.assign(
                                        S[j * 8 + c * 4 + i],
                                        _f2(
                                            txl.cuda.uint_as_float(
                                                txl.shift_left(wds[i], txl.uint32(16))
                                            ),
                                            txl.cuda.uint_as_float(
                                                txl.bitwise_and(wds[i], txl.uint32(0xFFFF0000))
                                            ),
                                        ),
                                    )

                    def phase0_dots():
                        for j in range(J):
                            txl.assign(d1[j], zero2)
                            txl.assign(d2[j], zero2)
                        for i in range(8):
                            a2 = txl.local_scalar("uint64")
                            k2 = txl.local_scalar("uint64")
                            q2 = txl.local_scalar("uint64")
                            txl.ptx.ld.shared.b64(a2, txl.ptx.addr(vec_ptr(0, i), 8))
                            txl.ptx.ld.shared.v2.b64(k2, q2, txl.ptx.addr(vec_ptr(0, i), 16))
                            for j in range(J):
                                txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2, S[j * 8 + i])
                                txl.ptx.fma.rn.f32x2(d1[j], k2, S[j * 8 + i], d1[j])
                                txl.ptx.fma.rn.f32x2(d2[j], q2, S[j * 8 + i], d2[j])

                    return dict(
                        staging=g_staging,
                        rows=rows_per_warp * nw,
                        update_pass=update_pass,
                        reduce_and_finish=reduce_and_finish,
                        store_checkpoint=store_checkpoint,
                        store_warp_rows=store_warp_rows,
                        ld_state=ld_state,
                        phase0_dots=phase0_dots,
                    )

                GF = make_unit_fns(J, rows_per_warp, M, R, allreduce, tile_bytes)
                GH = make_unit_fns(JH, RPW_H, MH, RH, JH <= 2, HALF_BYTES)
                store_checkpoint = GF["store_checkpoint"]

                def run_unit(
                    G,
                    uu,
                    row0,
                    hv,
                    n,
                    h,
                    is_half,
                    nxt_kind,
                    nxt_full_id,
                    nxt_half_q,
                    nxt2_kind,
                    nxt2_full_id,
                    nxt2_half_q,
                ):
                    """One unit (full or half).  nxt_kind/nxt2_kind: 0 none, 1 full unit, 2 half unit (runtime ints)."""
                    has_next = nxt_kind != 0
                    nxt_head = txl.if_then_else(
                        nxt_kind == 2, F_units + nxt_half_q // 2, nxt_full_id
                    )
                    nxt2_head = txl.if_then_else(
                        nxt2_kind == 2, F_units + nxt2_half_q // 2, nxt2_full_id
                    )
                    cur_slot = txl.local_scalar("int32")
                    nxt_slot = txl.local_scalar("int32")
                    rows = G["rows"]
                    unit_task = mk.task("half_unit" if is_half else "unit", (uu, row0))
                    unit_task.__enter__()
                    # The unit's tables and its output columns of every token.
                    scratch = (PW(ftab[0 : nphase * FST]), PW(vtab[0 : T * D]), PW(svec[0 : 2 * T + 2]))
                    outputs = mk.permission.each(T, lambda t: PW(output[
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 :
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 + rows]))
                    mk.take(launch, uu, owns=scratch + (outputs,))
                    txl.cuda.iket.mark("unit-start")
                    tk = _rng("wait-vec")
                    mk.take(l_vec, vcount, at=(0, vcount & 1), owns=(PW(raw[0:raw_elems]),))
                    txl.assign(vcount, vcount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("preprocess")
                    with txl.if_(lane == 0 if warp_auto else tid == 0), txl.then_():
                        if spec:
                            mk.take(launch, uu, owns=(PR(ssm_idx[n * T : n * T + T]),))
                            txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T]))
                        else:
                            txl.assign(nxt_slot, n)
                    with txl.if_(tid == 0), txl.then_():
                        if spec:
                            with txl.if_(has_next), txl.then_():
                                txl.assign(slot0_next, start_slot(nxt_head, acc_next))
                    for rnd in range((T + nw - 1) // nw):
                        t = rnd * nw + warp
                        if rnd * nw + nw <= T:
                            preprocess(t, hv, h)
                        else:
                            with txl.if_(t < T), txl.then_():
                                preprocess(t, hv, h)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()
                    _rng_end(tk)
                    with txl.if_((lane == 0) & has_next & (vec_split or (warp == 0))), txl.then_():
                        issue_vec(nxt_head, vcount)
                    tk = _rng("wait-state")
                    mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0 : rows * D]),))
                    txl.assign(scount, scount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("ld-state")
                    G["ld_state"]()
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()
                    _rng_end(tk)
                    with txl.if_(tid == 0), txl.then_():
                        with txl.if_(has_next):
                            with txl.then_():
                                with txl.if_(nxt_kind == 1):
                                    with txl.then_():
                                        if spec:
                                            issue_state(nxt_full_id, slot0_next, scount)
                                        else:
                                            issue_state(nxt_full_id, unit_coords(nxt_full_id)[3], scount)
                                    with txl.else_():
                                        if spec:
                                            issue_state_half(nxt_half_q, slot0_next, scount)
                                        else:
                                            issue_state_half(nxt_half_q, half_coords(nxt_half_q)[3], scount)
                                        if not is_half:
                                            # A half unit's state fills only the front of tile A.
                                            mk.give(launch, uu, owns=(PW(tiles[HALF_ROWS * D : tile_elems]),))
                                if spec:
                                    with txl.if_(nxt2_kind != 0), txl.then_():
                                        load_acc(nxt2_head)
                            if spec:
                                with txl.else_():
                                    with txl.if_(ncopy_me > 0), txl.then_():
                                        nb0 = txl.min(
                                            txl.int32(3), txl.min(ncopy_me, txl.int32(MAXC))
                                        )
                                        mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                                tx=txl.cast(nb0, "uint32") * txl.uint32(tile_bytes))
                                        hv_c, part_c = copy_coords(0)
                                        slot_c = txl.local_scalar("int32")
                                        back = (PW(tiles[HALF_ROWS * D : tile_elems]),) if is_half else ()
                                        mk.take(launch, uu, owns=(PR(cpslots[0:1]),) + back)
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([0]))
                                        tile_load(0, slot_c, hv_c, part_c)
                                        mk.give(l_state, scount, at=(0,), owns=(PW(tiles[0:tile_elems]),),
                                                completion="target")
                                        txl.assign(copy_armed, txl.int32(1))
                    tk = _rng("phase0")
                    G["phase0_dots"]()
                    G["reduce_and_finish"](0, hv, n, row0)
                    _rng_end(tk)
                    issuer = lane == 0 if warp_auto else tid == 0

                    # Checkpoints before this geometry's first: the full units' (all completed at the switch).
                    base_ck = k_full * T if is_half else 0

                    def tile_free_wait(tile, in_unit):
                        """`in_unit`: the group two checkpoints back was committed in this unit, whose issuer
                        still holds the tile (no handoff, records/kda_decode_multishape/plan.md)."""
                        # Warp-uniform (one shuffle): a lane-varying branch costs the uniform datapath (records/kda_decode_multishape/plan.md).
                        later = txl.uniform(ck) - base_ck >= 2
                        with txl.if_(issuer), txl.then_():
                            # The first two checkpoints of the geometry take a fresh tile (their wait completes no
                            # group, a plain wait); later ones the tile their group two checkpoints back stored.
                            # A group this unit committed is its own (a plain commit): a plain wait (records/kda_decode_multishape/plan.md).
                            with txl.if_(later & txl.Not(in_unit)):
                                with txl.then_():
                                    mk.take(l_store, warp, at=(1, "read"),
                                            owns=G["staging"](tile, True, PR))
                                    mk.give(launch, ck, owns=G["staging"](tile, True, PR))
                                with txl.else_():
                                    txl.ptx.cp.async_.bulk.wait_group.read(1)
                            mk.take(launch, ck, owns=G["staging"](tile, txl.Not(later & in_unit)))
                            # This lane issued the S2G copy, so bridge its
                            # completed async read before publishing completion
                            # to the ordinary shared-memory writers below.
                            txl.ptx.fence.proxy.async_.shared__cta()
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def store_done_sync():
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def issue_store(tile, slot, carry):
                        if warp_auto:
                            G["store_warp_rows"](tile, slot, hv, row0, carry=carry)
                        else:
                            G["store_checkpoint"](tile, slot, hv, row0, carry=carry)

                    if T > 1:
                        with txl.serial(1, T, unroll=False) as ph:
                            tile = 1 + (ck & 1)
                            tk = _rng("wait-tile")
                            tile_free_wait(tile, ph >= 3)
                            _rng_end(tk)
                            tk = _rng("update")
                            G["update_pass"](ph, tile, True)
                            _rng_end(tk)
                            tk = _rng("sync-store")
                            store_done_sync()
                            with txl.if_(issuer), txl.then_():
                                txl.assign(cur_slot, nxt_slot)
                                if spec:
                                    txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T + ph]))
                                issue_store(tile, cur_slot, ph >= T - 1)
                            txl.assign(ck, ck + txl.int32(1))
                            _rng_end(tk)
                            tk = _rng("reduce")
                            G["reduce_and_finish"](ph, hv, n, row0)
                            _rng_end(tk)
                    tile = 1 + (ck & 1)
                    tk = _rng("wait-tile")
                    tile_free_wait(tile, txl.bool(T >= 3))
                    _rng_end(tk)
                    tk = _rng("update")
                    G["update_pass"](T, tile, False)
                    _rng_end(tk)
                    tk = _rng("sync-store")
                    store_done_sync()
                    with txl.if_(issuer), txl.then_():
                        issue_store(tile, nxt_slot, True)
                    txl.assign(ck, ck + txl.int32(1))
                    txl.cuda.cta_sync()
                    mk.give(launch, uu, owns=scratch)
                    unit_task.__exit__(None, None, None)
                    _rng_end(tk)
                    # Full and half geometries assign the same shared rows to
                    # different warps (16 versus 8 rows/warp).  Before the one
                    # full->half handoff, every issuing lane must therefore
                    # retire its S2G reads and publish that completion CTA-wide;
                    # the ordinary per-warp ping-pong wait cannot order a new
                    # owner against the old owner's async queue.
                    if not is_half:
                        with txl.if_(nxt_kind == 2), txl.then_():
                            with mk.task("half_switch", uu):
                                # Each issuing lane's last two checkpoint stores (both staging tiles: a CTA with full
                                # units has T >= 3 checkpoints), relayed to every thread by the CTA barrier.
                                pending = G["staging"](1, issuer, PR) + G["staging"](2, issuer, PR)
                                with txl.if_(issuer), txl.then_():
                                    mk.take(l_store, warp, at=(0, "read"), owns=pending)
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                mk.give(l_switch, 0, at=(0,), owns=pending)
                            # The relay's take in a Task of its own (the rendezvous's give and take in different
                            # occurrences, records/kda_decode_multishape/plan.md).
                            with mk.task("half_switch_drain", uu):
                                mk.take(l_switch, 0, at=(0,), owns=(PW(tiles[tile_elems : 3 * tile_elems]),))
                                mk.give(launch, uu, owns=(PW(tiles[tile_elems : 3 * tile_elems]),))

                def kind_after_full(sm_next):
                    """Item kind at full-round index sm_next (>= 0): 1 full, 2 half (first half of this CTA), 0 none."""
                    return txl.if_then_else(
                        sm_next < k_full,
                        txl.int32(1),
                        txl.if_then_else(
                            (sm_next == k_full) & (nhalf_me > 0), txl.int32(2), txl.int32(0)
                        ),
                    )

                with txl.serial(0, k_full, unroll=False) as sm:
                    u = cta + sm * num_main
                    head, part, hv, n, h = unit_coords(u)
                    row0 = part * cpt
                    nk1 = kind_after_full(sm + 1)
                    nk2 = txl.if_then_else(
                        sm + 2 < k_full,
                        txl.int32(1),
                        txl.if_then_else(
                            (sm + 2 == k_full) & (nhalf_me > 0),
                            txl.int32(2),
                            txl.if_then_else(
                                (sm + 1 == k_full) & (nhalf_me > 1), txl.int32(2), txl.int32(0)
                            ),
                        ),
                    )
                    nh2 = txl.if_then_else(sm + 2 == k_full, cta, cta + num_main)
                    run_unit(
                        GF,
                        u,
                        row0,
                        hv,
                        n,
                        h,
                        False,
                        nk1,
                        u + num_main,
                        cta,
                        nk2,
                        u + 2 * num_main,
                        nh2,
                    )
                with txl.serial(0, nhalf_me, unroll=False) as hq:
                    half_id = cta + hq * num_main
                    uu, part, hv, n, h, row0h = half_coords(half_id)
                    nk1 = txl.if_then_else(hq + 1 < nhalf_me, txl.int32(2), txl.int32(0))
                    nk2 = txl.if_then_else(hq + 2 < nhalf_me, txl.int32(2), txl.int32(0))
                    run_unit(
                        GH,
                        uu,
                        row0h,
                        hv,
                        n,
                        h,
                        True,
                        nk1,
                        txl.int32(0),
                        half_id + num_main,
                        nk2,
                        txl.int32(0),
                        half_id + 2 * num_main,
                    )

                def tile_rows(first, count):
                    """MK: tiles [first, first + count) of the three."""
                    return PW(tiles[first * tile_elems : (first + count) * tile_elems])

                if spec:
                    with txl.if_(ncopy_me > 0), txl.then_():
                        with mk.task("copy_wait", cta):
                            # The staging rows of each issuing lane's last two checkpoint stores (a lane without
                            # checkpoint stores waits for no group: a plain wait), relayed to thread 0 by the CTA
                            # barrier.
                            # The last unit's geometry: half units after the switch, else full units.
                            halves = nhalf_me > 0
                            rel = ck - txl.if_then_else(halves & (k_full > 0), k_full * T, 0)
                            lrows = txl.if_then_else(halves, RPW_H, rows_per_warp)
                            lbytes = txl.if_then_else(halves, HALF_BYTES, tile_bytes)
                            last, prev = 1 + ((ck - 1) & 1), 1 + (ck & 1)
                            mine = ((rel >= 1) & (warp == 0) if not warp_auto else rel >= 1) & (lane == 0)
                            with txl.if_(lane == 0), txl.then_():
                                with txl.if_(mine):
                                    with txl.then_():
                                        pending = (staging(last, True, PR, lrows, lbytes)
                                                   + staging(prev, rel >= 2, PR, lrows, lbytes))
                                        mk.take(l_store, warp, at=(0, "read"), owns=pending)
                                    with txl.else_():
                                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                            mk.give(l_drain, 0, at=(0,), owns=staging(last, mine, PR, lrows, lbytes)
                                    + staging(prev, mine & (rel >= 2), PR, lrows, lbytes))
                        # The relay's take: thread 0 gets the stored rows in a Task of its own, so the rendezvous's give
                        # and take are in different occurrences (records/kda_decode_multishape/plan.md).
                        with mk.task("copy_drain", cta):
                            front = txl.if_then_else(tid == 0, lrows * nw * D, 0)
                            stored = (PW(tiles[last * tile_elems : last * tile_elems + txl.if_then_else(rel >= 1, front, 0)]),
                                      PW(tiles[prev * tile_elems : prev * tile_elems + txl.if_then_else(rel >= 2, front, 0)]))
                            mk.take(l_drain, 0, at=(0,), owns=stored)
                            mk.give(launch, cta, owns=stored)
                        nfast = txl.min(ncopy_me, txl.int32(MAXC))
                        with txl.serial(0, (nfast + 2) // 3, unroll=False) as kb:
                            batch = mk.task("copy_batch", kb)
                            batch.__enter__()
                            tk = _rng("copy-batch")
                            k0 = kb * 3
                            nb = txl.min(txl.int32(3), nfast - k0)
                            with txl.if_(tid == 0), txl.then_():
                                pre = (kb == 0) & (copy_armed == 1)
                                # Tile 0 of the first batch comes armed and loaded from the CTA's last unit.
                                first = txl.if_then_else(pre, 1, 0)
                                mk.take(launch, kb, owns=(PW(tiles[first * tile_elems : nb * tile_elems]),
                                                          PR(cpslots[k0 : k0 + nb])))
                                with txl.if_(pre == False), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                    mk.give(l_state, scount, at=(0,), owns=(), completion="target",
                                            tx=txl.cast(nb, "uint32") * txl.uint32(tile_bytes))
                                for i in range(3):
                                    with txl.if_((i < nb) & ((i > 0) | (pre == False))), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        tile_load(i, slot_c, hv_c, part_c)
                                        loaded_tile = PW(tiles[i * tile_elems : (i + 1) * tile_elems])
                                        mk.give(l_state, scount, at=(0,), owns=(loaded_tile,), completion="target")
                                mk.give(launch, kb, owns=(PR(cpslots[k0 : k0 + nb]),))
                            # The batch's loads are waited for in a Task of its own (a give and its take belong to
                            # different Tile occurrences); the first batch's tile 0 comes from the last unit (records/kda_decode_multishape/plan.md).
                            batch.__exit__(None, None, None)
                            batch = mk.task("copy_batch_store", kb)
                            batch.__enter__()
                            mk.take(l_state, scount, at=(0, scount & 1), owns=(PW(tiles[0 : nb * tile_elems]),))
                            txl.assign(scount, scount + txl.int32(1))
                            with txl.if_(tid == 0), txl.then_():
                                mk.take(launch, kb, owns=(PR(cpslots[k0 : k0 + nb]),))
                                for i in range(3):
                                    with txl.if_(i < nb), txl.then_():
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        store_checkpoint(i, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                txl.ptx.cp.async_.bulk.wait_group.read(0)

                            txl.cuda.cta_sync()
                            mk.give(launch, kb, owns=(PW(tiles[0 : nb * tile_elems]),))
                            batch.__exit__(None, None, None)
                            _rng_end(tk)

                        with txl.if_(ncopy_me > MAXC), txl.then_():
                            txl.cuda.cta_sync()
                            with txl.serial(MAXC, ncopy_me, unroll=False) as kc:
                                slow = mk.task("copy_slow", kc)
                                slow.__enter__()
                                # The flags (tile B) and the scan's slot word; thread 0 also the copy's tile A.
                                slow_owns = (tile_rows(1, 1), PW(cpslots[MAXC + 1 : MAXC + 2]))
                                mk.take(launch, kc, owns=slow_owns + (PR(ssm_idx[0 : num_seqs * T]),))
                                rank = (kc * hole_cnt + (cta - hole_base)) // DCU
                                cnt3 = txl.local_scalar("int32", init=txl.int32(0))
                                with txl.serial(
                                    0, (num_slots + pmax - 1) // pmax, unroll=False
                                ) as chunk:
                                    cb = chunk * pmax
                                    build_flags(cb)
                                    with txl.if_(warp == 0), txl.then_():
                                        scan_untouched(cb, cnt3, rank, MAXC + 1)
                                    txl.cuda.cta_sync()
                                mk.give(launch, kc, owns=slow_owns)
                                # Thread 0 loads the copy's tile and the rest waits for it, each in a Task of its own
                                # (a give and its take belong to different Tile occurrences, records/kda_decode_multishape/plan.md).
                                slow.__exit__(None, None, None)
                                slow = mk.task("copy_slow_load", kc)
                                slow.__enter__()
                                with txl.if_(tid == 0), txl.then_():
                                    mk.take(launch, kc, owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    mk.give(l_state, scount, at=(0,), owns=(), completion="target", tx=tile_bytes)
                                    tile_load(0, slot_c, hv_c, part_c)
                                    mk.give(l_state, scount, at=(0,), completion="target",
                                            owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                slow.__exit__(None, None, None)
                                slow = mk.task("copy_slow_store", kc)
                                slow.__enter__()
                                mk.take(l_state, scount, at=(0, scount & 1),
                                        owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                txl.assign(scount, scount + txl.int32(1))
                                with txl.if_(tid == 0), txl.then_():
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    store_checkpoint(0, slot_c, hv_c, part_c * cpt, checkpoint=False)
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.cuda.cta_sync()
                                mk.give(launch, kc, owns=(tile_rows(0, 1), PW(cpslots[MAXC + 1 : MAXC + 2])))
                                slow.__exit__(None, None, None)
                tk = _rng("drain")
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                _rng_end(tk)

            main_role()

        return kda_decode_persist

    OVERRIDE = {}
    _COMPILED = {}

    def _pick_cpt(N, T, HV):
        heads = N * HV
        if heads <= 16:
            return 32
        return 64

    def _ctas_per_sm(cpt, T, gate_lb, nw=4):
        smem = (
            3 * cpt * D * 2
            + T * RAW_TOK_B
            + (GATE_B if gate_lb else 0)
            + (T + 1) * FST * 4
            + T * D * 4
            + 256
        )
        by_smem = (220 * 1024) // smem
        if nw == 4:
            by_regs = {16: 6, 32: 5, 64: 3, 128: 2}[cpt]
            if T == 1:
                by_regs = {16: 8, 32: 8, 64: 4, 128: 2}[cpt]
        else:
            by_regs = {32: 3, 64: 2, 128: 1}[cpt]
        return max(1, min(by_smem, by_regs))

    def _compile(*, backend_config=None, **kw):
        backend_config = resolve_backend_config(backend_config)
        cache_config = backend_config_key(backend_config)
        key = tuple(sorted(kw.items()))
        exe = _COMPILED.get((cache_config, key))
        if exe is None:
            kernel = build_kernel(**kw, backend_config=backend_config)
            target = cuda_target(backend_config=backend_config)
            exe = tvm_tirx.tirx.compile(kernel.mod, target=target, pipeline="tirx")
            _COMPILED[(cache_config, key)] = exe
        return exe

    def setup(data, N, T, *, backend_config=None):
        q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
        initial_state, final_state, output = (
            data["initial_state"],
            data["final_state"],
            data["output"],
        )
        H, HV = q.shape[-2], v.shape[-2]
        P = initial_state.shape[0]
        device = q.device
        gate_lb = data["A_log"] is not None
        spec = T > 1
        cpt = int(OVERRIDE.get("cpt", _pick_cpt(N, T, HV)))
        split = D // cpt
        num_units = N * HV * split
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        nw = int(OVERRIDE.get("nw", 4))
        per_sm = int(OVERRIDE.get("ctas_per_sm", _ctas_per_sm(cpt, T, gate_lb, nw)))
        copy_est = max(P - N * T, 0) * HV * split if spec else 0
        num_main = min(num_units + copy_est, per_sm * sms)
        per_sm = min(per_sm, max(1, -(-num_main // sms)))
        extra = {
            k: bool(OVERRIDE[k])
            for k in ("allreduce", "bar_arrive", "warp_auto", "vec_split")
            if k in OVERRIDE
        }
        if "warp_auto" not in extra:
            extra["warp_auto"] = (num_units + copy_est) <= 6 * num_main
        if "vec_split" not in extra:
            extra["vec_split"] = extra["warp_auto"] or (
                T == 6 and num_units + copy_est <= 10 * num_main
            )
        extra["nw"] = nw
        extra["l2pf"] = False
        exe = _compile(
            T=T,
            H=H,
            HV=HV,
            gate_lb=gate_lb,
            cpt=cpt,
            num_units=num_units,
            num_main=num_main,
            per_sm=per_sm,
            copy_est=copy_est,
            **extra,
            backend_config=backend_config,
        )

        dummy_f32 = torch.zeros(4, dtype=torch.float32, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        a_log = data["A_log"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        dt_bias = data["dt_bias"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        ssm = data["ssm_state_indices"].contiguous().view(-1) if spec else dummy_i32
        acc = data["num_accepted_tokens"].contiguous().view(-1) if spec else dummy_i32
        lower_bound = float(data["lower_bound"]) if data["lower_bound"] is not None else 0.0
        scale = float(data["scale"])
        args = (
            q.view(-1),
            k.view(-1),
            v.view(-1),
            g.view(-1),
            beta.view(-1),
            a_log,
            dt_bias,
            initial_state.view(-1),
            final_state.view(-1),
            output.view(-1),
            ssm,
            acc,
            scale,
            lower_bound,
            int(P),
            int(N),
        )
        keep = (q, k, v, g, beta, a_log, dt_bias, initial_state, final_state, output, ssm, acc)

        def run():
            exe(*args)

        run._keep = keep
        run()
        torch.cuda.synchronize(device)
        return run

    return setup


_SPLIT_SETUP = _make_split()


def _split_public_setup(data, N, T, *, backend_config=None):
    return _SPLIT_SETUP(data, N, T, backend_config=backend_config)


# Same-input paired measurements select only rows where the half-unit route
# reproducibly beats the incumbent.  All other shapes retain the incumbent's
# base, deferred-publication, or ticket-scheduled route.
SPLIT_ROWS = frozenset({(3, 2), (3, 4), (4, 32), (5, 32), (6, 8)})


def _frontier_setup(data, N, T, *, backend_config=None):
    if (T, N) in SPLIT_ROWS:
        return _SPLIT_SETUP(data, N, T, backend_config=backend_config)
    return _incumbent_setup(data, N, T, backend_config=backend_config)


def _make_clc(*, backend_config=None):
    """KDA recurrent decode, family "colreg-persist" (v4, warp-autonomous phases): persistent register-resident recurrence.

    Unit = (sequence n, value head hv, column slice of CPT rows). A persistent CTA (4 warps)
    walks units u = cta, cta + num_main, ... . For each unit the fp32 state of its CPT rows x
    128 k stays in registers across all T tokens: lane (ks = lane & 7, cw = lane >> 3) holds
    k-slice [16 ks, 16 ks + 16) of the J = CPT / 16 rows v = warp * CPT/4 + j * 4 + cw, with
    register chunk c holding k-chunk c ^ (ks >> 2) so quarter-warp shared accesses are
    bank-conflict free on the plain row-major staging tiles.

    Pipeline per unit (tile A = input, tiles B/C = checkpoint staging):
      1. wait raw vectors (TMA-prefetched during the previous unit) -> preprocess into the
         per-phase vector table; then issue the raw-vector prefetch of the next unit.
      2. wait the state tile (TMA-prefetched during the previous unit) -> registers; then
         issue the next unit's state load into tile A.
      3. phase 0: S <- alpha_0 S ; d1 += k_0 S ; d2 += q_0 S ; reduce-scatter -> u_0, out_0.
      4. phase p: S <- S + k_{p-1} u_{p-1} (checkpoint p-1 packed to bf16 into a staging tile
         and written with cp.async.bulk), S <- alpha_p S, dots, reduce -> u_p, out_p.
      5. final update + checkpoint T-1.
    Within a unit every warp runs its phases autonomously: its rows are contiguous in the staging
    tile and in the pool slot, so lane 0 of each warp issues the warp's own cp.async.bulk checkpoint
    store after a warp-level sync; CTA barriers remain only at unit boundaries (vector table, tile A).
    Untouched pool slots (the harness poisons final_state before every check) are copied by the
    same persistent CTAs: after its recurrence units a CTA processes tile-sized copy units
    (TMA load into tile A, TMA store out), prefetched exactly like state loads. Each CTA resolves
    the pool slots of its copy units once at start with a warp-parallel ballot scan over the
    touched-slot flags (built in tile B from ssm_state_indices).
    """

    import torch

    import tirx_kernels.tirx_lite as txl
    import tvm_tirx

    D = 128
    LOG2E = 1.4426950408889634
    FULL = 0xFFFFFFFF
    _BULK_G2S = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    _BULK_S2G = "cp.async.bulk.global.shared::cta.bulk_group"
    _TRY_CANCEL = (
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128"
    )
    CLC_SENTINEL = 0xFFFFFFFF
    FST = 64 * 8 + 8 * 4
    RAW_TOK_B = 4 * 256 + 16
    GATE_B = 512 + 16
    MAXC = 16
    MAXH = 6
    IDX_PRE = 8

    def _shfl_bfly(val_f32, xor):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.bfly.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.uint32(xor),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _shfl_idx(val_f32, src_lane):
        out = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(
            out,
            txl.reinterpret(val_f32, ty="uint32"),
            txl.cast(src_lane, "uint32"),
            txl.uint32(31),
            txl.uint32(FULL),
        )
        return txl.reinterpret(out, ty="float32")

    def _f2(a, b):
        return txl.cuda.make_float2(a, b)

    def _rng(name):
        """IKET range token (stripped by the production pipeline)."""
        token = txl.alloc_local([1], "uint32")
        txl.assign(token[0], txl.cuda.iket.range_start(name))
        return token

    def _rng_end(token):
        txl.cuda.iket.range_end(token[0])

    def build_kernel(
        *,
        T,
        H,
        HV,
        gate_lb,
        cpt,
        num_units,
        num_main,
        per_sm,
        copy_est=0,
        allreduce=None,
        bar_arrive=False,
        warp_auto=True,
        vec_split=True,
        nw=4,
        l2pf=False,
        backend_config=None,
    ):
        assert D % cpt == 0 and cpt % (4 * nw) == 0, "each warp needs a multiple of 4 rows"
        G = HV // H
        NT = 32 * nw
        rows_per_warp = cpt // nw
        J = rows_per_warp // 4
        M = 2 * J
        R = max(1, M // 8)
        split = D // cpt
        tile_elems = cpt * D
        tile_bytes = tile_elems * 2
        raw_bytes = T * RAW_TOK_B + (GATE_B if gate_lb else 0)
        raw_elems = raw_bytes // 2
        nphase = T + 1
        load_piece = min(tile_bytes, 16384)
        assert tile_bytes % load_piece == 0
        n_pieces = tile_bytes // load_piece
        num_ctas = num_units
        assert T == 1 and not vec_split
        pmax = tile_bytes // 4
        spec = T > 1
        DCU = HV * split
        if allreduce is None:
            allreduce = J <= 2
        if num_main > num_units:
            hole_base0 = num_units
        else:
            hole_base0 = num_units % num_main
        hole_cnt0 = num_main - hole_base0

        if hole_cnt0 == 0 or copy_est > hole_cnt0 * max(MAXH, T + 1):
            hole_base0, hole_cnt0 = 0, num_main

        @txl.kernel()
        def kda_decode_persist(
            q: txl.Tensor((txl.int64(),), "bfloat16"),
            k: txl.Tensor((txl.int64(),), "bfloat16"),
            v: txl.Tensor((txl.int64(),), "bfloat16"),
            g: txl.Tensor((txl.int64(),), "bfloat16"),
            beta: txl.Tensor((txl.int64(),), "bfloat16"),
            a_log: txl.Tensor((txl.int64(),), "float32"),
            dt_bias: txl.Tensor((txl.int64(),), "float32"),
            state_in: txl.Tensor((txl.int64(),), "bfloat16"),
            state_out: txl.Tensor((txl.int64(),), "bfloat16"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            ssm_idx: txl.Tensor((txl.int64(),), "int32"),
            num_accepted: txl.Tensor((txl.int64(),), "int32"),
            scale: "float32",
            lower_bound: "float32",
            num_slots: "int32",
            num_seqs: "int32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=num_ctas, block=nw * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=per_sm),
                backend_config=backend_config,
            )

            cta = txl.cta_id()
            tid = txl.thread_id()
            warp = txl.warp_id()
            lane = txl.lane_id()
            smem = txl.smem_pool()
            tiles = smem.alloc((3 * tile_elems,), "bfloat16", align=1024)
            raw = smem.alloc((2 * raw_elems,), "bfloat16", align=128)
            ftab = smem.alloc((nphase * FST,), "float32", align=16)
            vtab = smem.alloc((T * D,), "float32", align=16)
            svec = smem.alloc((2 * T + 2,), "float32", align=16)
            cpslots = smem.alloc((MAXC + 4,), "int32", align=16)
            bar_state = txl.MBarrier(smem, 3)
            bar_state.init(1)
            bar_vec = txl.MBarrier(smem, 2)
            bar_vec.init(nw if vec_split else 1)
            clc_handle = smem.pool.alloc((4,), "uint32", align=16)
            clc_mailbox = smem.pool.alloc((1,), "uint32", align=4)
            bar_clc = txl.MBarrier(smem, 1)
            bar_clc.init(1)
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.cta_sync()
            # MK links (records/kda_decode_multishape/plan.md): the launch, the vector and state TMA rings, the checkpoint bulk-store groups and,
            # with per-warp stores, the CTA barrier relaying the freed state stage to thread 0.
            launch = mk.link()
            l_vec = mk.link(mk.contracts.Mbarrier, bar_vec)
            l_state = mk.link(mk.contracts.Mbarrier, bar_state)
            l_store = mk.link(mk.contracts.BulkGroup)
            l_b1 = mk.link(mk.contracts.NamedBarrier, count=NT, rendezvous=True)

            def main_role():
                ks = lane & 7
                cw = lane >> 3
                nmain_me = txl.max((num_units - cta + num_main - 1) // num_main, txl.int32(0))
                ck = txl.local_scalar("int32", init=txl.int32(0))
                scount = txl.local_scalar("int32", init=txl.int32(0))
                vcount = txl.local_scalar("int32", init=txl.int32(0))
                slot0_next = txl.local_scalar("int32", init=txl.int32(0))
                acc_next = txl.local_scalar("int32", init=txl.int32(1))
                acc_next2 = txl.local_scalar("int32", init=txl.int32(1))
                slot0_next2 = txl.local_scalar("int32", init=txl.int32(0))
                clc_phase = txl.local_scalar("int32", init=txl.int32(0))

                def unit_coords(uu):
                    head = uu // split
                    part = uu % split
                    hv = head % HV
                    n = head // HV
                    return head, part, hv, n, hv // G

                def staging(tile, on, kind=PW):
                    """MK: the stage rows one checkpoint issuer stores (its warp's rows, or the whole stage); none
                    unless `on`."""
                    r0 = tile * tile_elems + (warp * rows_per_warp * D if warp_auto else 0)
                    size = rows_per_warp * D if warp_auto else tile_elems
                    return (kind(tiles[r0 : r0 + txl.if_then_else(on, size, 0)]),)

                def vec_pieces(uu, toks, gate, stage):
                    """MK: the `raw` slices of stage `stage` the TMAs of tokens `toks` (and of the gate parameters)
                    write, and their sources."""
                    _, _, hv, n, h = unit_coords(uu)
                    dst, src = [], []
                    for t in toks:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        b0 = txl.cast(tok, "int64") * HV + hv
                        b0 = b0 - b0 % 8
                        rb = stage * raw_elems + t * (RAW_TOK_B // 2)
                        dst.append(PW(raw[rb : rb + RAW_TOK_B // 2]))
                        src += [PR(q[qk_off : qk_off + D]), PR(k[qk_off : qk_off + D]), PR(g[vg_off : vg_off + D]),
                                PR(v[vg_off : vg_off + D]), PR(beta[b0 : b0 + 8])]
                    if gate:
                        gb = stage * raw_elems + T * (RAW_TOK_B // 2)
                        dst.append(PW(raw[gb : gb + GATE_B // 2]))
                        src += [PR(dt_bias[h * D : h * D + D]), PR(a_log[h - h % 4 : h - h % 4 + 4])]
                    return tuple(dst), tuple(src)

                def issue_vec(uu, stage):
                    """Lane 0 of warp w: TMA-prefetch tokens t = w, w+4, ... of unit uu's raw q/k/g/v/beta into `raw`;
                    warp 0 also fetches the gate parameters. Each issuing lane arrives with its own byte count."""
                    _, _, hv, n, h = unit_coords(uu)
                    nwi = nw if vec_split else 1
                    for w in range(nwi):
                        toks = [t for t in range(T) if t % nwi == w]
                        nbytes = len(toks) * RAW_TOK_B + (
                            (GATE_B if gate_lb else 0) if w == 0 else 0
                        )
                        with txl.if_(warp == w), txl.then_():
                            dst, src = vec_pieces(uu, toks, gate_lb and w == 0, stage)
                            mk.take(launch, uu, owns=src + dst)
                            mk.give(l_vec, vcount, at=(stage,), owns=(), completion="target", tx=nbytes)
                            for t in toks:
                                _issue_vec_token(n, hv, h, t, stage)
                            if gate_lb and w == 0:
                                gb = stage * raw_elems + T * (RAW_TOK_B // 2)
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb]),
                                    dt_bias.ptr_to([h * D]),
                                    txl.uint32(512),
                                    bar_vec.ptr_to([stage]),
                                )
                                txl.ptx[_BULK_G2S](
                                    raw.ptr_to([gb + 256]),
                                    a_log.ptr_to([h - (h % 4)]),
                                    txl.uint32(16),
                                    bar_vec.ptr_to([stage]),
                                )
                            mk.give(l_vec, vcount, at=(stage,), owns=dst, completion="target")

                def _issue_vec_token(n, hv, h, t, stage):
                    if True:
                        tok = n * T + t
                        qk_off = (txl.cast(tok, "int64") * H + h) * D
                        vg_off = (txl.cast(tok, "int64") * HV + hv) * D
                        rb = stage * raw_elems + t * (RAW_TOK_B // 2)
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb]),
                            q.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([stage]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 128]),
                            k.ptr_to([qk_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([stage]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 256]),
                            g.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([stage]),
                        )
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 384]),
                            v.ptr_to([vg_off]),
                            txl.uint32(256),
                            bar_vec.ptr_to([stage]),
                        )
                        bidx = txl.cast(tok, "int64") * HV + hv
                        txl.ptx[_BULK_G2S](
                            raw.ptr_to([rb + 512]),
                            beta.ptr_to([bidx - (bidx % 8)]),
                            txl.uint32(16),
                            bar_vec.ptr_to([stage]),
                        )

                def tile_load(tile, slot, hv, part):
                    """Thread 0: TMA load of cpt rows of (slot, hv) from initial_state into `tile` (no expect_tx)."""
                    src0 = (txl.cast(slot, "int64") * HV + hv) * (D * D) + part * cpt * D
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([0]),
                        )

                hole_base = hole_base0
                hole_cnt = hole_cnt0

                def copy_coords(kc):
                    c = kc * hole_cnt + (cta - hole_base)
                    return (c % DCU) // split, c % split

                def issue_state(uu, slot0, state_stage):
                    """Thread 0: TMA load of the unit's state rows into tile A."""
                    _, part, hv, n, _ = unit_coords(uu)
                    s0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    stage_rows = PW(tiles[state_stage * tile_elems : (state_stage + 1) * tile_elems])
                    mk.take(launch, uu, owns=(PR(state_in[s0 : s0 + tile_elems]), stage_rows))
                    mk.give(l_state, scount, at=(state_stage,), owns=(), completion="target", tx=tile_bytes)
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_G2S](
                            tiles.ptr_to([state_stage * tile_elems + pc * (load_piece // 2)]),
                            state_in.ptr_to([src0 + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                            bar_state.ptr_to([state_stage]),
                        )
                    mk.give(l_state, scount, at=(state_stage,), owns=(stage_rows,), completion="target")

                def start_slot(uu, acc_val):
                    _, _, _, n, _ = unit_coords(uu)
                    if not spec:
                        return n
                    acc_c = txl.max(txl.min(acc_val, txl.int32(T)), txl.int32(1))
                    s = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(s, ssm_idx.ptr_to([n * T + acc_c - 1]))
                    return s

                def load_acc(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    txl.ptx.ld.global_.s32(acc_next, num_accepted.ptr_to([n]))

                def load_acc2(uu):
                    _, _, _, n, _ = unit_coords(uu)
                    txl.ptx.ld.global_.s32(acc_next2, num_accepted.ptr_to([n]))

                def prefetch_l2(uu, slot0):
                    """Thread 0: pull the state rows of unit uu (two units ahead) into L2 so the later TMA load
                    does not queue behind the checkpoint write stream in DRAM."""
                    if not l2pf:
                        return
                    _, part, hv, n, _ = unit_coords(uu)
                    src0 = (txl.cast(slot0, "int64") * HV + hv) * (D * D) + part * cpt * D
                    txl.ptx["cp.async.bulk.prefetch.L2.global"](
                        state_in.ptr_to([src0]), txl.uint32(tile_bytes)
                    )

                if spec:
                    total_idx = num_seqs * T
                    idx_pre = txl.alloc_local((IDX_PRE,), "int32")
                    for i in range(IDX_PRE):
                        txl.assign(idx_pre[i], txl.int32(-1))
                        with txl.if_(i * NT + tid < total_idx), txl.then_():
                            txl.ptx.ld.global_.s32(idx_pre[i], ssm_idx.ptr_to([i * NT + tid]))

                with (
                    txl.if_((lane == 0) & (cta < num_units) & (vec_split or (warp == 0))),
                    txl.then_(),
                ):
                    with mk.task("prologue", cta):
                        issue_vec(cta, 0)
                with txl.if_((tid == 0) & (cta < num_units)), txl.then_():
                    prologue = mk.task("prologue", cta)
                    prologue.__enter__()
                    if spec:
                        n0 = unit_coords(cta)[3]
                        a0 = txl.local_scalar("int32")
                        txl.ptx.ld.global_.s32(a0, num_accepted.ptr_to([n0]))
                        cands = txl.alloc_local((T,), "int32")
                        for t in range(T):
                            txl.ptx.ld.global_.s32(cands[t], ssm_idx.ptr_to([n0 * T + t]))
                        acc_c = txl.max(txl.min(a0, txl.int32(T)), txl.int32(1))
                        sel = cands[T - 1]
                        for t in range(T - 2, -1, -1):
                            sel = txl.if_then_else(acc_c == t + 1, cands[t], sel)
                        issue_state(cta, sel)
                        with txl.if_(cta + num_main < num_units), txl.then_():
                            load_acc(cta + num_main)
                        if l2pf:
                            with txl.if_(cta + 2 * num_main < num_units), txl.then_():
                                load_acc2(cta + 2 * num_main)
                    else:
                        issue_state(cta, unit_coords(cta)[3], 0)
                    prologue.__exit__(None, None, None)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                        bar_clc.ptr_to([0]), txl.uint32(16)
                    )
                    txl.ptx[_TRY_CANCEL](txl.address_of(clc_handle[0]), bar_clc.ptr_to([0]))

                def build_flags(cb):
                    """All threads: touched-slot flags for slots [cb, cb + pmax) as u32 in tile B."""
                    nz = txl.min(txl.int32(pmax), num_slots - cb)
                    with txl.serial(0, (nz + NT - 1) // NT, unroll=False) as i:
                        pz = i * NT + tid
                        with txl.if_(pz < nz), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * pz]), txl.uint32(0)
                            )
                    txl.cuda.cta_sync()
                    total = num_seqs * T
                    for i in range(IDX_PRE):
                        rel = idx_pre[i] - cb
                        with txl.if_((i * NT + tid < total) & (rel >= 0) & (rel < pmax)), txl.then_():
                            txl.ptx.st.shared.b32(
                                tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                            )
                    with txl.serial(IDX_PRE, (total + NT - 1) // NT, unroll=False) as i:
                        e = i * NT + tid
                        with txl.if_(e < total), txl.then_():
                            sidx = txl.local_scalar("int32")
                            txl.ptx.ld.global_.s32(sidx, ssm_idx.ptr_to([e]))
                            rel = sidx - cb
                            with txl.if_((rel >= 0) & (rel < pmax)), txl.then_():
                                txl.ptx.st.shared.b32(
                                    tiles.ptr_to([tile_elems + 2 * rel]), txl.uint32(1)
                                )
                    txl.cuda.cta_sync()

                def scan_untouched(cb, cnt, want_rank, dst_idx):
                    """Warp 0: walk the flags of chunk cb; record the slots of this CTA's copy units
                    (fast path, want_rank None), or the slot of `want_rank` into cpslots[dst_idx]."""
                    pend = txl.min(pmax, num_slots - cb)
                    with txl.serial(0, (pend + 31) // 32, unroll=False) as b:
                        pl = b * 32 + lane
                        valid = pl < pend
                        flag = txl.local_scalar("uint32", init=txl.uint32(1))
                        with txl.if_(valid), txl.then_():
                            txl.ptx.ld.shared.b32(flag, tiles.ptr_to([tile_elems + 2 * pl]))
                        untouched = flag == txl.uint32(0)
                        upred = txl.local_scalar(
                            "uint32", init=txl.if_then_else(untouched, txl.uint32(1), txl.uint32(0))
                        )
                        mask = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(mask, txl.ptx.pred(upred), txl.uint32(FULL))
                        below = txl.bitwise_and(
                            mask, (txl.uint32(1) << txl.cast(lane, "uint32")) - txl.uint32(1)
                        )
                        rank = cnt + txl.cast(txl.popcount(below), "int32")
                        with txl.if_(untouched), txl.then_():
                            slot = cb + pl
                            if want_rank is None:
                                lo = rank * DCU
                                hi = lo + DCU
                                me = cta - hole_base

                                c0 = txl.local_scalar(
                                    "int32", init=lo + ((me - lo) % hole_cnt + hole_cnt) % hole_cnt
                                )
                                with txl.if_(me >= 0), txl.then_():
                                    with txl.while_(c0 < hi):
                                        kk = (c0 - me) // hole_cnt
                                        with txl.if_(kk < MAXC), txl.then_():
                                            txl.ptx.st.shared.b32(
                                                cpslots.ptr_to([kk]),
                                                txl.reinterpret(slot, ty="uint32"),
                                            )
                                        txl.assign(c0, c0 + hole_cnt)
                            else:
                                with txl.if_((want_rank >= 0) & (rank == want_rank)), txl.then_():
                                    txl.ptx.st.shared.b32(
                                        cpslots.ptr_to([dst_idx]),
                                        txl.reinterpret(slot, ty="uint32"),
                                    )
                        txl.assign(cnt, cnt + txl.cast(txl.popcount(mask), "int32"))

                ncopy_me = txl.local_scalar("int32", init=txl.int32(0))
                copy_armed = txl.local_scalar("int32", init=txl.int32(0))
                if spec:
                    with txl.if_(tid < MAXC + 4), txl.then_():
                        txl.ptx.st.shared.b32(cpslots.ptr_to([tid]), txl.uint32(0))
                    cnt = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.serial(0, (num_slots + pmax - 1) // pmax, unroll=False) as chunk:
                        cb = chunk * pmax
                        build_flags(cb)
                        with txl.if_(warp == 0), txl.then_():
                            scan_untouched(cb, cnt, None, 0)
                        txl.cuda.cta_sync()
                    with txl.if_(tid == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            cpslots.ptr_to([MAXC]), txl.reinterpret(cnt, ty="uint32")
                        )
                    txl.cuda.cta_sync()
                    ucnt = txl.local_scalar("int32")
                    txl.ptx.ld.shared.b32(ucnt, cpslots.ptr_to([MAXC]))
                    total_copy = ucnt * DCU
                    me0 = cta - hole_base
                    txl.assign(
                        ncopy_me,
                        txl.if_then_else(
                            (me0 >= 0) & (total_copy > me0),
                            (total_copy - me0 + hole_cnt - 1) // hole_cnt,
                            txl.int32(0),
                        ),
                    )

                def preprocess(t, hv, h, stage):
                    """Warp-level: normalize q/k, decay, per-token scalars of token t from `raw`."""
                    rb = stage * raw_elems + t * (RAW_TOK_B // 2)
                    qw = txl.alloc_local((2,), "uint32", align=8)
                    kw = txl.alloc_local((2,), "uint32", align=8)
                    gw = txl.alloc_local((2,), "uint32", align=8)
                    vw = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(qw[0], qw[1], raw.ptr_to([rb + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(kw[0], kw[1], raw.ptr_to([rb + 128 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(gw[0], gw[1], raw.ptr_to([rb + 256 + lane * 4]))
                    txl.ptx.ld.shared.v2.b32(vw[0], vw[1], raw.ptr_to([rb + 384 + lane * 4]))
                    bbits = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(bbits, raw.ptr_to([rb + 512 + (hv % 8)]))
                    qf = txl.alloc_local((4,), "float32")
                    kf = txl.alloc_local((4,), "float32")
                    gf = txl.alloc_local((4,), "float32")
                    vf = txl.alloc_local((4,), "float32")
                    for src, dst in ((qw, qf), (kw, kf), (gw, gf), (vw, vf)):
                        for p2 in range(2):
                            txl.assign(
                                dst[2 * p2],
                                txl.cuda.uint_as_float(txl.shift_left(src[p2], txl.uint32(16))),
                            )
                            txl.assign(
                                dst[2 * p2 + 1],
                                txl.cuda.uint_as_float(
                                    txl.bitwise_and(src[p2], txl.uint32(0xFFFF0000))
                                ),
                            )

                    sq = txl.local_scalar("float32", init=txl.float32(0.0))
                    sk = txl.local_scalar("float32", init=txl.float32(0.0))
                    cpart = txl.local_scalar("float32", init=txl.float32(0.0))
                    for e in range(4):
                        txl.ptx["fma.rn.f32"](sq, qf[e], qf[e], sq)
                        txl.ptx["fma.rn.f32"](sk, kf[e], kf[e], sk)
                        txl.ptx["fma.rn.f32"](cpart, qf[e], kf[e], cpart)
                    for x in (16, 8, 4, 2, 1):
                        txl.ptx["add.f32"](sq, sq, _shfl_bfly(sq, x))
                        txl.ptx["add.f32"](sk, sk, _shfl_bfly(sk, x))
                        txl.ptx["add.f32"](cpart, cpart, _shfl_bfly(cpart, x))
                    rq = txl.local_scalar("float32")
                    rk = txl.local_scalar("float32")
                    tmp = txl.local_scalar("float32")
                    txl.ptx["add.f32"](tmp, sq, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rq, tmp)
                    txl.ptx["mul.f32"](rq, rq, scale)
                    txl.ptx["add.f32"](tmp, sk, txl.float32(1e-6))
                    txl.ptx["rsqrt.approx.ftz.f32"](rk, tmp)

                    txl.ptx["mul.f32"](cpart, cpart, rq)
                    txl.ptx["mul.f32"](cpart, cpart, rk)
                    for e in range(4):
                        txl.ptx["mul.f32"](qf[e], qf[e], rq)
                        txl.ptx["mul.f32"](kf[e], kf[e], rk)
                    if gate_lb:
                        gb = stage * raw_elems + T * (RAW_TOK_B // 2)
                        ea = txl.local_scalar("float32")
                        alog = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(alog, raw.ptr_to([gb + 256 + (h % 4) * 2]))
                        txl.ptx["mul.f32"](
                            tmp, txl.reinterpret(alog, ty="float32"), txl.float32(LOG2E)
                        )
                        txl.ptx["ex2.approx.ftz.f32"](ea, tmp)
                        bias = txl.alloc_local((4,), "uint32", align=16)
                        txl.ptx.ld.shared.v4.b32(
                            bias[0], bias[1], bias[2], bias[3], raw.ptr_to([gb + lane * 8])
                        )
                        for e in range(4):
                            x = txl.local_scalar("float32")
                            txl.ptx["add.f32"](x, gf[e], txl.reinterpret(bias[e], ty="float32"))
                            txl.ptx["mul.f32"](x, x, ea)
                            txl.ptx["mul.f32"](x, x, txl.float32(-LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](x, x)
                            txl.ptx["add.f32"](x, x, txl.float32(1.0))
                            txl.ptx["rcp.approx.ftz.f32"](x, x)
                            txl.ptx["mul.f32"](x, x, lower_bound)
                            txl.ptx["mul.f32"](x, x, txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], x)
                    else:
                        for e in range(4):
                            txl.ptx["mul.f32"](gf[e], gf[e], txl.float32(LOG2E))
                            txl.ptx["ex2.approx.ftz.f32"](gf[e], gf[e])
                    for pp in range(2):
                        pair = lane * 2 + pp
                        ent = t * FST + pair * 8 + (pair >> 3) * 4
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + 2]),
                            txl.reinterpret(gf[2 * pp], ty="uint32"),
                            txl.reinterpret(gf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v4.b32(
                            ftab.ptr_to([ent + 4]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                            txl.reinterpret(qf[2 * pp], ty="uint32"),
                            txl.reinterpret(qf[2 * pp + 1], ty="uint32"),
                        )
                        txl.ptx.st.shared.v2.b32(
                            ftab.ptr_to([ent + FST]),
                            txl.reinterpret(kf[2 * pp], ty="uint32"),
                            txl.reinterpret(kf[2 * pp + 1], ty="uint32"),
                        )
                    txl.ptx.st.shared.v4.b32(
                        vtab.ptr_to([t * D + lane * 4]),
                        txl.reinterpret(vf[0], ty="uint32"),
                        txl.reinterpret(vf[1], ty="uint32"),
                        txl.reinterpret(vf[2], ty="uint32"),
                        txl.reinterpret(vf[3], ty="uint32"),
                    )
                    with txl.if_(lane == 0), txl.then_():
                        bf = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf, txl.cast(bbits, "uint16"))
                        txl.ptx.st.shared.v2.b32(
                            svec.ptr_to([2 * t]),
                            txl.reinterpret(bf, ty="uint32"),
                            txl.reinterpret(cpart, ty="uint32"),
                        )

                S = txl.alloc_local((J * 8,), "uint64", align=8)
                d1 = txl.alloc_local((J,), "uint64", align=8)
                d2 = txl.alloc_local((J,), "uint64", align=8)
                ub = txl.alloc_local((J,), "float32")
                zero2 = _f2(txl.float32(0.0), txl.float32(0.0))

                def vec_ptr(phase, i):
                    cs = txl.bitwise_xor(txl.int32(i // 4), ks >> 2)
                    pair = ks * 8 + cs * 4 + (i % 4)
                    return ftab.ptr_to([phase * FST + pair * 8 + ks * 4])

                def reduce_and_finish(t, hv, n, row0):
                    """Reduce-scatter d1/d2 over the 8 k-slice lanes; lane owns R columns; broadcast u."""
                    bc = txl.alloc_local((2,), "uint32", align=8)
                    txl.ptx.ld.shared.v2.b32(bc[0], bc[1], svec.ptr_to([2 * t]))
                    beta_t = txl.reinterpret(bc[0], ty="float32")
                    c_t = txl.reinterpret(bc[1], ty="float32")
                    vals = []
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d1[j]), txl.cuda.float2_y(d1[j]))
                        vals.append(r)
                    for j in range(J):
                        r = txl.local_scalar("float32")
                        txl.ptx["add.f32"](r, txl.cuda.float2_x(d2[j]), txl.cuda.float2_y(d2[j]))
                        vals.append(r)
                    if allreduce:
                        for s in (1, 2, 4):
                            for i in range(M):
                                txl.ptx["add.f32"](vals[i], vals[i], _shfl_bfly(vals[i], s))
                        tok = n * T + t
                        out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                        for j in range(J):
                            col = warp * rows_per_warp + j * 4 + cw
                            vv = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                            diff = txl.local_scalar("float32")
                            txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), vals[j])
                            txl.ptx["mul.f32"](ub[j], diff, beta_t)
                            o = txl.local_scalar("float32")
                            txl.ptx["fma.rn.f32"](o, c_t, ub[j], vals[J + j])
                            ob = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(ob, o)
                            txl.ptx.st.global_.b16(
                                output.ptr_to([out_base + col]), ob, pred=txl.EQ(ks, 0)
                            )
                        return
                    for s in (4, 2, 1):
                        if len(vals) > 1:
                            half = len(vals) // 2
                            b = ((ks // s) & 1) != 0
                            nxt = []
                            for i in range(half):
                                send = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i], vals[i + half])
                                )
                                keep = txl.local_scalar(
                                    "float32", init=txl.if_then_else(b, vals[i + half], vals[i])
                                )
                                r = txl.local_scalar("float32")
                                txl.ptx["add.f32"](r, keep, _shfl_bfly(send, s))
                                nxt.append(r)
                            vals = nxt
                        else:
                            txl.ptx["add.f32"](vals[0], vals[0], _shfl_bfly(vals[0], s))
                    assert len(vals) == R

                    is_d2 = (ks >> 2) != 0
                    jbase = ((ks & 3) * M) // 8
                    tok = n * T + t
                    out_base = (txl.cast(tok, "int64") * HV + hv) * D + row0
                    uloc = txl.alloc_local((R,), "float32")
                    for i in range(R):
                        other = txl.local_scalar("float32", init=_shfl_bfly(vals[i], 4))
                        dd1 = txl.if_then_else(is_d2, other, vals[i])
                        dd2 = txl.if_then_else(is_d2, vals[i], other)
                        col = warp * rows_per_warp + (jbase + i) * 4 + cw
                        vv = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(vv, vtab.ptr_to([t * D + row0 + col]))
                        diff = txl.local_scalar("float32")
                        txl.ptx["sub.f32"](diff, txl.reinterpret(vv, ty="float32"), dd1)
                        txl.ptx["mul.f32"](uloc[i], diff, beta_t)
                        o = txl.local_scalar("float32")
                        txl.ptx["fma.rn.f32"](o, c_t, uloc[i], dd2)
                        ob = txl.local_scalar("uint16")
                        txl.ptx.cvt.rn.bf16.f32(ob, o)
                        txl.ptx.st.global_.b16(
                            output.ptr_to([out_base + col]), ob, pred=txl.LT(ks, 4)
                        )
                    for j in range(J):
                        src = (lane & 0x18) | ((j * 8) // M)
                        txl.assign(ub[j], _shfl_idx(uloc[j % R], src))

                def update_pass(phase, tile, with_dots):
                    if with_dots:
                        for j in range(J):
                            txl.assign(d1[j], zero2)
                            txl.assign(d2[j], zero2)
                    u2 = txl.alloc_local((J,), "uint64", align=8)
                    for j in range(J):
                        txl.assign(u2[j], _f2(ub[j], ub[j]))
                    for c in range(2):
                        kp2 = txl.alloc_local((4,), "uint64", align=8)
                        a2 = txl.alloc_local((4,), "uint64", align=8)
                        k2 = txl.alloc_local((4,), "uint64", align=8)
                        q2 = txl.alloc_local((4,), "uint64", align=8)
                        for ii in range(4):
                            i = c * 4 + ii
                            if with_dots:
                                txl.ptx.ld.shared.v2.b64(kp2[ii], a2[ii], vec_ptr(phase, i))
                                txl.ptx.ld.shared.v2.b64(
                                    k2[ii], q2[ii], txl.ptx.addr(vec_ptr(phase, i), 16)
                                )
                            else:
                                txl.ptx.ld.shared.b64(kp2[ii], vec_ptr(phase, i))
                        for j in range(J):
                            packed = txl.alloc_local((4,), "uint32", align=16)
                            for ii in range(4):
                                i = c * 4 + ii
                                txl.ptx.fma.rn.f32x2(S[j * 8 + i], kp2[ii], u2[j], S[j * 8 + i])
                                txl.assign(
                                    packed[ii],
                                    txl.cuda.float22bfloat162_rn_from_float2(S[j * 8 + i]),
                                )
                                if with_dots:
                                    txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2[ii], S[j * 8 + i])
                                    txl.ptx.fma.rn.f32x2(d1[j], k2[ii], S[j * 8 + i], d1[j])
                                    txl.ptx.fma.rn.f32x2(d2[j], q2[ii], S[j * 8 + i], d2[j])
                            row = warp * rows_per_warp + j * 4 + cw
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.st.shared.v4.b32(
                                tiles.ptr_to([tile * tile_elems + row * D + ks * 16 + cs * 8]),
                                packed[0],
                                packed[1],
                                packed[2],
                                packed[3],
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()

                def store_barrier():
                    """All warps' staging writes complete -> warp 0 may issue the TMA store.

                    Warps 1..3 only arrive (named barrier 1, 128 threads) and continue; warp 0 waits.
                    """
                    if bar_arrive:
                        with txl.if_(warp == 0):
                            with txl.then_():
                                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NT))
                            with txl.else_():
                                txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(NT))
                    else:
                        txl.cuda.cta_sync()

                def store_checkpoint(tile, dst_slot, hv, row0, checkpoint=True):
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + row0 * D
                    # The destination rows stay with the issuing task (the store runs to the launch's end).
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + tile_elems]),))
                    for pc in range(n_pieces):
                        txl.ptx[_BULK_S2G](
                            state_out.ptr_to([dst0 + pc * (load_piece // 2)]),
                            tiles.ptr_to([tile * tile_elems + pc * (load_piece // 2)]),
                            txl.uint32(load_piece),
                        )
                    if checkpoint:
                        mk.give(l_store, warp, owns=staging(tile, True, PR))
                    else:
                        txl.ptx.cp.async_.bulk.commit_group()

                def store_warp_rows(tile, dst_slot, hv, row0):
                    """Lane 0 of the calling warp: bulk store of this warp's rows_per_warp rows of `tile`."""
                    wrow = row0 + warp * rows_per_warp
                    dst0 = (txl.cast(dst_slot, "int64") * HV + hv) * (D * D) + wrow * D
                    mk.take(launch, dst_slot, owns=(PW(state_out[dst0 : dst0 + rows_per_warp * D]),))
                    txl.ptx[_BULK_S2G](
                        state_out.ptr_to([dst0]),
                        tiles.ptr_to([tile * tile_elems + warp * rows_per_warp * D]),
                        txl.uint32(rows_per_warp * D * 2),
                    )
                    mk.give(l_store, warp, owns=staging(tile, True, PR))

                u = txl.local_scalar("int32", init=cta)
                with txl.while_((u >= 0) & (u < num_units)):
                    head, part, hv, n, h = unit_coords(u)
                    row0 = part * cpt
                    cur_slot = txl.local_scalar("int32")
                    nxt_slot = txl.local_scalar("int32")
                    # The CLC poll runs inside the unit, between its two halves (records/kda_decode_multishape/plan.md): `unit_load` waits for
                    # the vectors and the state, `unit` computes from the registers.
                    unit_load = mk.task("unit_load", u)
                    unit_load.__enter__()
                    scratch = (PW(ftab[0 : nphase * FST]), PW(vtab[0 : T * D]), PW(svec[0 : 2 * T + 2]))
                    mk.take(launch, u, owns=scratch)

                    txl.cuda.iket.mark("unit-start")
                    tk = _rng("wait-vec")
                    vec_stage = txl.local_scalar("int32", init=vcount & 1)
                    vec_rows = PW(raw[vec_stage * raw_elems : (vec_stage + 1) * raw_elems])
                    mk.take(l_vec, vcount, at=(vec_stage, (vcount >> 1) & 1), owns=(vec_rows,))
                    txl.assign(vcount, vcount + txl.int32(1))
                    _rng_end(tk)
                    tk = _rng("preprocess")
                    with txl.if_(lane == 0 if warp_auto else tid == 0), txl.then_():
                        if spec:
                            txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T]))
                        else:
                            txl.assign(nxt_slot, n)
                    with txl.if_(tid == 0), txl.then_():
                        if spec:
                            with txl.if_(has_next), txl.then_():
                                txl.assign(slot0_next, start_slot(u + num_main, acc_next))
                            if l2pf:
                                with txl.if_(u + 2 * num_main < num_units), txl.then_():
                                    txl.assign(slot0_next2, start_slot(u + 2 * num_main, acc_next2))
                                    prefetch_l2(u + 2 * num_main, slot0_next2)
                    for rnd in range((T + nw - 1) // nw):
                        t = rnd * nw + warp
                        if rnd * nw + nw <= T:
                            preprocess(t, hv, h, vec_stage)
                        else:
                            with txl.if_(t < T), txl.then_():
                                preprocess(t, hv, h, vec_stage)

                    if warp_auto:
                        # Repair (records/kda_decode_multishape/plan.md): warps 1-3 complete the reads of their stores two units back, whose stage
                        # thread 0 reloads next; the CTA barrier relays the rows to thread 0.
                        freed = (vcount >= 3) & (lane == 0) & (warp != 0)
                        with txl.if_((lane == 0) & (warp != 0)), txl.then_():
                            with txl.if_(vcount >= 3):
                                with txl.then_():
                                    mk.take(l_store, warp, at=(1, "read"), owns=staging(vcount % 3, True, PR))
                                with txl.else_():
                                    txl.ptx.cp.async_.bulk.wait_group.read(1)
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(l_b1, 0, at=(0,), owns=staging(vcount % 3, freed, PR) + scratch + (vec_rows,))
                        relayed = vcount % 3 * tile_elems + rows_per_warp * D
                        relayed = PW(tiles[relayed : relayed + txl.if_then_else((vcount >= 3) & (tid == 0), tile_elems - rows_per_warp * D, 0)])
                        # The barrier's take in a Task of its own (the rendezvous's give and take in different
                        # instances, records/kda_decode_multishape/plan.md); the unit's tables and vector rows travel with it, so the rest of the
                        # load runs there.
                        unit_load.__exit__(None, None, None)
                        unit_load = mk.task("unit_load_relay", u)
                        unit_load.__enter__()
                        mk.take(l_b1, 0, at=(0,), owns=(relayed,) + scratch + (vec_rows,))
                        mk.give(launch, u, owns=(relayed,))
                    else:
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.cuda.cta_sync()
                    _rng_end(tk)

                    tk = _rng("wait-state")
                    state_stage = txl.local_scalar("int32", init=scount % 3)
                    stage_rows = PW(tiles[state_stage * tile_elems : (state_stage + 1) * tile_elems])
                    mk.take(l_state, scount, at=(state_stage, (scount // 3) & 1), owns=(stage_rows,))
                    txl.assign(scount, scount + txl.int32(1))
                    _rng_end(tk)
                    mk.give(launch, u, owns=scratch + (vec_rows, stage_rows))
                    unit_load.__exit__(None, None, None)
                    next_state_stage = txl.local_scalar("int32", init=scount % 3)
                    nxt_u = txl.local_scalar("int32", init=txl.int32(-1))
                    with txl.if_(tid == 0), txl.then_():
                        bar_clc.wait(0, clc_phase)
                        txl.assign(clc_phase, clc_phase ^ txl.int32(1))
                        cancelled = txl.local_scalar("uint32")
                        txl.query_cancel_first_ctaid_x(cancelled, txl.address_of(clc_handle[0]))
                        txl.assign(nxt_u, txl.reinterpret(cancelled, ty="int32"))
                        txl.ptx.st.shared.b32(clc_mailbox.ptr_to([0]), cancelled)
                        with txl.if_(cancelled != txl.uint32(CLC_SENTINEL)), txl.then_():
                            prefetch = mk.task("prefetch", txl.reinterpret(cancelled, ty="int32"))
                            prefetch.__enter__()
                            issue_vec(txl.reinterpret(cancelled, ty="int32"), vcount & 1)
                            # Thread 0's stores up to the previous unit's: its rows of that unit's stage.
                            with txl.if_(vcount >= 2):
                                with txl.then_():
                                    prev_rows = staging((vcount + 1) % 3, True, PR)
                                    mk.take(l_store, warp, at=(0, "read"), owns=prev_rows)
                                    mk.give(launch, u, owns=prev_rows)
                                with txl.else_():
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                            issue_state(
                                txl.reinterpret(cancelled, ty="int32"),
                                unit_coords(txl.reinterpret(cancelled, ty="int32"))[3],
                                next_state_stage,
                            )
                            prefetch.__exit__(None, None, None)
                            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                                bar_clc.ptr_to([0]), txl.uint32(16)
                            )
                            txl.ptx[_TRY_CANCEL](txl.address_of(clc_handle[0]), bar_clc.ptr_to([0]))
                    unit_task = mk.task("unit", u)
                    unit_task.__enter__()
                    outputs = mk.permission.each(T, lambda t: PW(output[
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 :
                        (txl.cast(n * T + t, "int64") * HV + hv) * D + row0 + cpt]))
                    mk.take(launch, u, owns=scratch + (stage_rows, outputs))
                    tk = _rng("ld-state")
                    for j in range(J):
                        row = warp * rows_per_warp + j * 4 + cw
                        for c in range(2):
                            wds = txl.alloc_local((4,), "uint32", align=16)
                            cs = txl.bitwise_xor(txl.int32(c), ks >> 2)
                            txl.ptx.ld.shared.v4.b32(
                                wds[0],
                                wds[1],
                                wds[2],
                                wds[3],
                                tiles.ptr_to(
                                    [state_stage * tile_elems + row * D + ks * 16 + cs * 8]
                                ),
                            )
                            for i in range(4):
                                txl.assign(
                                    S[j * 8 + c * 4 + i],
                                    _f2(
                                        txl.cuda.uint_as_float(
                                            txl.shift_left(wds[i], txl.uint32(16))
                                        ),
                                        txl.cuda.uint_as_float(
                                            txl.bitwise_and(wds[i], txl.uint32(0xFFFF0000))
                                        ),
                                    ),
                                )

                    _rng_end(tk)
                    tk = _rng("phase0")
                    for j in range(J):
                        txl.assign(d1[j], zero2)
                        txl.assign(d2[j], zero2)
                    for i in range(8):
                        a2 = txl.local_scalar("uint64")
                        k2 = txl.local_scalar("uint64")
                        q2 = txl.local_scalar("uint64")
                        txl.ptx.ld.shared.b64(a2, txl.ptx.addr(vec_ptr(0, i), 8))
                        txl.ptx.ld.shared.v2.b64(k2, q2, txl.ptx.addr(vec_ptr(0, i), 16))
                        for j in range(J):
                            txl.ptx.mul.rn.f32x2(S[j * 8 + i], a2, S[j * 8 + i])
                            txl.ptx.fma.rn.f32x2(d1[j], k2, S[j * 8 + i], d1[j])
                            txl.ptx.fma.rn.f32x2(d2[j], q2, S[j * 8 + i], d2[j])
                    reduce_and_finish(0, hv, n, row0)
                    _rng_end(tk)

                    issuer = lane == 0 if warp_auto else tid == 0

                    def tile_free_wait():
                        with txl.if_(issuer), txl.then_():
                            txl.ptx.cp.async_.bulk.wait_group.read(1)
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def store_done_sync():
                        if warp_auto:
                            txl.cuda.warp_sync()
                        else:
                            txl.cuda.cta_sync()

                    def issue_store(tile, slot):
                        if warp_auto:
                            store_warp_rows(tile, slot, hv, row0)
                        else:
                            store_checkpoint(tile, slot, hv, row0)

                    if T > 1:
                        with txl.serial(1, T, unroll=False) as ph:
                            tile = 1 + (ck & 1)
                            tk = _rng("wait-tile")
                            tile_free_wait()
                            _rng_end(tk)
                            tk = _rng("update")
                            update_pass(ph, tile, True)
                            _rng_end(tk)
                            tk = _rng("sync-store")
                            store_done_sync()
                            with txl.if_(issuer), txl.then_():
                                txl.assign(cur_slot, nxt_slot)
                                if spec:
                                    txl.ptx.ld.global_.s32(nxt_slot, ssm_idx.ptr_to([n * T + ph]))
                                issue_store(tile, cur_slot)
                            txl.assign(ck, ck + txl.int32(1))
                            _rng_end(tk)
                            tk = _rng("reduce")
                            reduce_and_finish(ph, hv, n, row0)
                            _rng_end(tk)

                    tile = state_stage
                    tk = _rng("update")
                    update_pass(T, tile, False)
                    _rng_end(tk)
                    tk = _rng("sync-store")
                    store_done_sync()
                    with txl.if_(issuer), txl.then_():
                        issue_store(tile, nxt_slot)

                    txl.cuda.cta_sync()
                    mk.give(launch, u, owns=scratch)
                    unit_task.__exit__(None, None, None)
                    _rng_end(tk)
                    next_bits = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(next_bits, clc_mailbox.ptr_to([0]))
                    txl.assign(nxt_u, txl.reinterpret(next_bits, ty="int32"))
                    txl.assign(u, nxt_u)

                if spec:
                    with txl.if_(ncopy_me > 0), txl.then_():
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.cp.async_.bulk.wait_group.read(0)
                        txl.cuda.cta_sync()
                        nfast = txl.min(ncopy_me, txl.int32(MAXC))
                        with txl.serial(0, (nfast + 2) // 3, unroll=False) as kb:
                            tk = _rng("copy-batch")
                            k0 = kb * 3
                            nb = txl.min(txl.int32(3), nfast - k0)
                            with txl.if_(tid == 0), txl.then_():
                                pre = (kb == 0) & (copy_armed == 1)
                                with txl.if_(pre == False), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                                        bar_state.ptr_to([0]),
                                        txl.cast(nb, "uint32") * txl.uint32(tile_bytes),
                                    )
                                for i in range(3):
                                    with txl.if_((i < nb) & ((i > 0) | (pre == False))), txl.then_():  # noqa: E712 - comparison builds an IR expression
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        tile_load(i, slot_c, hv_c, part_c)
                            bar_state.wait(0, scount & 1)
                            txl.assign(scount, scount + txl.int32(1))
                            with txl.if_(tid == 0), txl.then_():
                                for i in range(3):
                                    with txl.if_(i < nb), txl.then_():
                                        hv_c, part_c = copy_coords(k0 + i)
                                        slot_c = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([k0 + i]))
                                        store_checkpoint(i, slot_c, hv_c, part_c * cpt)
                                txl.ptx.cp.async_.bulk.wait_group.read(0)

                            txl.cuda.cta_sync()
                            _rng_end(tk)

                        with txl.if_(ncopy_me > MAXC), txl.then_():
                            txl.cuda.cta_sync()
                            with txl.serial(MAXC, ncopy_me, unroll=False) as kc:
                                rank = (kc * hole_cnt + (cta - hole_base)) // DCU
                                cnt3 = txl.local_scalar("int32", init=txl.int32(0))
                                with txl.serial(
                                    0, (num_slots + pmax - 1) // pmax, unroll=False
                                ) as chunk:
                                    cb = chunk * pmax
                                    build_flags(cb)
                                    with txl.if_(warp == 0), txl.then_():
                                        scan_untouched(cb, cnt3, rank, MAXC + 1)
                                    txl.cuda.cta_sync()
                                with txl.if_(tid == 0), txl.then_():
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                                        bar_state.ptr_to([0]), txl.uint32(tile_bytes)
                                    )
                                    tile_load(0, slot_c, hv_c, part_c)
                                bar_state.wait(0, scount & 1)
                                txl.assign(scount, scount + txl.int32(1))
                                with txl.if_(tid == 0), txl.then_():
                                    hv_c, part_c = copy_coords(kc)
                                    slot_c = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.b32(slot_c, cpslots.ptr_to([MAXC + 1]))
                                    store_checkpoint(0, slot_c, hv_c, part_c * cpt)
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.cuda.cta_sync()
                tk = _rng("drain")
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                _rng_end(tk)

            main_role()

        return kda_decode_persist

    OVERRIDE = {"vec_split": False}
    _COMPILED = {}

    def _pick_cpt(N, T, HV):
        heads = N * HV
        if heads <= 16:
            return 32
        return 64

    def _ctas_per_sm(cpt, T, gate_lb, nw=4):
        smem = (
            3 * cpt * D * 2
            + T * RAW_TOK_B
            + (GATE_B if gate_lb else 0)
            + (T + 1) * FST * 4
            + T * D * 4
            + 256
        )
        by_smem = (220 * 1024) // smem
        if nw == 4:
            by_regs = {16: 6, 32: 5, 64: 3, 128: 2}[cpt]
            if T == 1:
                by_regs = {16: 8, 32: 8, 64: 4, 128: 2}[cpt]
        else:
            by_regs = {32: 3, 64: 2, 128: 1}[cpt]
        return max(1, min(by_smem, by_regs))

    def _compile(*, backend_config=None, **kw):
        backend_config = resolve_backend_config(backend_config)
        cache_config = backend_config_key(backend_config)
        key = tuple(sorted(kw.items()))
        exe = _COMPILED.get((cache_config, key))
        if exe is None:
            kernel = build_kernel(**kw, backend_config=backend_config)
            target = cuda_target(backend_config=backend_config)
            exe = tvm_tirx.tirx.compile(kernel.mod, target=target, pipeline="tirx")
            _COMPILED[(cache_config, key)] = exe
        return exe

    def setup(data, N, T, *, backend_config=None):
        q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
        initial_state, final_state, output = (
            data["initial_state"],
            data["final_state"],
            data["output"],
        )
        H, HV = q.shape[-2], v.shape[-2]
        P = initial_state.shape[0]
        device = q.device
        gate_lb = data["A_log"] is not None
        spec = T > 1
        cpt = int(OVERRIDE.get("cpt", _pick_cpt(N, T, HV)))
        split = D // cpt
        num_units = N * HV * split
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        nw = int(OVERRIDE.get("nw", 4))
        per_sm = int(OVERRIDE.get("ctas_per_sm", _ctas_per_sm(cpt, T, gate_lb, nw)))
        copy_est = max(P - N * T, 0) * HV * split if spec else 0
        num_main = min(num_units + copy_est, per_sm * sms)
        per_sm = min(per_sm, max(1, -(-num_main // sms)))
        extra = {
            k: bool(OVERRIDE[k])
            for k in ("allreduce", "bar_arrive", "warp_auto", "vec_split")
            if k in OVERRIDE
        }
        if "warp_auto" not in extra:
            extra["warp_auto"] = (num_units + copy_est) <= 6 * num_main
        if "vec_split" not in extra:
            extra["vec_split"] = extra["warp_auto"] or (
                T == 6 and num_units + copy_est <= 10 * num_main
            )
        extra["nw"] = nw
        if "l2pf" in OVERRIDE:
            extra["l2pf"] = bool(OVERRIDE["l2pf"])
        else:
            extra["l2pf"] = T == 2 and num_units >= 8 * num_main
        exe = _compile(
            T=T,
            H=H,
            HV=HV,
            gate_lb=gate_lb,
            cpt=cpt,
            num_units=num_units,
            num_main=num_main,
            per_sm=per_sm,
            copy_est=copy_est,
            **extra,
            backend_config=backend_config,
        )

        dummy_f32 = torch.zeros(4, dtype=torch.float32, device=device)
        dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        a_log = data["A_log"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        dt_bias = data["dt_bias"].contiguous().view(-1).to(torch.float32) if gate_lb else dummy_f32
        ssm = data["ssm_state_indices"].contiguous().view(-1) if spec else dummy_i32
        acc = data["num_accepted_tokens"].contiguous().view(-1) if spec else dummy_i32
        lower_bound = float(data["lower_bound"]) if data["lower_bound"] is not None else 0.0
        scale = float(data["scale"])
        args = (
            q.view(-1),
            k.view(-1),
            v.view(-1),
            g.view(-1),
            beta.view(-1),
            a_log,
            dt_bias,
            initial_state.view(-1),
            final_state.view(-1),
            output.view(-1),
            ssm,
            acc,
            scale,
            lower_bound,
            int(P),
            int(N),
        )
        keep = (q, k, v, g, beta, a_log, dt_bias, initial_state, final_state, output, ssm, acc)

        def run():
            exe(*args)

        run._keep = keep
        run()
        torch.cuda.synchronize(device)
        return run

    return setup


_CLC_SETUP = _make_clc()
del _make_clc


def _candidate_setup(data, N, T, *, backend_config=None):
    """The candidate's own dispatch entry (its optimization-harness ``setup``)."""
    if T == 1 and N in (8, 32, 64, 128):
        return _CLC_SETUP(data, N, T, backend_config=backend_config)
    return _frontier_setup(data, N, T, backend_config=backend_config)


# ---------------------------------------------------------------------------
# Registry interface.
# ---------------------------------------------------------------------------

KERNEL_META = {
    "name": "kda_decode_multishape",
    "category": "kda",
    "runtime_cuda_archs": ["sm_100a"],
    "reference_requirements": (
        {"package": "flashinfer-python", "specifier": ">=0.6.18", "import": "flashinfer"},
        {"package": "nvidia-cutlass-dsl", "specifier": "==4.7.0", "import": "cutlass"},
    ),
    "provenance": {
        "generator": "hmz",
        "run": "kda-decode-relay",
        "selected_version": "frontier/colreg-clc-ring",
    },
}

HEAD_DIM = 128
NUM_QK_HEADS = 16
STATE_STD = 0.01
LOWER_BOUND = -5.0
RANDOM_SEED = 42


def _cfg(label, num_tokens, num_seqs, num_v_heads, lower_bound_gate):
    return {
        "label": label,
        "num_tokens": num_tokens,
        "num_seqs": num_seqs,
        "num_qk_heads": NUM_QK_HEADS,
        "num_v_heads": num_v_heads,
        "lower_bound_gate": lower_bound_gate,
        "seed": RANDOM_SEED,
    }


# The thirty packaged official rows: T=1 standard decode, T=2/4/5/6 speculative
# decode with precomputed gates, and the T=3 lower-bound-gate rows at HV=16.
CONFIGS = (
    [_cfg(f"t1_b{n}_hv32_standard", 1, n, 32, False) for n in (8, 16, 32, 64, 128)]
    + [_cfg(f"t2_b{n}_hv32_spec", 2, n, 32, False) for n in (8, 16, 32, 64, 128)]
    + [_cfg(f"t3_b{n}_hv16_lower_bound", 3, n, 16, True) for n in (1, 2, 4, 8, 16)]
    + [_cfg(f"t4_b{n}_hv32_spec", 4, n, 32, False) for n in (8, 16, 32, 64, 128)]
    + [_cfg(f"t5_b{n}_hv32_spec", 5, n, 32, False) for n in (8, 16, 32, 64, 128)]
    + [_cfg(f"t6_b{n}_hv32_spec", 6, n, 32, False) for n in (8, 16, 32, 64, 128)]
)

_CONFIG_KEYS = set(CONFIGS[0]) - {"label"}
_BY_LABEL = {config["label"]: config for config in CONFIGS}


def _config(**config: Any) -> dict[str, Any]:
    """Resolve one config, by label or by explicit axes."""
    label = config.get("label")
    base = dict(_BY_LABEL[label]) if label in _BY_LABEL else dict(CONFIGS[0])
    values = {key: value for key, value in config.items() if key != "label"}
    unknown = set(values) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"unsupported config keys: {sorted(unknown)}")
    base.update(values)
    resolved = {key: base[key] for key in _CONFIG_KEYS}
    if int(resolved["num_qk_heads"]) != NUM_QK_HEADS:
        raise ValueError(f"num_qk_heads must be {NUM_QK_HEADS}")
    if int(resolved["num_v_heads"]) % int(resolved["num_qk_heads"]):
        raise ValueError("num_v_heads must be a multiple of num_qk_heads")
    return resolved


def _assert_supported_arch() -> None:
    if not torch.cuda.is_available():
        raise SkipTest("CUDA is required for native TIRx KDA decode")
    capability = torch.cuda.get_device_capability()
    runtime_arch = f"sm_{capability[0]}{capability[1]}a"
    if runtime_arch not in KERNEL_META["runtime_cuda_archs"]:
        raise SkipTest(
            "native TIRx KDA decode requires one of "
            f"{KERNEL_META['runtime_cuda_archs']}, got {runtime_arch}"
        )


def get_kernel(*, backend_config=None, **config: Any):
    """Return the traced tirx-lite PrimFunc this config dispatches to.

    The runtime path builds and compiles through the candidate's own ``setup``,
    which selects among the four routes from the row's token and sequence counts;
    this entry point exists for registry discovery and IR inspection.
    """
    resolved = _config(**config)
    raise SkipTest(
        "native TIRx KDA decode builds its device programs inside the shape "
        f"dispatch; inspect them through prepare_bench for {resolved['num_tokens']} "
        f"token(s) x {resolved['num_seqs']} sequence(s)"
    )


# ---------------------------------------------------------------------------
# Inputs.
#
# The draw order reproduces the packaged KDA-decode benchmark rows, which follow
# flashinfer PR #4279's benchmark: uniform q/k/v, a sigmoid'd normal beta, a
# log-sigmoid precomputed gate (or a raw normal gate plus fp32 A_log/dt_bias on
# the lower-bound rows), and a normal state pool scaled by 0.01. Speculative rows
# carry cu_seqlens, per-token checkpoint indices and an all-ones acceptance
# vector, with a state pool of total_tokens + 6 slots.
# ---------------------------------------------------------------------------


def prepare_data(**config: Any) -> dict[str, Any]:
    """Build one row's contract inputs plus the preallocated outputs."""
    import torch.nn.functional as F

    resolved = _config(**config)
    device = torch.device("cuda")
    num_tokens = int(resolved["num_tokens"])
    num_seqs = int(resolved["num_seqs"])
    num_qk_heads = int(resolved["num_qk_heads"])
    num_v_heads = int(resolved["num_v_heads"])
    lower_bound_gate = bool(resolved["lower_bound_gate"])
    head_dim = HEAD_DIM
    standard_decode = num_tokens == 1
    total_tokens = num_seqs * num_tokens
    token_shape = (num_seqs, 1) if standard_decode else (1, total_tokens)
    generator = torch.Generator(device=device).manual_seed(int(resolved["seed"]))

    def rand(shape, dtype=torch.bfloat16):
        return torch.rand(shape, dtype=dtype, device=device, generator=generator)

    def randn(shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    q = rand((*token_shape, num_qk_heads, head_dim))
    k = rand((*token_shape, num_qk_heads, head_dim))
    v = rand((*token_shape, num_v_heads, head_dim))
    beta = torch.sigmoid(randn((*token_shape, num_v_heads)))
    if lower_bound_gate:
        g = randn((*token_shape, num_v_heads, head_dim))
        A_log = torch.log(rand((num_qk_heads,), torch.float32) + 1.0)
        dt_bias = randn((num_qk_heads * head_dim,), torch.float32)
        lower_bound = LOWER_BOUND
    else:
        g = F.logsigmoid(randn((*token_shape, num_v_heads, head_dim), torch.float32))
        g = g.to(torch.bfloat16)
        A_log = dt_bias = lower_bound = None
    if standard_decode:
        cu_seqlens = ssm_state_indices = num_accepted_tokens = num_spec_tokens = None
        num_state_slots = num_seqs
    else:
        cu_seqlens = torch.arange(0, total_tokens + 1, num_tokens, dtype=torch.int32, device=device)
        ssm_state_indices = torch.arange(
            1, total_tokens + 1, dtype=torch.int32, device=device
        ).reshape(num_seqs, num_tokens)
        num_accepted_tokens = torch.ones(num_seqs, dtype=torch.int32, device=device)
        num_spec_tokens = num_tokens - 1
        num_state_slots = total_tokens + 6
    initial_state = (
        randn((num_state_slots, num_v_heads, head_dim, head_dim), torch.float32) * STATE_STD
    ).to(torch.bfloat16)
    return {
        "config": resolved,
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "scale": float(head_dim**-0.5),
        "initial_state": initial_state,
        "cu_seqlens": cu_seqlens,
        "ssm_state_indices": ssm_state_indices,
        "num_spec_tokens": num_spec_tokens,
        "num_accepted_tokens": num_accepted_tokens,
        "lower_bound": lower_bound,
        "output": torch.empty_like(v),
        # Only the checkpoint slots are written; the rest must carry over.
        "final_state": initial_state.clone(),
    }


def _launch_state(case: dict[str, Any], *, backend_config=None):
    """Bind the launch through the candidate's own shape dispatch."""
    q, cu_seqlens = case["q"], case["cu_seqlens"]
    num_seqs = q.shape[0] if cu_seqlens is None else cu_seqlens.numel() - 1
    tokens = q.shape[0] * q.shape[1] // num_seqs
    return _candidate_setup(case, int(num_seqs), int(tokens), backend_config=backend_config)


# ---------------------------------------------------------------------------
# Independent oracle and correctness.
#
# The packaged task's reference: the fp32 recurrence, one sequence at a time,
# from a k-first working state. It shares no code with the kernel and checks the
# complete final-state pool as well as the output.
# ---------------------------------------------------------------------------


@torch.no_grad()
def _reference_output(case: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v, g, beta = case["q"], case["k"], case["v"], case["g"], case["beta"]
    A_log, dt_bias = case["A_log"], case["dt_bias"]
    scale = float(case["scale"])
    initial_state = case["initial_state"]
    cu_seqlens = case["cu_seqlens"]
    ssm_state_indices = case["ssm_state_indices"]
    num_accepted_tokens = case["num_accepted_tokens"]
    lower_bound = case["lower_bound"]

    num_qk_heads, head_dim = q.shape[-2], q.shape[-1]
    num_v_heads = v.shape[-2]
    group = num_v_heads // num_qk_heads
    standard = cu_seqlens is None
    if standard:
        num_seqs, num_tokens = q.shape[0], 1
    else:
        num_seqs = int(cu_seqlens.numel()) - 1
        num_tokens = int(case["num_spec_tokens"]) + 1

    def normalize(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    qf = normalize(q.float()).reshape(num_seqs, num_tokens, num_qk_heads, head_dim) * scale
    kf = normalize(k.float()).reshape(num_seqs, num_tokens, num_qk_heads, head_dim)
    vf = v.float().reshape(num_seqs, num_tokens, num_v_heads, head_dim)
    bf = beta.float().reshape(num_seqs, num_tokens, num_v_heads)
    gf = g.float().reshape(num_seqs, num_tokens, num_v_heads, head_dim)
    if A_log is not None:
        head_of_v = torch.arange(num_v_heads, device=q.device) // group
        a = A_log.float().exp()[head_of_v]
        bias = dt_bias.float().view(num_qk_heads, head_dim)[head_of_v]
        gf = float(lower_bound) * torch.sigmoid(a[:, None] * (gf + bias))
    decay = gf.exp()

    output = torch.empty_like(v, dtype=torch.float32)
    output_view = output.reshape(num_seqs, num_tokens, num_v_heads, head_dim)
    pool = initial_state.clone()
    if not standard:
        indices = ssm_state_indices.to(torch.int64).cpu()
        accepted = (
            torch.ones(num_seqs, dtype=torch.int64)
            if num_accepted_tokens is None
            else num_accepted_tokens.to(torch.int64).cpu().clamp(1, num_tokens)
        )
    for n in range(num_seqs):
        start_slot = n if standard else int(indices[n, accepted[n] - 1])
        S = pool[start_slot].float().transpose(-1, -2).clone()
        for t in range(num_tokens):
            q_t = qf[n, t].repeat_interleave(group, dim=0)
            k_t = kf[n, t].repeat_interleave(group, dim=0)
            v_t, b_t = vf[n, t], bf[n, t]
            S = S * decay[n, t][:, :, None]
            kS = torch.einsum("hk,hkv->hv", k_t, S)
            S = S + torch.einsum("hk,hv->hkv", b_t[:, None] * k_t, v_t - kS)
            output_view[n, t] = torch.einsum("hk,hkv->hv", q_t, S)
            slot = n if standard else int(indices[n, t])
            pool[slot] = S.transpose(-1, -2).to(pool.dtype)
    return output.to(v.dtype), pool


def check_correctness(outputs: dict[str, Any], **config: Any) -> None:
    """Gate the output and the complete final-state pool against the oracle."""
    case = outputs["case"]
    expected_output, expected_state = _reference_output(case)
    torch.testing.assert_close(
        outputs["output"].float(), expected_output.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        outputs["final_state"].float(), expected_state.float(), atol=1e-2, rtol=1e-2
    )


def run_test(*, backend_config=None, **config: Any) -> None:
    """Run one config through the dispatch and gate it against the oracle."""
    _assert_supported_arch()
    case = prepare_data(**config)
    run = _launch_state(case, backend_config=backend_config)
    run()
    torch.cuda.synchronize()
    check_correctness(
        {"case": case, "output": case["output"], "final_state": case["final_state"]}, **config
    )


# ---------------------------------------------------------------------------
# FlashInfer reference arm.
#
# The packaged baseline is `flashinfer.kda_decode.recurrent_kda` on its CuTe-DSL
# backend. The kernel updates its state pool in place while the contract returns
# a new pool, so the state copy and the caller-owned output buffer are prepare
# work, as PR #4279's upstream arm does; the timed span is the kernel alone.
# ---------------------------------------------------------------------------


def _recurrent_kda_builder(case: dict[str, Any]):
    from flashinfer.kda_decode import recurrent_kda

    args = (
        case["q"],
        case["k"],
        case["v"],
        case["g"],
        case["beta"],
        case["A_log"],
        case["dt_bias"],
        float(case["scale"]),
        case["initial_state"].clone(),
        case["cu_seqlens"],
        case["ssm_state_indices"],
        case["num_spec_tokens"],
        case["num_accepted_tokens"],
        case["lower_bound"],
        torch.empty_like(case["v"]),
    )

    def launch():
        (
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            scale,
            state,
            cu_seqlens,
            ssm_state_indices,
            num_spec_tokens,
            num_accepted_tokens,
            lower_bound,
            output,
        ) = args
        out, _ = recurrent_kda(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=state,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=A_log is not None,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens=num_accepted_tokens,
            output=output,
            backend="cute-dsl",
        )
        return out, state

    launch()  # JIT / extension load before timing
    return launch


# ---------------------------------------------------------------------------
# Benchmark entry points.
# ---------------------------------------------------------------------------


def prepare_bench(*, backend_config=None, **config: Any):
    """Build the row and bind its launch, so nothing compiles in the GPU stage."""
    from tirx_kernels.runner import prepared_gpu_benchmark

    case = prepare_data(**config)
    run = _launch_state(case, backend_config=backend_config)
    return prepared_gpu_benchmark(
        run_gpu, {"config": dict(config), "case": case, "run": run}, backend_config=backend_config
    )


def run_gpu(
    prepared,
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    backend_config=None,
    **kwargs: Any,
) -> dict[str, Any]:
    _assert_supported_arch()
    from tirx_kernels.runner import bench

    config = dict(prepared["config"])
    config.update(kwargs)
    rounds = config.pop("rounds", 5)
    cooldown_s = config.pop("cooldown_s", 1.0)
    case = prepared["case"]
    run = prepared["run"]
    run()
    torch.cuda.synchronize()

    return bench(
        {"tirx": run},
        references={"flashinfer_recurrent_kda": lambda: _recurrent_kda_builder(case)},
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    backend_config=None,
    **config: Any,
) -> dict[str, Any]:
    values = dict(config)
    protocol = {name: values.pop(name) for name in ("rounds", "cooldown_s") if name in values}
    prepared = prepare_bench(**values, backend_config=backend_config)
    return prepared.run_gpu(warmup=warmup, repeat=repeat, timer=timer, **protocol)


__all__ = [
    "CONFIGS",
    "KERNEL_META",
    "check_correctness",
    "get_kernel",
    "prepare_bench",
    "prepare_data",
    "run_bench",
    "run_test",
]
