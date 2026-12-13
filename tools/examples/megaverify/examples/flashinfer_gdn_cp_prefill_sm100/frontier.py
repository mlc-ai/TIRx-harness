# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400).
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer SM100 CP prefill frontiers: each case is the original's four ordered launches (T precompute, M/N
precompute, the fixup the entry selects on 148 SMs, CP prefill) over one memory."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.flashinfer.gdn_prefill import gdn_cp_prefill_sm100 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
_FIELDS = original._CONFIG_FIELDS


def _config(case):
    return original._cfg(**{k: v for k, v in case.items() if k in _FIELDS})


def _spec(case):
    return original._specialization(_config(case))


def _fixup_args(spec):
    kind = spec["FIXUP_KIND"]
    if kind == "fixup_simt_row4":
        return None
    return dict(rows=64, m_stages=2, compute_regs=120) if kind == "fixup_utcmma64" else dict(
        rows=128, m_stages=1, compute_regs=256)


def chain(module, spec, backend_config):
    """The four kernels the entry launches for ``spec``: get_kernel's, with the selected fixup."""
    fixup = _fixup_args(spec)
    return (
        module._make_t_precompute(spec, backend_config=backend_config).func,
        module._make_mn_precompute(spec, backend_config=backend_config).func,
        (module._make_fixup_simt(spec, backend_config=backend_config) if fixup is None
         else module._make_fixup_utcmma(spec, **fixup, backend_config=backend_config)).func,
        module._make_prefill(spec, backend_config=backend_config).func,
    )


def _np_dtype(name):
    return ml_dtypes.bfloat16 if name == "bfloat16" else np.dtype(name)


def chain_inputs(case):
    """The four launches' inputs over one memory, laid out as the original's ``prepare_data`` and TensorMap
    builders lay them out (deterministic NumPy data instead of torch's)."""
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    cfg = _config(case)
    spec = original._specialization(cfg)
    rng = np.random.default_rng(int(cfg.seed))
    io, st = cfg.dtype, cfg.state_dtype
    total, n, h = cfg.total_tokens, cfg.num_sequences, cfg.state_heads

    def arr(shape, dtype, values=None):
        values = np.zeros(shape) if values is None else values
        return aligned_copy(np.asarray(values).astype(_np_dtype(dtype)).reshape(shape))

    q = arr((total, cfg.q_heads, D_HEAD := 128), io, rng.standard_normal((total, cfg.q_heads, 128)))
    kraw = rng.standard_normal((total, cfg.k_heads, 128))
    k = arr((total, cfg.k_heads, 128), io, kraw / np.linalg.norm(kraw, axis=-1, keepdims=True).clip(1e-12))
    v = arr((total, cfg.v_heads, 128), io, rng.standard_normal((total, cfg.v_heads, 128)))
    gate = lambda: cfg.gate_baseline + (1 - cfg.gate_baseline) * rng.random((total, h))
    alpha = arr((total, h), "float32", gate())
    beta = arr((total, h), "float32", gate())
    pool = spec["STATE_POOL"]
    initial = arr((pool, h, 128, 128), st,
                  rng.standard_normal((pool, h, 128, 128)) * 0.02 if cfg.needs_initial_state else None)
    final = arr((pool, h, 128, 128), st)
    indices = [n + 1 - i for i in range(n)] if cfg.indexed_state else list(range(n))
    state_indices = aligned_copy(np.array(indices, np.int32))
    cu = aligned_copy(np.array([0, *np.cumsum(cfg.seq_lens)], np.dtype(cfg.cu_seqlens_dtype)))
    t = arr((spec["TOTAL_T_BLOCKS"], h, 64, 64), io)
    cp_shape = (spec["TOTAL_CP_CHUNKS"], h, 128, 128)
    transfer, local_state, fixed_state = arr(cp_shape, "float32"), arr(cp_shape, "float32"), arr(cp_shape, "float32")
    workspace = arr((n, h, 128, 128), "float32")
    descriptors = arr((n * h * spec["MAX_CP_CHUNKS"] * original.DESCRIPTOR_SLOTS * original.DESCRIPTOR_SLOT_BYTES,),
                      "int8")
    output = arr((total, h, 128), io)

    def tmap(base, dtype, dims, strides, box=None, swizzle="128B"):
        rank = len(dims)
        return TensorMap(base=base, global_shape=dims, global_strides=strides,
                         box_shape=box or (64, 64) + (1,) * (rank - 2), element_strides=(1,) * rank,
                         dtype=dtype, swizzle=swizzle, fill_mode="none").numpy()

    e = 2
    k_map = tmap(k, io, (128, total, cfg.k_heads), (e * 128 * cfg.k_heads, e * 128))
    mn_v = tmap(v, io, (128, total, cfg.v_heads), (e * 128 * cfg.v_heads, e * 128))
    mn_t = tmap(t, io, (64, 64, h, spec["TOTAL_T_BLOCKS"]), (e * 64, e * 64 * 64, e * 64 * 64 * h))
    base, ratio = min(cfg.q_heads, cfg.v_heads), h // min(cfg.q_heads, cfg.v_heads)
    if cfg.q_heads >= cfg.v_heads:
        q_map = tmap(q, io, (128, total, ratio, base), (e * 128 * cfg.q_heads, e * 128, e * 128 * ratio))
        v_map = tmap(v, io, (128, total, cfg.v_heads), (e * 128 * cfg.v_heads, e * 128))
    else:
        q_map = tmap(q, io, (128, total, cfg.q_heads), (e * 128 * cfg.q_heads, e * 128))
        v_map = tmap(v, io, (128, total, ratio, base), (e * 128 * cfg.v_heads, e * 128, e * 128 * ratio))
    t_map = tmap(t, io, (64, 64, ratio, base, spec["TOTAL_T_BLOCKS"]),
                 (e * 64, e * 64 * 64, e * 64 * 64 * ratio, e * 64 * 64 * h))
    o_map = tmap(output, io, (128, total, ratio, base), (e * 128 * h, e * 128, e * 128 * ratio))

    def flat(a):
        return a.reshape(-1)

    t_inputs = dict(k=flat(k), beta=flat(beta), t=flat(t), cu_seqlens=cu, k_map=k_map)
    mn_inputs = dict(k=flat(k), v=flat(v), t=flat(t), alpha=flat(alpha), transfer=flat(transfer),
                     local_state=flat(local_state), cu_seqlens=cu, k_map=k_map, v_map=mn_v, t_map=mn_t)
    fix_inputs = dict(transfer=flat(transfer), local_state=flat(local_state), initial_state=flat(initial),
                      initial_state_workspace=flat(workspace), fixed_state=flat(fixed_state),
                      final_state=flat(final), state_indices=state_indices, cu_seqlens=cu)
    if spec["FIXUP_KIND"] != "fixup_simt_row4":
        rows = 64 if spec["FIXUP_KIND"] == "fixup_utcmma64" else 128
        dims, strides = (128, 128, h, spec["TOTAL_CP_CHUNKS"]), (4 * 128, 4 * 128 * 128, 4 * 128 * 128 * h)
        fix_inputs["transfer_map"] = tmap(transfer, "float32", dims, strides, box=(32, 128, 1, 1),
                                          swizzle="128B_ATOM_32B")
        fix_inputs["local_state_map"] = tmap(local_state, "float32", dims, strides, box=(32, rows, 1, 1))
    scale = 1.0 / np.sqrt(128) if cfg.scale == "auto" else float(cfg.scale)
    pre_inputs = dict(q=flat(q), k=flat(k), v=flat(v), alpha=flat(alpha), t=flat(t), fixed_state=flat(fixed_state),
                      initial_state_workspace=flat(workspace), o=flat(output), cu_seqlens=cu,
                      scale=np.float32(scale), q_map=q_map, k_map=k_map, v_map=v_map, t_map=t_map, o_map=o_map,
                      descriptor_workspace=descriptors)
    return spec, [t_inputs, mn_inputs, fix_inputs, pre_inputs]


def case(label, *, seq_lens, dtype="float16", q_heads=1, k_heads=1, v_heads=1, cu="int32", state_mode="final",
         state_dtype="float32", indexed=False, cp_chunk_len=None, gate=0.99, seed=17001, **meta):
    return dict(label=label, dtype=dtype, q_heads=q_heads, k_heads=k_heads, v_heads=v_heads,
                seq_lens=tuple(seq_lens), cu_seqlens_dtype=cu, state_mode=state_mode, state_dtype=state_dtype,
                indexed_state=indexed, cp_chunk_len=cp_chunk_len, gate_baseline=gate, scale="auto", seed=seed,
                **meta)


# The original's correctness CONFIGS and its small benchmark rows, as they are.
_ORIGINAL = {c["label"]: c for c in original.CONFIGS}
_SMALL = tuple(
    {**_ORIGINAL[label]} for label in (
        "bf16_q1_k1_v1_s96_c128_tail_i64",               # SIMT rows 1, one CP chunk with a tail block
        "fp16_q4_k1_v1_s64+192_c64_initfinal_f32_i32",   # GQA, SIMT rows 4, three-chunk fixup chain, initial state
        "bf16_q1_k1_v1_s256+0_c128_final_f32_i64",       # a trailing empty sequence: invalid CTAs, no gap
        "fp16_q1_k1_v1_s2048_none_i32",                  # benchmark row: CP chunks of 6 blocks, SIMT chain of 6
        "bf16_q16_k16_v16_s128+192_indexed_bf16_i32",    # benchmark row: UTC 64, indexed state
    )
) + (
    # SIMT rows 2 (three state heads), GVA, a 12-block CP chunk (every M/N and prefill ring used 2 x stages + 1
    # times: gate 5, alpha 4, K/V/T 3) and a 1-token tail chunk seeded from the fixed state
    case("simt_rows2_gva_ring", seq_lens=(769,), dtype="bfloat16", q_heads=1, k_heads=1, v_heads=3,
         cu="int64", state_mode="initial_final", state_dtype="bfloat16", cp_chunk_len=768, seed=17201),
    # UTC 64 with an empty sequence in the middle (the UTC empty path, invalid CTAs in every kernel), GQA,
    # initial state only, chunks seeded from the fixed state; chains of 2 and 5 chunks (the 2-stage M ring)
    case("utc64_empty_gqa", seq_lens=(65, 0, 320), q_heads=12, k_heads=1, v_heads=1, state_mode="initial",
         state_dtype="float16", cp_chunk_len=64, seed=17202),
    # UTC 128 (80 parallel states), GVA, final state without an initial one: the UTC seed through n_full; chains of
    # 3 chunks and 1 (the 1-stage M ring)
    case("utc128_gva_final", seq_lens=(129, 1), dtype="bfloat16", q_heads=1, k_heads=1, v_heads=40,
         cu="int64", state_mode="final", cp_chunk_len=64, seed=17203),
)



def _upstream(case):
    """Upstream verdicts, each launch alone on the chain's inputs, the worst over the four launches.
    Racecheck asks for review of TMEM reuse after tcgen05.ld (register dependency) in M/N and prefill, on the
    original and on the erased program alike; on the original it reports the proxy races of change 4 once the rings
    wrap, and the UTC fixup's N tile (change 2) and Tensor Memory accessed after warp 0's deallocation (change 3),
    which Synccheck reports too."""
    label, spec = case["label"], _spec(case)
    utc = spec["FIXUP_KIND"] != "fixup_simt_row4"
    wraps = spec["CP_CHUNK_LEN"] >= 6 * 64
    verdicts = {"racecheck": "error" if utc or wraps else "review", "synccheck": "error" if utc else "clean",
                "racecheck-port": "review", "synccheck-port": "clean"}
    return {**case, "expected_verdicts": verdicts}


_SMALL = tuple(_upstream(c) for c in _SMALL)

# ---- controls ------------------------------------------------------------------------------------------------------
_SOURCE = (__import__("pathlib").Path(__file__).with_name("program.py")).read_text()
_F_T = "bf16_q1_k1_v1_s96_c128_tail_i64"        # T, MN and prefill of one short chunk; SIMT rows 1
_F_SIMT = "fp16_q4_k1_v1_s64+192_c64_initfinal_f32_i32"   # SIMT rows 4, a three-chunk chain, initial state
_F_RING = "simt_rows2_gva_ring"                 # 8-block MN/prefill chunks: every ring wraps; a seeded second chunk
_F_UTC = "utc64_empty_gqa"                      # UTC 64: initial state, an empty sequence, chains of 2 and 3
_F_UTC_N = "utc128_gva_final"                   # UTC 128: the seed through n_full, the final store
_F_SIMT_SEED = "fp16_q1_k1_v1_s2048_none_i32"   # SIMT seeded from the first local state, a chain of 6


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _call(start):
    """The text of the call that starts at ``start`` in program.py, through its closing parenthesis."""
    depth = 0
    for index in range(start, len(_SOURCE)):
        depth += {"(": 1, ")": -1}.get(_SOURCE[index], 0)
        if depth == 0 and _SOURCE[index] == ")":
            return _SOURCE[start : index + 1]
    raise ValueError(start)


def _calls(prefix):
    out, at = [], _SOURCE.find(prefix)
    while at >= 0:
        out.append(_call(at))
        at = _SOURCE.find(prefix, at + 1)
    return out


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ',
                    count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive, commit or arming gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ',
                    count=None)


def _take_no_fence(link, frontiers, index=0):
    """One take of a TMEM link without its tcgen05.fence::after_thread_sync."""
    call = _calls(f'mk.take(links["{link}"], ')[index]
    return without_after_fence(_PROGRAM, call, {f: "warning" for f in frontiers}, count=None)


def _before(link, line, frontiers, site=None):
    """``line`` removed where it stands before a give of ``link``: every such site, or the ``site``-th."""
    import re

    sites = list(dict.fromkeys(re.findall(
        r"\n( *)" + re.escape(line) + r"\n((?: *txl\.ptx\.tcgen05\.fence__before_thread_sync\(\)\n)?)"
        r"( *)mk\.give\(links\[\"" + link + r"\"\]", _SOURCE)))
    if site is None and len(sites) != 1:
        raise ValueError(f"{link}: {len(sites)} distinct sites")
    indent, between, give_indent = sites[site or 0]
    old = f"\n{indent}{line}\n{between}{give_indent}mk.give(links[\"{link}\"]"
    return _without(old, frontiers, new=f"\n{between}{give_indent}mk.give(links[\"{link}\"]", count=None)


_FENCE = "txl.ptx.tcgen05.fence__before_thread_sync()"
_WAIT_LD = "txl.ptx.tcgen05.wait__ld.sync.aligned()"
_PROXY = "txl.ptx.fence.proxy.async_.shared__cta()"

_FAULTS = {
    # ---- the repairs undone (records/flashinfer_gdn_cp_prefill_sm100/plan.md) ----
    # 1. TMEM fences and load waits
    "utc_ready_no_fence": warned(_before("ready_full", _FENCE, (_F_UTC,)), 'W-tcgen'),
    "mn_m_init_no_fence": warned(_before("m_init_full", _FENCE, (_F_T,)), 'W-tcgen'),
    "mn_m_input_no_fence": warned(_before("m_input_full", _FENCE, (_F_RING,)), 'W-tcgen'),
    "mn_y_ready_no_wait_ld": _before("y_ready_full", _WAIT_LD, (_F_T,)),
    "pre_cg1_empty_no_fence": warned(_before("cg1_empty", _FENCE, (_F_T,)), 'W-tcgen'),
    "pre_cg1_empty_no_wait_ld": _before("cg1_empty", _WAIT_LD, (_F_T,)),
    "utc_done_take_no_fence": _take_no_fence("done_full", (_F_UTC,)),
    "utc_ready_take_no_fence": _take_no_fence("ready_full", (_F_UTC,)),
    "mn_x_acc_take_no_fence": _take_no_fence("x_acc_full", (_F_T,)),
    "mn_y_ready_take_no_fence": _take_no_fence("y_ready_full", (_F_T,)),
    "pre_cg1_take_no_fence": _take_no_fence("cg1_full", (_F_T,)),
    "pre_state_input_take_no_fence": _take_no_fence("state_input_full", (_F_T,)),
    # 2. the UTC N tile
    "utc_n_no_warp_sync": _without("                            txl.cuda.warp_sync()\n"
                                   "                            txl.ptx.fence.proxy.async_.shared__cta()\n",
                                   (_F_UTC_N,), new="                            txl.ptx.fence.proxy.async_.shared__cta()\n",
                                   count=2),
    "utc_n_no_proxy_fence": _without("                            txl.cuda.warp_sync()\n"
                                     "                            txl.ptx.fence.proxy.async_.shared__cta()\n",
                                     (_F_UTC_N,), new="                            txl.cuda.warp_sync()\n", count=2),
    # 3. deallocation
    "utc_dealloc_no_join": _without("                    txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                    "                    txl.cuda.warpgroup_sync(_FIXUP_TMEM_DEALLOC_BARRIER)\n",
                                    (_F_UTC,)),
    "utc_dealloc_no_fence": warned(_without("                    txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                     "                    txl.cuda.warpgroup_sync(_FIXUP_TMEM_DEALLOC_BARRIER)\n",
                                     (_F_UTC,), new="                    txl.cuda.warpgroup_sync(_FIXUP_TMEM_DEALLOC_BARRIER)\n"), 'W-tcgen'),
    "mn_store_no_wait_ld": _without("                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                    "                        txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                    "                        mk.take(links[\"done_", (_F_T,),
                                    new="                        txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                        "                        mk.take(links[\"done_", count=2),
    "mn_store_no_fence": warned(_without("                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                  "                        txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                  "                        mk.take(links[\"done_", (_F_T,),
                                  new="                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                      "                        mk.take(links[\"done_", count=2), 'W-tcgen'),
    "pre_drain_no_wait_ld": _before("kv_empty", _WAIT_LD, (_F_T,)),
    # 4. proxy fences
    "mn_v_no_proxy_fence": _without("                            txl.ptx.fence.proxy.async_.shared__cta()\n"
                                    "                            with txl.if_(lane == 0), txl.then_():\n"
                                    "                                mk.give(links[\"v_empty\"]", (_F_RING,),
                                    new="                            with txl.if_(lane == 0), txl.then_():\n"
                                        "                                mk.give(links[\"v_empty\"]"),
    "pre_v_no_proxy_fence": _without("                        txl.ptx.fence.proxy.async_.shared__cta()\n"
                                     "                        with txl.if_(lane == 0), txl.then_():\n"
                                     "                            mk.give(links[\"v_empty\"]", (_F_RING,),
                                     new="                        with txl.if_(lane == 0), txl.then_():\n"
                                         "                            mk.give(links[\"v_empty\"]"),
    # ---- the original's own synchronization removed ----
    "t_no_staging_sync": _without("                        _t_stmatrix_x4(s_inv, warp * 16, n_group * 16, lane, packed_kk)\n"
                                  "                    txl.cuda.cta_sync()\n", (_F_T,),
                                  new="                        _t_stmatrix_x4(s_inv, warp * 16, n_group * 16, lane, packed_kk)\n"),
    "simt_no_seed_sync": _without("                            txl.ptx.st.global_.f32(fixed_state.ptr_to([first_index]), first_value)\n"
                                  "                    txl.cuda.cta_sync()\n", (_F_SIMT_SEED,),
                                  new="                            txl.ptx.st.global_.f32(fixed_state.ptr_to([first_index]), first_value)\n"),
    "simt_no_read_sync": _without("                                    accum[local_row], shared_value[0], m_values[inner], accum[local_row]\n"
                                  "                                )\n                        txl.cuda.cta_sync()\n", (_F_SIMT,),
                                  new="                                    accum[local_row], shared_value[0], m_values[inner], accum[local_row]\n"
                                      "                                )\n"),
    "utc_no_store_wait": _without("                            txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                  "                            # Repair: the stores completed", (_F_UTC,),
                                  new="                            # Repair: the stores completed"),
    "mn_no_dealloc_sync": _without("                    txl.cuda.warpgroup_sync(MN_OPT_TMEM_DEALLOC_BARRIER)\n", (_F_T,)),
    "pre_no_ainv_publish_fence": _without("                    txl.ptx.fence.proxy.async_.shared__cta()\n"
                                          "                    txl.ptx.bar.sync(txl.uint32(PREFILL_OPT_T_STORE_BARRIER)", (_F_T,),
                                          new="                    txl.ptx.bar.sync(txl.uint32(PREFILL_OPT_T_STORE_BARRIER)"),
    "pre_no_cg0_wait_ld": _before("cg0_empty", _WAIT_LD, (_F_T,)),
    "pre_no_dealloc_sync": _without("            txl.cuda.warpgroup_sync(PREFILL_OPT_TMEM_DEALLOC_BARRIER)\n", (_F_T,)),
    "pre_no_descriptor_release": _without("                txl.cuda.warp_sync()\n"
                                          "                txl.ptx.fence.proxy.tensormap__generic.release.gpu()\n\n"
                                          "            q_head", (_F_T,),
                                          new="                txl.cuda.warp_sync()\n\n            q_head"),
    "pre_no_k_descriptor_acquire": _without("txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor_k)", (_F_T,),
                                            new="pass"),
    "pre_no_store_read_wait": _without("                        txl.ptx.cp.async_.bulk.commit_group()\n"
                                       "                        txl.ptx.cp.async_.bulk.wait_group.read(0)\n", (_F_RING,),
                                       new="                        txl.ptx.cp.async_.bulk.commit_group()\n"),
    # ---- the declared memory ----
    # S2: the SIMT fixup zeroes the gap slots after a sequence's chunks (a trailing empty sequence leaves one); its
    # rows declared without them.
    "simt_gap_undeclared": _without("                    W(states[chunk_start : gap_end, state_head, rows[0] : rows[1], :]),\n",
                                    ("bf16_q1_k1_v1_s256+0_c128_final_f32_i64",),
                                    new="                    W(states[chunk_start : chunk_start + num_chunks, state_head, rows[0] : rows[1], :]),\n"),
    # S3: a prefill box at the end of a CP chunk (a tail block) declares one row short.
    "prefill_box_short": _without("return rows[lo : txl.min(token + T_BLOCK, chunk_end), head, :]", (_F_T,),
                                  new="return rows[lo : txl.min(token + T_BLOCK, chunk_end - 1), head, :]"),
}


def _helper_without(name, line, frontiers, occurrence=0):
    """A wait or fence of the original's helper ``name`` (imported by program.py) removed: the mutant program
    defines its own copy of the helper without the ``occurrence``-th ``line``, shadowing the import."""
    import inspect

    lines = inspect.getsource(getattr(original, name)).splitlines(keepends=True)
    sites = [i for i, text in enumerate(lines) if text.strip() == line]
    del lines[sites[occurrence]]
    copy = (f"import {original.__name__} as _original\n"
            "globals().update({k: v for k, v in vars(_original).items() if k not in globals()})\n\n\n"
            + "".join(lines) + "\n\n")
    return _without("\nMK_FACTORIES = (", frontiers, new="\n" + copy + "MK_FACTORIES = (")


_WAIT_ST = "txl.ptx.tcgen05.wait__st.sync.aligned()"
_FAULTS.update({
    # ---- the original's own synchronization inside its helpers ----
    "mn_scale_no_store_wait": _helper_without("_mn_opt_scale_matrix", _WAIT_ST, (_F_T,)),
    "mn_materialize_no_load_wait": _helper_without("_mn_opt_materialize_x", _WAIT_LD, (_F_T,)),
    "mn_materialize_no_proxy_fence": _helper_without("_mn_opt_materialize_x", _PROXY, (_F_T,)),
})

# The links: one take per (kernel, mechanism) and one give per mechanism (records/flashinfer_gdn_cp_prefill_sm100/plan.md, Frontiers). M/N and prefill share
# the names of their K, V and T rings (both kernels' sites go together). Takes: T's TMA-filled K tile (`k_ready`)
# and thread-filled beta (`beta_ready`); UTC's TMA-filled M stage (`m_full`), M stage a commit frees (`m_empty`), N
# tile threads free (`n_empty`), TMEM threads hand to the MMA (`ready_full`) and a commit fills (`done_full`); M/N's
# and prefill's TMA-filled K stage (`k_full`), K stage commits free (`k_empty`), V stage threads free (`v_empty`);
# M/N's thread-filled alpha (`alpha_full`), TMEM a commit fills (`x_acc_full`) and threads hand back
# (`m_input_full`); prefill's thread-filled gate (`gate_full`), TMEM a commit fills (`cg1_full`), threads hand back
# (`state_input_full`), the one-way signal (`nv`). Gives: the TMA arming and payload (`k_full`), commits (`k_empty`),
# thread arrivals (`v_empty`).
for _link, _where in (
        ("k_ready", (_F_T,)), ("beta_ready", (_F_T,)),
        ("m_full", (_F_UTC,)), ("m_empty", (_F_UTC, _F_UTC_N)), ("n_empty", (_F_UTC,)), ("ready_full", (_F_UTC,)),
        ("done_full", (_F_UTC,)),
        ("k_full", (_F_RING,)), ("k_empty", (_F_RING,)), ("v_empty", (_F_RING,)), ("alpha_full", (_F_RING,)),
        ("x_acc_full", (_F_T,)), ("m_input_full", (_F_RING,)),
        ("gate_full", (_F_RING,)), ("cg1_full", (_F_T,)), ("state_input_full", (_F_T,)), ("nv", (_F_T,))):
    _FAULTS["no_take_" + _link] = _no_take(_link, _where)
for _link in ("k_full", "k_empty", "v_empty"):
    _FAULTS["no_give_" + _link] = _no_give(_link, (_F_RING,))


class FlashinferGdnCpPrefillSm100(Example):
    original, program = original, program
    backend = _BACKEND
    small = _SMALL
    # The benchmark rows' per-CTA work on fewer CTAs (each CTA does one item; its work is its CP chunk's blocks or
    # its fixup chain).
    large = (
        # bf16_q1_k1_v4_s9999+65530 (initial and final bf16 state): its 2048-token CP chunks (32 blocks per M/N and
        # prefill CTA) on two 2048-token sequences; SIMT rows 4 as the benchmark
        case("large_cp2048_rows4", seq_lens=(2048, 2048), dtype="bfloat16", q_heads=1, k_heads=1, v_heads=4,
             state_mode="initial_final", state_dtype="bfloat16", cp_chunk_len=2048, seed=17301),
        # the same row's longest fixup chain: 32 CP chunks of one sequence, SIMT rows 4 (64-token chunks)
        case("large_chain32_rows4", seq_lens=(64, 2048), dtype="bfloat16", q_heads=1, k_heads=1, v_heads=4,
             state_mode="initial_final", state_dtype="bfloat16", cp_chunk_len=64, seed=17302),
        # bf16_q2_k2_v8_s2048x4 (final f32 state, UTC 64): its 512-token CP chunks and its 4-chunk UTC chain on two
        # of its four sequences
        case("large_utc64_cp512", seq_lens=(2048, 2048), dtype="bfloat16", q_heads=2, k_heads=2, v_heads=8,
             state_mode="final", cp_chunk_len=512, seed=17303),
    )
    # The benchmark rows at their real shape, one per fixup kernel: SIMT bf16_q1_k1_v4_s9999+65530 (the largest
    # grid, 32-block CP chunks, a 32-chunk chain; est. 420 s: large_cp2048_rows4 x 18), UTC 64
    # fp16_q16_k16_v16_s4096+4096 (16 state heads, 16-block chunks; est. 100 s), UTC 128 fp16_q16_k16_v64_s192+64
    # (64 state heads; est. 25 s).
    pressure = tuple({**c, "label": "pressure_" + c["label"], "upstream_not_run": True} for c in original.BENCH_CONFIGS
                     if c["label"] in ("bf16_q1_k1_v4_s9999+65530_initfinal_bf16_i32",
                                       "fp16_q16_k16_v16_s4096+4096_init_f16_i64",
                                       "fp16_q16_k16_v64_s192+64_initfinal_f16_i64"))
    # The benchmark's first row (one head, no state) along the sequence length.
    cost = tuple({**_ORIGINAL["fp16_q1_k1_v1_s2048_none_i32"], "label": f"cost_s{length}", "seq_lens": (length,),
                  "series": "seqlen", "size": length} for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS no frontier or benchmark row takes (example.covering): none, all three are frontiers.
    gpu_only = covering(original.CONFIGS, covered=small + large + pressure + bench,
                        view=lambda c: {k: v for k, v in c.items() if k in _FIELDS and k != "seed"})
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_gdn_cp_prefill_sm100/plan.md changes 1-4).
    defects = (
        Defect("TMEM handed over without tcgen05.fence::after_thread_sync after the waits that observe a commit or a "
               "peer's tcgen05.ld/st", kind="tcgen05", ptx="9.7.18.6.4.2", control="utc_done_take_no_fence"),
        Defect("TMEM released by thread arrives without tcgen05.fence::before_thread_sync", kind="tcgen05",
               ptx="9.7.18.6.4.4", control="mn_m_init_no_fence"),
        Defect("TMEM loads released or reused without tcgen05.wait::ld (M/N inputs, prefill CG1 accumulator and Q*S)",
               kind="async", ptx="9.7.18.6.4.4", control="pre_cg1_empty_no_wait_ld"),
        Defect("UTC fixup N tile released by lane 0 before the warp's other lanes' reads are ordered, with no proxy "
               "fence before the TMA rewrite", kind="sync", ptx="9.7.14.2 / 9.7.9.26.2", control="utc_n_no_warp_sync"),
        Defect("UTC fixup warp 0 deallocates Tensor Memory while the other compute warps may still load it",
               kind="lifetime", ptx="9.7.18.5", control="utc_dealloc_no_join"),
        Defect("M/N and prefill deallocate Tensor Memory after tcgen05.ld without tcgen05.wait::ld",
               kind="async", ptx="9.7.18.5 / 9.7.18.6.4.4", control="mn_store_no_wait_ld"),
        Defect("shared tiles reused across proxies without fence.proxy.async: V stages rewritten by TMA after "
               "ldmatrix reads", kind="proxy", ptx="9.7.9.26.2", control="pre_v_no_proxy_fence", upstream="racecheck"),
    )

    def get_kernel(self, module, case):
        return chain(module, _spec(case), self.backend)

    def checker_inputs(self, case):
        return chain_inputs(case)[1]





EXAMPLE = FlashinferGdnCpPrefillSm100()
