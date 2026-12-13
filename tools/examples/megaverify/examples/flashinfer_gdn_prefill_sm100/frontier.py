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
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400)
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's twelve-warp SM100 GDN prefill."""

from __future__ import annotations

import numpy as np

from examples.support import aligned_copy

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from . import program
from tirx_kernels.ported.flashinfer.gdn_prefill import gdn_prefill_sm100 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {
    "label",
    "series",
    "size",
    "expected_verdicts",
    "upstream_not_run",
}


def case(label, *, hq=1, hv=1, lengths=(65,), num_sms=1, seed=287):
    return {
        "label": label,
        "hq": int(hq),
        "hv": int(hv),
        "lengths": tuple(int(length) for length in lengths),
        "num_sms": int(num_sms),
        "seed": int(seed),
    }


# Head pairs are the original entry's own (HEAD_PAIRS), one per GQA ratio: 1 (16, 16), 4 (2, 8), 3 (16, 48);
# sequences are non-empty, as the entry requires. The persistent grid is min(sequences x HV, num_sms).
_BASE_CASES = (
    # rank 3, 16 two-chunk items on one CTA (a 1-token tail chunk each; items start at alternate ring stages)
    case("rank3_tail65", hq=16, hv=16),
    # rank 4, ratio 4: one-token sequences (one chunk and its pad), one item a CTA
    case("rank4_ratio4_tail", hq=2, hv=8, lengths=(1,), num_sms=4),
    # rank 4, ratio 3: 96 items on two CTAs
    case("rank4_ratio3_persistent", hq=16, hv=48, lengths=(1, 65), num_sms=2),
    # one CTA, 16 items of 8 chunks (385 tokens): every ring wraps many times (S1)
    case("all_rings_wrap", hq=16, hv=16, lengths=(385,)),
    # rank 4, ratio 4: four items a CTA on two CTAs
    case("rank4_two_cta_persistent", hq=2, hv=8, lengths=(65,), num_sms=2),
)


# The benchmark's heaviest per-CTA work (hq32_hv32_s8192x8 on 148 CTAs: two items of 128 chunks a CTA) on 8 CTAs.
_LARGE_CASES = (
    case("large_hq16_hv16_s8192_8cta", hq=16, hv=16, lengths=(8192,), num_sms=8, seed=911),
)
# The heaviest benchmark row at its real shape: 256 items of 128 chunks on 148 CTAs.
_PRESSURE_CASES = (
    case("pressure_hq32_hv32_s8192x8", hq=32, hv=32, lengths=(8192,) * 8, num_sms=148, seed=911),
)


def _upstream(config):
    # Racecheck on the original: the generic overwrite of the paired Ainv/QK tiles after the MMAs read them, with
    # no async-to-generic proxy fence, once the rings wrap (repaired in the port). Elsewhere it cannot decide the
    # TMEM reuse after tcgen05.ld and asks for review, on the original and on the erased port alike.
    racecheck = "error" if config["label"] in ("all_rings_wrap",) else "review"
    return {"racecheck": racecheck, "racecheck-port": "review"}


_CHECKER_CASES = tuple({**config, "expected_verdicts": _upstream(config)} for config in _BASE_CASES)
# Not run upstream: the large and pressure frontiers (upstream Synccheck stopped at its 10^6 events on the earlier
# 148-CTA large frontier).
_LARGE_CASES = tuple({**config, "upstream_not_run": True} for config in _LARGE_CASES)
_PRESSURE_CASES = tuple({**config, "upstream_not_run": True} for config in _PRESSURE_CASES)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(
        f"cost_chunks_{chunks}",
        series="chunks",
        size=chunks,
        lengths=(1 if chunks == 2 else chunks * 64 - 127,),
    )
    for chunks in (8, 32, 128)
) + tuple(
    _cost(
        f"cost_grid_{ctas}",
        series="grid",
        size=ctas,
        lengths=(65,) * ctas,
        num_sms=ctas,
    )
    for ctas in (4, 16, 64)
)

# The original has no benchmark matrix; its largest configurations are timed.
_GPU_BENCH_CASES = tuple(
    config for config in original.CONFIGS
    if config["label"] in ("hq32_hv32_s1024x8", "hq32_hv32_s2048x4", "hq32_hv32_s8192x8")
)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: {"verdict": "error"} for f in frontiers}, count)


def _lambda(call):
    """``call`` (``mk.take(`` or ``mk.give(`` and what follows) turned into a call that does nothing."""
    return call.replace("mk.take(", "(lambda *_, **__: None)(", 1).replace("mk.give(", "(lambda *_, **__: None)(", 1)


def _no_call(call, frontiers, count=1):
    return _without(call, frontiers, new=_lambda(call), count=count)


_F1, _F2, _F3, _F4 = "all_rings_wrap", "rank3_tail65", "rank4_ratio4_tail", "rank4_two_cta_persistent"
_TMA_EMPTY = 'mk.take(boundaries[name,"empty"],'
_FAULTS = {
    # ---- the repairs (records/flashinfer_gdn_prefill_sm100/plan.md): the original's code at one site per (situation, mechanism) ----
    "no_v_proxy_fence": _without(
        "                                load_v_frag(vw, s_v[st_v.stage])\n"
        "                                # Repair: the next TMA load of this V stage writes it through the async proxy; each\n"
        "                                # reading lane orders its generic reads before that (PTX 9.7.9.26.2, 8.9.5).\n"
        "                                txl.ptx[FENCE_ASYNC]()\n",
        (_F1,), new="                                load_v_frag(vw, s_v[st_v.stage])\n"),
    "no_cg0_wait_ld": _without(
        "                            # Finish each true reader before its original empty publication.\n"
        "                            txl.ptx[WAIT_LD]()\n", (_F2,)),
    # CG1 hands the KS accumulator back (cg1 empty) with its loads pending (tcgen05.wait::ld).
    "no_vks_wait_ld": _without(
        "                                cg1_acc_ld(fr, TM_CG1)\n"
        "                                txl.ptx[WAIT_LD]()\n"
        "                                for h in range(2):\n",
        (_F1,), new="                                cg1_acc_ld(fr, TM_CG1)\n"
                    "                                for h in range(2):\n"),
    # ... without tcgen05.fence::before_thread_sync before the arrive.
    "no_vks_release_fence": warned(_without(
        "                                txl.ptx.tcgen05.fence__before_thread_sync()\n"
        '                                mk.give(boundaries["cg1", "empty"], st_cg1c.stage+1*(st_cg1c.phase), '
        'at=(st_cg1c.stage, st_cg1c.phase), owns=cg_fragment(TM_CG1,64), completion="thread")  # release KS\n',
        (_F1,), new='                                mk.give(boundaries["cg1", "empty"], st_cg1c.stage+1*(st_cg1c.phase), '
                    'at=(st_cg1c.stage, st_cg1c.phase), owns=cg_fragment(TM_CG1,64), completion="thread")  # release KS\n'), 'W-tcgen'),
    # CG1 loads KS after the commit's wait without tcgen05.fence::after_thread_sync.
    "cg1_take_no_fence": without_after_fence(_PROGRAM, 'mk.take(boundaries["cg1", "full"], st_cg1c.stage+1*(st_cg1c.phase), at=(st_cg1c.stage, st_cg1c.phase), owns=cg_fragment(TM_CG1,64))', {f: "warning" for f in (_F1,)}),
    # ---- the original's own synchronization: one per (situation, mechanism) ----
    # S1 takes: the TMA warp refills a K stage (commit-freed) or a V stage (thread-freed) without its empty wait (the
    # three arrays share one load body); the MMA reads a TMA-filled K stage, CG1 a gate stage the aux warp's threads
    # fill, CG1 the KS accumulator a commit fills, the MMA the state input CG1 stores, the MMA the NV the one-way
    # signal publishes.
    "no_take_k_empty": _without(_TMA_EMPTY, (_F1,),
                                new='(mk.take if name != "k" else (lambda *_, **__: None))(boundaries[name,"empty"],'),
    "no_take_v_empty": _without(_TMA_EMPTY, (_F1,),
                                new='(mk.take if name != "v" else (lambda *_, **__: None))(boundaries[name,"empty"],'),
    "no_take_k_full": _no_call('mk.take(boundaries["k", "full"], st_k1.stage', (_F1,)),
    "no_take_gate_full": _no_call('mk.take(boundaries["gate", "full"], st_g1.stage', (_F1,)),
    "no_take_cg1_full": _no_call('mk.take(boundaries["cg1", "full"], ', (_F1,), count=None),
    "no_take_sinp_full": _no_call('mk.take(boundaries["sinp", "full"], ', (_F1,)),
    "no_take_nv": _no_call("mk.take(b_nv, ", (_F1,)),
    # S1 gives: the TMA arming (arrive.expect_tx), a commit, thread arrivals, the cp.async arrive.
    "no_give_tma_arm": _no_call('mk.give(boundaries[name,"full"],st.stage+pipe.stages*(st.phase^1),'
                                'at=(st.stage,st.phase^1),owns=(),', (_F1,)),
    "no_give_k_empty": _no_call('mk.give(boundaries["k", "empty"], ', (_F1,), count=None),  # both readers' commits
    "no_give_v_empty": _no_call('mk.give(boundaries["v", "empty"], ', (_F1,)),
    "no_give_beta_full": _no_call('mk.give(\n                        boundaries["beta", "full"],', (_F1,)),
    # S1: the output staging stage released before the bulk store read it (cp.async.bulk.wait_group.read).
    "no_output_read_wait": _without("                        txl.ptx[BULK_WAIT](0)\n"
                                    "                        mk.give(launcher,off,owns=descriptor)\n", (_F1,),
                                    new="                        mk.give(launcher,off,owns=descriptor)\n"),
    # S1: CG0's hierarchical inverse without the named barrier after the 8x8 diagonal blocks.
    "no_inverse_barrier": _without("                        bar_inv()\n"
                                   "                        inverse_8_to_16(s_ainv[a2[0]], lw * 16)\n", (_F1,),
                                   new="                        inverse_8_to_16(s_ainv[a2[0]], lw * 16)\n"),
    # S4/S5: the per-sequence descriptors (rank 3 and rank 4) without their tensormap release or acquire.
    "no_descriptor_release": _without(
        "                        txl.ptx[TMAP_REL]()\n"
        "                    with mk.task(\"publish_updated_descriptors\", work[0]):\n",
        (_F2,), new="                    with mk.task(\"publish_updated_descriptors\", work[0]):\n"),
    "no_descriptor_acquire": _without(
        "                                txl.ptx[TMAP_ACQ](dsc)  # size operand is the ISA's literal 128\n",
        (_F2, _F4), new="                                pass\n"),
    # S2/S3: a sequence's last (partial) output chunk declares one row short.
    "output_tail_short": _without("output = W(o_payload[txl.min(off,hi):txl.min(off+CHUNK,hi),head,:])", (_F2, _F3),
                                  new="output = W(o_payload[txl.min(off,hi):txl.min(off+CHUNK,hi-1),head,:])"),
}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


class FlashinferGdnPrefillSm100(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = _CHECKER_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    # The original's CONFIGS (head pair x sequence lengths) that, with the frontiers and the benchmark rows, take
    # every head pair and every sequence-length case (example.covering; the seed is not a parameter).
    gpu_only = covering(original.CONFIGS, covered=_CHECKER_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                        view=lambda c: {"heads": (c["hq"], c["hv"]), "seq_lens": tuple(c.get("seq_lens", c.get("lengths")))})
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_gdn_prefill_sm100/plan.md).
    defects = (
        Defect('V stage reused by TMA after ldmatrix reads, no proxy fence', kind='proxy', ptx='9.7.9.26.2', control='no_v_proxy_fence'),
        Defect('CG1 TMEM inputs released/reused without tcgen05.wait::ld', kind='async', ptx='9.7.17.6.4.5', control='no_vks_wait_ld'),
    )

    def get_kernel(self, module, config):
        """``module``'s kernel of a frontier (the controls' mutants)."""
        values = _config(config)
        return module.make_kernel(values["hq"], values["hv"], backend_config=_OFFLINE_BACKEND).func

    def kernel(self, config):
        values = _config(config)
        hq = values["hq"]
        hv = values["hv"]
        analysis_grid = None
        if "series" in config:
            analysis_grid = min(len(values["lengths"]) * hv, values["num_sms"])
        return program.make_kernel(
            hq,
            hv,
            _analysis_grid=analysis_grid,
            backend_config=_OFFLINE_BACKEND,
        ).func

    def checker_inputs(self, config):
        c = _config(config)
        hq = int(c["hq"])
        hv = int(c["hv"])
        lengths = tuple(int(length) for length in c["lengths"])
        num_sms = int(c["num_sms"])
        total = sum(lengths)
        nseq = len(lengths)
        rng = np.random.default_rng(int(c["seed"]))

        def aligned(values):
            return aligned_copy(np.asarray(values))

        q = aligned((rng.standard_normal((total, hq, 128)) * 0.125).astype(np.float16))
        k = aligned((rng.standard_normal((total, hq, 128)) * 0.03125).astype(np.float16))
        v = aligned((rng.standard_normal((total, hv, 128)) * 0.125).astype(np.float16))
        output = aligned(np.full(v.shape, np.nan, np.float16))
        state = aligned(
            (rng.standard_normal((nseq, hv, 128, 128)) * 0.0625).astype(np.float32)
        )

        def tensor_map(base, dims, strides):
            rank = len(dims)
            from tirx_harness.numsim.cases import TensorMap  # checker inputs only
            return TensorMap(
                base=base,
                dtype="float16",
                global_shape=dims,
                global_strides=strides,
                box_shape=(64, 64) + (1,) * (rank - 2),
                element_strides=(1,) * rank,
                swizzle="128B",
                fill_mode="none",
            ).numpy()

        qk_dims = (128, total, hq)
        qk_strides = (2 * 128 * hq, 2 * 128)
        if hq == hv:
            vo_dims = (128, total, hv)
            vo_strides = (2 * 128 * hv, 2 * 128)
        else:
            subheads = hv // hq
            vo_dims = (128, total, subheads, hq)
            vo_strides = (2 * 128 * hv, 2 * 128, 2 * 128 * subheads)

        return {
            "q": q.reshape(-1),
            "k": k.reshape(-1),
            "v": v.reshape(-1),
            "gate": aligned(np.full((total, hv), 0.97, np.float32)).reshape(-1),
            "beta": aligned(np.full((total, hv), 0.55, np.float32)).reshape(-1),
            "o": output.reshape(-1),
            "cu_seqlens": aligned(np.array([0, *np.cumsum(lengths)], np.int32)),
            "initial_state": state.reshape(-1),
            "final_state": aligned(np.full_like(state, np.nan)).reshape(-1),
            "q_map": tensor_map(q, qk_dims, qk_strides),
            "k_map": tensor_map(k, qk_dims, qk_strides),
            "v_map": tensor_map(v, vo_dims, vo_strides),
            "o_map": tensor_map(output, vo_dims, vo_strides),
            "desc_ws": aligned(np.zeros(num_sms * 512, np.int8)),
            "total_tokens": np.int64(total),
            "num_sequences": np.int32(nseq),
            "num_sms": np.int32(num_sms),
            "scale": np.float32(128**-0.5),
        }




EXAMPLE = FlashinferGdnPrefillSm100()
