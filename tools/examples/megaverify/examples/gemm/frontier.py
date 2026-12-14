# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""GEMM validation matrices: CLC reuse and the 148-CTA launch."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import META, Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from . import program
from tirx_kernels.gemm import fp16_bf16_gemm as original


def case(label, dtype, m, n, k, *, num_sm=None, **meta):
    result = {"label": label, "dtype": dtype, "M": m, "N": n, "K": k, **meta}
    if num_sm is not None:
        result["num_sm"] = num_sm
    return result


# Marker erasure is intentionally not equal to the upstream source: the
# inherited, previously accepted plan repairs cluster-scope CLC/TMEM ordering.
# Codegen comparison must account for only those approved synchronization rows.

# The configuration follows N (GEMM_CONFIGS): 1024 overlaps the epilogue (cta_n 64, 5 stages, 2 staging tiles),
# 2048 overlaps it with cta_n 256 and 4 staging tiles, any other N does not (two consumer warpgroups, 8 staging
# tiles). On two SMs one cluster is resident and claims every queued tile through CLC.
_SMALL_CASES = (
    # 16 tiles of 6 K blocks on one cluster.
    case("overlap_clc_sms2", "fp16", 256, 1024, 768, num_sm=2),
    # 16 tiles of 5 K blocks on one cluster.
    case("no_overlap_clc_sms2", "bf16", 512, 4096, 320, num_sm=2),
    # 8 tiles of 5 K blocks on one cluster: the 2048 configuration.
    case("overlap_n2048_sms2", "fp16", 256, 2048, 320, num_sm=2),
    # Partial M, N and K tiles (520 = 512 + 8 rows, 1000 = 3 x 256 + 232 columns, K 328 = 5 x 64 + 8).
    case("tail_no_overlap_sms2", "bf16", 520, 1000, 328, num_sm=2),
    # Partial M and K tiles in the overlapped epilogue (200 rows of 256, K 704 = 5 x 128 + 64). K is a multiple of 64:
    # the 1024 configuration's 3D tensor maps (cta_k 128) span K // 64 blocks of 64 (the original's _cfg_valid).
    case("tail_overlap_sms2", "fp16", 200, 1024, 704, num_sm=2),
    # ceil(M/512)*ceil(N/256)*2 = 148 launched CTAs, all resident: 74 initial cluster coordinates.
    case("grid148_sms148", "fp16", 1024, 9472, 320, num_sm=148),
)
# The 4096^3 benchmark's K depth (64 K blocks) on one cluster, 16 tiles (the benchmark gives a cluster 2).
_LARGE_CASES = (case("no_overlap_n4096_k4096_sms2", "bf16", 512, 4096, 4096, num_sm=2),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _gpu_case(config):
    return case(
        config["label"], config["dtype"], config["M"], config["N"], config["K"]
    )


_GPU_BENCH_CASES = (
    case("fp16_1024x1024x1024", "fp16", 1024, 1024, 1024),
    case("bf16_1024x1024x1024", "bf16", 1024, 1024, 1024),
    case("fp16_4096x4096x4096", "fp16", 4096, 4096, 4096),
    case("bf16_4096x4096x4096", "bf16", 4096, 4096, 4096),
    case("fp16_1024x9472x320_grid148", "fp16", 1024, 9472, 320),
)
# The timed benchmark at its real shape: 4096^3 (no overlap, 128 tiles on 74 clusters), 1024^3 (overlap).
_PRESSURE_CASES = (case("pressure_bf16_4096x4096x4096", "bf16", 4096, 4096, 4096, num_sm=148),
                   case("pressure_fp16_1024x1024x1024", "fp16", 1024, 1024, 1024))

# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value of every
# parameter and every pair of dtype and N (N selects the configuration) (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=("dtype", "N"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: v for k, v in c.items() if k not in META and k != "num_sm"})


_FAULTS = {
    # ---- the numerical contracts (load, mma, store): computations the separation check cannot see ----
    'load_unswizzled_maps': Fault(
        '64, _blk, BLK_K // 64, 1, 1, 1, 0, 3, 2, 0,', '64, _blk, BLK_K // 64, 1, 1, 1, 0, 0, 2, 0,',
        {'overlap_clc_sms2': {'verdict': 'numerical', 'pattern': '^Task load '}}),
    'mma_wrong_k_slice': Fault(
        '+ ki // 4 * BLK_N * 8 + 2 * (ki % 4),', '+ ki // 4 * BLK_N * 8 + 2 * ((ki + 1) % 4),',
        {'overlap_clc_sms2': {'verdict': 'numerical', 'pattern': '^Task mma '}}),
    'store_swapped_halves': Fault(
        'Dreg_16b[j], Dreg[j * 2 + 1], Dreg[j * 2])', 'Dreg_16b[j], Dreg[j * 2], Dreg[j * 2 + 1])',
        {'overlap_clc_sms2': {'verdict': 'numerical', 'pattern': '^Task store '}}),
    'remove_final_scheduler_wait': Fault(
        ('        with txl.if_(cbx == 0), txl.then_(), mk.task("schedule_end", cbx):\n'
         '            mk.take(clc_free, item - 1, at=(0, sf.phase), owns=both)\n'),
        '        pass  # validation fault: removed final scheduler take\n',
        {'overlap_clc_sms2': {'verdict': 'error'}, 'no_overlap_clc_sms2': {'verdict': 'clean'}}),
    # ---- the remaining repairs' controls: the original's CTA-scope tmem_empty arrive and teardown handshake, no
    # after-fence on the epilogue's tmem_full take ----
    'tmem_full_no_fence': without_after_fence(
        _PROGRAM, 'mk.take(tmem_full, identity,', {'overlap_clc_sms2': 'warning', 'no_overlap_clc_sms2': 'warning'}),
    # ---- S1: the A/B ring, its TMA completion, the staging tiles ----
    'no_smem_empty_wait': Fault(
        'mk.take(smem_empty, ', '(lambda *_, **__: None)(smem_empty, ',
        {'overlap_clc_sms2': 'error', 'no_overlap_clc_sms2': 'error'}),
    'no_smem_full_wait': Fault(
        'mk.take(smem_full, ', '(lambda *_, **__: None)(smem_full, ',
        {'tail_no_overlap_sms2': 'error', 'tail_overlap_sms2': 'error'}, count=2),
    # The 1024 configuration's two chunks (wb_pipe_depth 2) stage into the two D tiles, so no tile is reused within
    # an output tile and the read wait orders nothing there (across tiles: wait_group(0) before dsmem_free).
    'no_staging_read_wait': Fault(
        'txl.ptx.cp.async_.bulk.wait_group.read(NUM_D_TILES - 1)', '(lambda *_: None)(NUM_D_TILES - 1)',
        {'overlap_clc_sms2': {'verdict': 'clean'}, 'no_overlap_clc_sms2': 'error', 'overlap_n2048_sms2': 'error'},
        count=2),
    'no_store_proxy_fence': Fault(
        '                    txl.ptx.fence.proxy.async_.shared__cta()\n', '',
        {'no_overlap_clc_sms2': 'error',
         'overlap_clc_sms2': {'verdict': 'error',
                              'pattern': r'no proxy fence between the generic access .* and this async-proxy access'}}),
    # ---- S4 / S6: the CLC response read before try_cancel completes it; the split cluster barrier ----
    'no_clc_response_wait': Fault(
        'mk.take(clc_full, ', '(lambda *_, **__: None)(clc_full, ',
        {'overlap_clc_sms2': 'error', 'grid148_sms148': 'error'}, count=3),
    'no_cluster_init_wait': Fault(
        'txl.ptx.barrier.cluster.wait.acquire()', 'pass',
        {'overlap_clc_sms2': 'error'}),
    'tmem_empty_without_tcgen': Fault(
        '                                at=(slot, tmem_buf.phase), owns=accumulator(slot, shared=True))\n'
        '                        txl.ptx.tcgen05.fence__after_thread_sync()\n'
        '                        txl.assign(accum[0], 0)\n',
        '                                at=(slot, tmem_buf.phase), owns=accumulator(slot, shared=True))\n'
        '                        txl.assign(accum[0], 0)\n',
        {f: {"verdict": "warning", "pattern": "accepted: W-tcgen"} for f in ('overlap_clc_sms2', 'no_overlap_clc_sms2')}),
    'remove_overlap_ld_wait': Fault(
        ('                        )\n'
         '                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n'
         '                        for j in range(EPI_N // 2):\n'),
        ('                        )\n'
         '                        pass  # validation fault: removed TMEM load wait\n'
         '                        for j in range(EPI_N // 2):\n'),
        {'overlap_clc_sms2': {'verdict': 'error'}}),
    'remove_tmem_teardown': Fault(
        ('                    tmem_fin.full.arrive(0, remote=1 - cbx, pred=True)\n'
         '                with txl.if_(wid == 0), txl.then_():\n'
         '                    tmem_fin.full.wait(0, 0)\n'),
        ('                    pass  # validation fault: removed peer teardown arrive\n'
         '                with txl.if_(wid == 0), txl.then_():\n'
         '                    pass  # validation fault: removed peer teardown wait\n'),
        {'overlap_clc_sms2': {'verdict': 'error'}}),
    'remove_overlap_before_fence': warned(Fault(
        '                            txl.ptx.tcgen05.fence__before_thread_sync()\n',
        '                            pass  # validation fault: removed TMEM release fence\n',
        {'overlap_clc_sms2': {'verdict': 'error'}}), 'W-tcgen'),
    # ---- the mbarrier link contracts (TIRx-harness tools/docs/megaverify/impl-contracts.md): one precondition
    # broken each ----
    'contract_m_init_count': Fault(
        '        smem_full_bar.init(1)\n', '',
        {'overlap_clc_sms2': {'verdict': 'error', 'pattern': r'used before mbarrier\.init'}}),
    'contract_m_init_visibility': Fault(
        '        txl.ptx.fence.mbarrier_init.release.cluster()\n', '',
        {'overlap_clc_sms2': {'verdict': 'error', 'pattern': r'before its initialization (was published to it|by warp '
                                                             r'\d+ is ordered before it) \(M-init\)'}}),
    'contract_m_first': Fault(
        ('        for stage in range(PIPE_DEPTH):\n'
         '            mk.give(smem_empty, stage - PIPE_DEPTH,\n'
         '                    at=(stage, 1), completion="init",\n'
         '                    owns=(W(Asmem[stage], ctas=(0, 2)), W(Bsmem[stage], ctas=(0, 2))))\n'),
        '',
        {'overlap_clc_sms2': {'verdict': 'error',
                              'pattern': r'no give arrived on the generation its wait completed \(M-pos/M-first\)'}}),
    # MK stops first at the consequence: the MMA's TMEM write that the half-completed handoff never handed over.
    'contract_m_count': Fault(
        '        tmem_empty_bar.init(2 * 128)\n', '        tmem_empty_bar.init(128)\n',
        {'overlap_clc_sms2': {'verdict': 'error',
                              'pattern': r'made 256 arrivals on barrier .* initialized to expect 128'
                                         r'|joins generation 1 before any wait consumed generation 0'
                                         r'|tcgen05 operation of tmem.*no permission covers it'}}),
}


def _reset_clc_workers():
    """The three CLC workers reset instead of initialized from ``bx // 2`` (valid for cluster zero only): one
    span of program.py from the first initialization to the last."""
    import inspect

    source = inspect.getsource(program)
    start = source.index("                ld.init(bx // 2)\n")
    end = source.index("            wb.init(bx // 2)\n") + len("            wb.init(bx // 2)\n")
    old = source[start:end]
    new = old
    for worker in ("ld", "mm", "wb"):
        new = new.replace(f"{worker}.init(bx // 2)", f"{worker}.reset()")
    return Fault(old, new, {'grid148_sms148': {'verdict': 'error'}})


_FAULTS['reset_clc_workers'] = _reset_clc_workers()


class Gemm(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    gpu_known = {"bf16_128x1536x6144": "the original's run_test fails here too: bf16 outputs 1 ulp from cuBLAS's "
                                       "(atol 0.01)"}
    # The original's defects the checker found (the port repairs them; records/gemm/plan.md).
    defects = (
        Defect('sched_fin CLC response reuse at .cta scope across CTAs', kind='scope', ptx='', control=None),
        Defect("CTA 0 may exit before peers' last sched_fin arrival", kind='lifetime', ptx='2.2.2', control='remove_final_scheduler_wait'),
        Defect("no after_thread_sync after MMA's tmem_empty wait", kind='tcgen05', ptx='', control='tmem_empty_without_tcgen'),
        Defect("no before_thread_sync before consumers' tmem_empty arrive", kind='tcgen05', ptx='9.7.18.6.4.4', control='remove_overlap_before_fence'),
        Defect("no after_thread_sync after consumers' tmem_full wait", kind='tcgen05', ptx='',
               control='tmem_full_no_fence'),
        Defect('tmem_empty arrive from peer CTA at .cta scope', kind='scope', ptx='', control=None),
        Defect('overlap teardown tmem_fin handshake at .cta scope before dealloc', kind='lifetime', ptx='9.7.18.6.3',
               control=None),
    )

    def checker_inputs(self, config):
        scalar = np.float16 if config["dtype"] == "fp16" else ml_dtypes.bfloat16
        # Small integers: the numerical contracts compare exactly (every product sum is exact in float32).
        rng = np.random.default_rng(0)
        return {
            "a": rng.integers(-2, 3, (config["M"], config["K"])).astype(scalar),
            "b": rng.integers(-2, 3, (config["N"], config["K"])).astype(scalar),
            "d": np.zeros((config["M"], config["N"]), dtype=scalar),
        }

    def checker_options(self, config):
        return {"num_sm": config["num_sm"]} if "num_sm" in config else {}




EXAMPLE = Gemm()
