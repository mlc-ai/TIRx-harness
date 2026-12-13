# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""AlphaMoE frontiers: the original's official rows (TOPK 10, 512 experts) with every token routed to experts 0-9,
on their own grids and with every chunk on one or two clusters, and the benchmark rows."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from examples.example import META, Example, covering
from . import program
from tirx_kernels.moe import alphamoe_fp8_blockscale_qwen3next as original


def case(label, m, *, ctas=None):
    """The original's official row of ``m`` tokens (``get_kernel`` / ``prepare_data`` read it). ``ctas``: the
    persistent grid its launch plan takes from the shape-only table ``_SHAPE_GRID`` (148-SM tuned; M=16 takes the
    SM count), set while the kernels are built: ``ctas = 2`` puts every chunk on one cluster."""
    result = {**original._official(m), "label": label}
    if ctas is not None:
        result["ctas"] = ctas
    return result


@contextmanager
def _grid(module, config):
    """``module._SHAPE_GRID`` with the case's ``ctas`` for its token count, while a kernel is built or launched."""
    ctas = config.get("ctas")
    if ctas is None:
        yield
        return
    table = module._SHAPE_GRID
    module._SHAPE_GRID = {**table, int(config["num_tokens"]): ctas}
    try:
        yield
    finally:
        module._SHAPE_GRID = table


def _config(config):
    return {key: value for key, value in config.items() if key not in META and key != "ctas"}


def _ctas(config):
    """The CTA count the launch plan gives the case."""
    with _grid(original, config):
        return original._grid_for(config["num_tokens"], original.TOPK, original._num_ctas(**_config(config)))


# Upstream Racecheck reports the original's gpu-scope strong accesses (8-byte activation polling, the [256, 260)
# counter word) as races; the marker-erased program has the same accesses and the same reports (``-port``). Where
# the counter word is the only one (M >= 64), the upstream schedule decides: both outcomes were recorded.
_RACES = {"racecheck": "error", "racecheck-port": "error"}
_COUNTER_ONLY = {"racecheck": ("clean", "error"), "racecheck-port": ("clean", "error")}


def _with_upstream(*cases):
    return tuple({**c, "expected_verdicts": _RACES if c["num_tokens"] <= 32 else _COUNTER_ONLY} for c in cases)


# The checker routes every token to experts 0-9 (one chunk of up to 16 tokens per expert and 16-token block):
# 10 chunks at M <= 16, 20 at 32, 40 at 64, 80 at 128. The task ring has 4 slots, the weight ring 6-8 stages, the
# TMEM ring 32 slots, the activation and input buffers 1-2.
_SMALL_CASES = _with_upstream(
    # M=1: the wide kernel, one 8-CTA cluster per route (80 CTAs); the last route reduces the ten records (S4).
    case("m1_official", 1),
    # M=8 on its own grid: 40 clusters, 10 of them with one chunk, 30 with the terminal task only (S2, S4).
    case("m8_official", 8),
    # One cluster (2 CTAs) takes every chunk (S1, S6): M=8 (shared input, rank activation exchange), M=16 (global
    # input rows, paired down weights), M=32 (global input, the 2D down weights, gather reuse).
    case("m8_one_cluster", 8, ctas=2),
    case("m16_one_cluster", 16, ctas=2),
    case("m32_one_cluster", 32, ctas=2),
    # M=16 on two clusters: input rows published by the other cluster's CTAs (S4).
    case("m16_two_clusters", 16, ctas=4),
)
# M=64 and M=128 (untagged route output through the producers' counter, 3D down weights) have at least 40 and 80
# chunks: two clusters of 20 and 40 chunks each (S1, S4, S5); the benchmark rows give a cluster about 7.
_LARGE_CASES = _with_upstream(
    case("m64_two_clusters", 64, ctas=4),
    case("m128_two_clusters", 128, ctas=4),
)
# The benchmark at its real shape: M=128 on 134 CTAs (heaviest), M=16 on 148 (largest grid).
_PRESSURE_CASES = _with_upstream(
    case("pressure_m128_official", 128),
    case("pressure_m16_official", 16),
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)
# The original's CONFIGS that, with the frontiers, pressure and benchmark rows, take every value of every parameter
# (example.covering): the two hot-expert rows.
_GPU_ONLY = covering(original.CONFIGS, covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=_config)


def _topk_ids(m):
    """A frontier's routing: every token to experts 0-9."""
    return np.tile(np.arange(original.TOPK, dtype=np.int32), m)


_M1, _M8, _M8_1, _M16_1, _M32_1, _M16_2 = (c["label"] for c in _SMALL_CASES)
_M64_2, _M128_2 = (c["label"] for c in _LARGE_CASES)

# A control: program.py with, inside the source between ``start`` and ``end``, the first of ``expected``
# occurrences of ``old`` replaced by ``new`` (each edit in turn), and its frontiers.
_FAULT_EDITS = {
    # ---- the original's synchronization, one per (situation, mechanism) ----
    # M=1 wide kernel: the final TMEM loads before the release, the hidden quantization's proxy fence, the
    # cluster's reduction rows (S4).
    "missing_final_tmem_load_wait": ((_M1,), (
        ('with mk.task("wide_drain_down"', "# Every math warp has drained TMEM",
         "                txl.ptx.tcgen05.wait__ld.sync.aligned()\n",
         "                pass  # validation fault: removed TMEM completion wait\n", 1),)),
    "missing_input_proxy_fence": ((_M1,), (
        ('with mk.task("wide_quantize_hidden"', 'with mk.task("wide_read_input_scales"',
         "                txl.ptx.fence.proxy.async_.shared__cta()\n",
         "                pass  # validation fault: removed proxy fence\n", 1),)),
    "no_reduce_ready_wait": ((_M1,), (
        ("incoming = tuple(R(s_red[r, tm:", "parts = txl.alloc_local((CS8, 2), txl.f32)",
         "                mk.take(reduce_ready, 0, at=(0, 0), owns=incoming)\n", "", 1),)),
    # S1: the task ring (payload reserve), the weight ring (gate/up TMA), the TMEM ring (gate/up MMA).
    "no_task_free_wait": ((_M8_1,), (
        ('with mk.task("task_payload_reserve"', "mk.give(launcher, 7501, owns=task_payload(ts.stage, W))",
         "                            mk.take(task_header_free, ts.stage, at=(ts.stage, ts.phase ^ 1), "
         "owns=task_payload(ts.stage, W))\n", "", 1),)),
    "no_weight_free_wait": ((_M8_1,), (
        ("                    def issue_gu(kb):", "                    def issue_w2_pair(h):",
         "                            mk.take(weight_free, st.stage, at=(st.stage, st.phase ^ 1),\n"
         "                                    owns=weight_stage(st.stage))\n", "", 1),)),
    "no_accumulator_free_wait": ((_M8_1,), (
        ("                    def mma_tile(bview", "                    def mma_pair(bview",
         "                        mk.take(accumulator_free, tst.stage, at=(tst.stage, tst.phase ^ 1),\n"
         "                                owns=accumulator(tst.stage))\n", "", 1),)),
    # Completion: the weight TMA (gate/up MMA's wait), the MMA's commit every fourth result (the drain's wait),
    # the drain's wait::ld before the release.
    "no_weight_ready_wait": ((_M8_1,), (
        ("                    def mma_tile(bview", "                    def mma_pair(bview",
         "                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase), owns=())\n",
         "                                pass\n", 1),
        ("                    def mma_tile(bview", "                    def mma_pair(bview",
         "                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase), owns=weight_stage(sst.stage))\n",
         "                                pass\n", 1),
        ("                    def mma_tile(bview", "                    def mma_pair(bview",
         "                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase),\n"
         "                                        owns=(weight_stage(sst.stage), source))\n", "", 1),)),
    "no_accumulator_ready_wait": ((_M8_1,), (
        ("            def drain_quad_payload(", "            def drain_quad(",
         "                mk.take(accumulator_ready, s0 + 3, at=(s0 + 3, tst.phase),\n"
         "                        owns=(accumulator(s0, 4, mw * 32, 32), *extra))\n", "", 1),)),
    "missing_accumulator_load_wait": ((_M8_1, _M32_1), (
        ("            def drain_quad_payload(", "            def drain_quad(",
         "                txl.ptx.tcgen05.wait__ld.sync.aligned()\n",
         "                pass  # validation fault: removed accumulator load wait\n", 1),)),
    # S4 rank exchange (M=8/16/64): the peer's activation slice (cluster-scope target completion), the math
    # warps' join.
    "no_activation_exchange_wait": ((_M8_1,), (
        ("            def swiglu_exchange_rank(", "            def swiglu_exchange_legacy(",
         "                    mk.take(activation_exchange, par, at=(par, xst.phase),\n"
         "                            owns=(activation_incoming(par), activation_source_at_peer(par)))\n", "", 1),)),
    "missing_rank_exchange_join": ((_M8_1,), (
        ("            def swiglu_exchange_rank(", "            def swiglu_exchange_legacy(",
         "                    named_bar()\n",
         "                    pass  # validation fault: removed math-warp join\n", 6),)),
    # S4 global input rows (M >= 16): the row's acquire on its publication counter.
    "no_global_row_wait": ((_M16_2,), (
        ("tokf = tok_of(txl.int32(row_lane))", "txl.ptx.bar.sync(txl.uint32(BAR_QUANT), txl.uint32(NQUANT))",
         "                                mk.take(global_row_ready, tokf, at=(tokf, generation),\n"
         "                                        owns=global_quantized_row(tokf, R))\n",
         "                                pass\n", 1),)),
    # S4 untagged route output (M >= 64): the producers' counter and the CTA join after it.
    "no_routes_done_wait": ((_M64_2,), (
        ('with mk.task("persistent_acquire_routes"', 'with mk.task("persistent_untagged_route_sum"',
         "                        mk.take(routes_done, 0, at=(PRODUCERS_DONE, generation * txl.uint32(G)), "
         "owns=reads)\n", "", 1),)),
    "missing_route_acquire_join": ((_M64_2,), (
        ('with mk.task("persistent_acquire_routes"', 'with mk.task("persistent_untagged_route_sum"',
         "                    mk.take(routes_join, 0, at=(0,), owns=tuple(mine))\n",
         "                    mk.take(launcher, 7714, owns=tuple(mine))  # validation fault: removed CTA publication "
         "join\n", 1),)),
}

_FAULT_CASES = tuple({"label": label, "expected": {f: {"verdict": "error"} for f in frontiers}}
                     for label, (frontiers, _) in _FAULT_EDITS.items())


def _descriptor(base, shape, strides, box):
    from tirx_harness.numsim.cases import TensorMap

    return TensorMap(
        base=base,
        global_shape=shape,
        global_strides=strides,
        box_shape=box,
        element_strides=(1,) * len(shape),
        dtype="float8_e4m3fn",
        swizzle="128B",
        fill_mode="none",
    ).numpy()


class AlphamoeFp8BlockscaleQwen3next(Example):
    original, program = original, program
    meta = frozenset({"ctas"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    bench = _GPU_BENCH_CASES
    FAULTS = _FAULT_CASES

    def get_kernel(self, module, config):
        with _grid(module, config):
            return module.get_kernel(**self.arguments(config), backend_config=self.backend)

    def checker_inputs(self, config):
        from examples.support import aligned_zeros

        m, topk, experts, ctas = config["num_tokens"], original.TOPK, original.NUM_EXPERTS, _ctas(config)
        hidden, inter, bk, bm = 2048, 128, 128, 128
        w1 = aligned_zeros((experts, 2 * inter, hidden), np.uint8)
        w2 = aligned_zeros((experts, hidden, inter), np.uint8)
        w1.fill(0x30)
        w2.fill(0x28)
        tm_w1 = _descriptor(
            w1,
            (hidden, inter, 2 * experts),
            (hidden, inter * hidden),
            (bk, bm if m == 1 else 64, 2),
        )
        if m == 1 or m in program.W2_TMA3D_MS:
            tm_w2 = _descriptor(
                w2,
                (inter, bm, experts * (hidden // bm)),
                (inter, bm * inter),
                (bk, bm, 2),
            )
        else:
            tm_w2 = _descriptor(w2, (inter, experts * hidden), (inter,), (bk, bm))
        values = {
            "topk_ids": aligned_zeros(m * topk, np.int32),
            "topk_w": aligned_zeros(m * topk, np.float32),
            "hidden": aligned_zeros(m * (hidden // 2), np.int32),
            "w1s": aligned_zeros(experts * 2 * (hidden // bk), np.float32),
            "w2s": aligned_zeros(experts * (hidden // bk), np.float32),
            "out": aligned_zeros(
                m * topk * (hidden // 2 if m <= 32 else hidden),
                np.uint64 if m <= 32 else np.uint16,
            ),
            "final_out": aligned_zeros(m * hidden, np.uint16),
            "tm_w2": tm_w2,
            "rsf": np.float32(1.25),
        }
        values["topk_ids"][:] = _topk_ids(m)
        values["topk_w"].fill(1 / topk)
        values["hidden"].fill(0x3E003E00)
        values["w1s"].fill(0.01)
        values["w2s"].fill(0.02)
        if m == 1:
            values["tm_w1"] = tm_w1
        else:
            values.update(
                tm_w1h=tm_w1,
                sync_ctr=aligned_zeros(max(128, ctas), np.uint32),
                xq_g=aligned_zeros(m * hidden // 4, np.uint32),
                xs_g=aligned_zeros(m * (hidden // bk), np.float32),
                xflag_g=aligned_zeros(m, np.uint32),
                epoch=np.uint32(1),
            )
        return values

    def checker_options(self, config):
        return {}

    def fault_kernel(self, fault, config):
        """Trace a transient source mutant (each edit inside its section of program.py)."""
        label = fault["label"]
        source = self.source.read_text()
        edits = []
        for start, end, old, new, expected in _FAULT_EDITS[label][1]:
            begin = source.index(start)
            finish = source.index(end, begin)
            section = source[begin:finish]
            observed = section.count(old)
            if observed != expected:
                raise RuntimeError(f"{label}: expected {expected} matches, found {observed}: {old!r}")
            source = source[:begin] + section.replace(old, new, 1) + source[finish:]
            edits.append({"before": old, "after": new, "matches": observed})
        mutated = self.get_kernel(self.load_program(source, label), config)
        self._witnesses[id(mutated)] = edits
        return mutated


EXAMPLE = AlphamoeFp8BlockscaleQwen3next()
