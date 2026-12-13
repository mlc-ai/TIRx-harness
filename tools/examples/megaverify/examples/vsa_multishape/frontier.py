# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the VSA multishape forward (the blk128 and blk64 factories)."""

from __future__ import annotations

import math
from pathlib import Path

import ml_dtypes
import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from examples.support import aligned_copy
from . import program
from tirx_kernels.vsa import vsa_multishape as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run", "sms", "rescale", "lens_pattern", "force_static"}


def case(label, *, block, seq_len, topk, num_heads=1, sms=None, shared=True, partial=(0, 0), rescale=False,
         lens_pattern=None, force_static=False, seed=0):
    """One entry configuration (``original._config``'s keys) and the SM count its dispatch sees.

    ``sms``: the SMs ``_dispatch_shape`` sizes the grid for (``None``: the GPU's own); fewer SMs than tasks make
    every CTA run several tasks. ``rescale``: query 1, the first two (blk128) or four (blk64) key blocks -0.5 and
    the rest 0.5, every list ``0 .. topk - 1``: a later stage's scores exceed the earlier ones' by more than the
    rescale threshold (the correction warps' rescale). ``lens_pattern``: the block lengths, cycled (blk64 with
    partial blocks; otherwise ``original.prepare_data``'s FastWan periods). ``force_static``: blk64 only, the static
    shape of the dispatch's own task count and grid where the dispatch leaves the shape dynamic: the original's
    dynamic path does not trace on the pinned toolchain (records/vsa_multishape/plan.md, known gaps)."""
    config = {"label": label, "seq_len": seq_len, "num_heads": num_heads, "block_size": block, "topk": topk,
              "head_shared_mask": shared, "num_partial_blocks": partial[0], "partial_block_len": partial[1],
              "seed": seed}
    return {**config, "sms": sms, "rescale": rescale, "lens_pattern": lens_pattern, "force_static": force_static}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _sms(config):
    return original.hardware_sms() if config["sms"] is None else config["sms"]


def _ptxas(block):
    """``original._compile``'s ptxas options for the block size (the register usage level)."""
    level = original.PTXAS_REG_LEVEL.get(block)
    return ["-v", "--warn-on-local-memory-usage", "--register-usage-level=" + str(level)]


def build(module, config, backend):
    """The kernel ``original._get_executable`` compiles for ``config``: the dispatch's specialization, its
    exponent emulation mode and ptxas level, from ``module``'s factories."""
    from tirx_kernels.runner import resolve_backend_config

    resolved = original._config(**_config(config))
    state = original._dispatch_shape(resolved, num_sms=_sms(config))
    block = int(resolved["block_size"])
    backend = resolve_backend_config(backend, defaults={"cuda": {"ptxas": _ptxas(block)}})
    arch = backend["cuda"]["arch"]
    original.set_emu_mode(original.EMU_BY_BLOCK.get(block, "none"))
    try:
        if block == 128:
            shape = state["blk128_shape"]
            kernel = module.make_attention_kernel_blk128(
                arch, static_grid=None if shape is None else shape[-1],
                complete_pairs=state["blk128_complete_pairs"], sid_fifo=state["blk128_sid_fifo"],
                static_shape=shape, backend_config=backend)
        else:
            shape = state["blk64_shape"]
            if shape is None and config.get("force_static"):
                shape = (state["num_tasks"], state["num_blocks"], int(resolved["num_heads"]), int(resolved["topk"]),
                         state["num_ctas"])
            kernel = module.make_attention_kernel_blk64(
                arch, cross_alias=state["blk64_cross"], full_blocks=state["blk64_full"],
                complete_groups=state["blk64_complete_groups"],
                static_grid=None if shape is None else shape[-1], static_shape=shape, backend_config=backend)
    finally:
        original.set_emu_mode(original.EMU_MODE)
    return kernel.func


def _data(config):
    """q, k, v (bf16 [S, H, 128]), the block lists (int32 [H, S / block, topk]) and lengths (or None)."""
    c = _config(config)
    block, seq_len, heads, topk = c["block_size"], c["seq_len"], c["num_heads"], c["topk"]
    blocks = seq_len // block
    rng = np.random.default_rng(1234 + c["seed"])
    q, k, v = (rng.standard_normal((seq_len, heads, 128), dtype=np.float32) for _ in range(3))
    if config["rescale"]:
        q[:] = 1.0
        k[:] = 0.5
        k[: (2 if block == 128 else 4) * block] = -0.5
        lists = np.broadcast_to(np.arange(topk, dtype=np.int32), (heads, blocks, topk))
    elif c["head_shared_mask"]:
        rows = np.stack([np.sort(rng.permutation(blocks)[:topk]) for _ in range(blocks)]).astype(np.int32)
        lists = np.broadcast_to(rows, (heads, blocks, topk))
    else:
        lists = np.stack([np.stack([np.sort(rng.permutation(blocks)[:topk]) for _ in range(blocks)])
                          for _ in range(heads)]).astype(np.int32)
    lens = None
    if c["num_partial_blocks"]:
        lens = np.full(blocks, block, np.int32)
        if config["lens_pattern"]:
            pattern = np.array(config["lens_pattern"], np.int32)
            lens[:] = np.resize(pattern, blocks)
        else:
            period = blocks // c["num_partial_blocks"]
            lens[period - 1 :: period] = c["partial_block_len"]
    bf16 = [aligned_copy(x.astype(ml_dtypes.bfloat16)) for x in (q, k, v)]
    return bf16[0], bf16[1], bf16[2], np.ascontiguousarray(lists).reshape(-1), lens


def _tensor_map(base, seq_len, heads, rows, bands):
    """``original._encode_map``: rank 3 over bf16[S, H, 128] (64-column band, token, head * 2 + band)."""
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    return TensorMap(base=base, dtype="bfloat16", global_shape=(64, seq_len, heads * 2),
                     global_strides=(heads * 128 * 2, 128), box_shape=(64, rows, bands), element_strides=(1, 1, 1),
                     swizzle="128B", fill_mode="none").numpy()


# Small frontiers: every CTA runs several tasks (fewer SMs than tasks), so the Q buffer, the K/V ring, the S/P/O
# regions, the statistics and the output staging are reused across tasks, and every ring wraps.
_SMALL_CASES = (
    # ---- blk128 ----
    # Top-k 3 (odd: the padded last stage), 8 tasks on 2 CTAs; one pair-loop round a task.
    case("b128_s1024_topk3_sm2", block=128, seq_len=1024, topk=3, sms=2),
    # Top-k 6 (complete pairs), two heads, 16 tasks on 2 CTAs; every later stage rescales.
    case("b128_s1024_h2_topk6_rescale_sm2", block=128, seq_len=1024, num_heads=2, topk=6, rescale=True, sms=2),
    # Top-k 1: one real stage and one fully masked one, no pair loop; 2 tasks on 1 CTA.
    case("b128_s256_topk1_sm1", block=128, seq_len=256, topk=1, sms=1),
    # ---- blk64 ----
    # Top-k 12 (three groups, static shape, complete groups), without cross aliasing; 16 tasks on 2 CTAs; the
    # third group rescales.
    case("b64_s1024_topk12_rescale_sm2", block=64, seq_len=1024, topk=12, rescale=True, sms=2),
    # Top-k 24 (six groups: cross aliasing, static, complete), 24 tasks on 2 CTAs; every later group rescales.
    case("b64_s1536_topk24_rescale_sm2", block=64, seq_len=1536, topk=24, rescale=True, sms=2),
    # Top-k 28 (seven groups, cross aliasing, dynamic shape, complete groups), 32 tasks on 3 CTAs.
    case("b64_s2048_topk28_sm3", block=64, force_static=True, seq_len=2048, topk=28, sms=3),
    # Top-k 9 (three groups, the last padded: column masks), dynamic, without cross aliasing; 16 tasks on 2 CTAs.
    case("b64_s1024_topk9_sm2", block=64, force_static=True, seq_len=1024, topk=9, sms=2),
    # Block lengths (64, 32, 1, 64, 17, ...): the softmax's length prefetch, top-k 10, without cross aliasing.
    case("b64_s1024_topk10_lens_sm2", block=64, seq_len=1024, topk=10, partial=(4, 32),
         lens_pattern=(64, 32, 1, 64, 17), force_static=True, sms=2),
    # Block lengths with cross aliasing: top-k 22 (six groups, the last padded), 24 tasks on 2 CTAs.
    case("b64_s1536_topk22_lens_rescale_sm2", block=64, seq_len=1536, topk=22, partial=(4, 32),
         lens_pattern=(64, 64, 64, 64, 64, 64, 64, 48, 64, 9), rescale=True, force_static=True, sms=2),
    # One group (stream 1 idle): top-k 4, static; 4 tasks on 2 CTAs.
    case("b64_s256_topk4_sm2", block=64, seq_len=256, topk=4, sms=2),
    # Two groups: top-k 8, static, two heads; 16 tasks on 2 CTAs.
    case("b64_s512_h2_topk8_sm2", block=64, seq_len=512, num_heads=2, topk=8, sms=2),
    # One padded group with block lengths: top-k 3.
    case("b64_s256_topk3_lens_sm2", block=64, seq_len=256, topk=3, partial=(2, 32), force_static=True, sms=2),
)
# Top-k 128 and 129 (the block-id FIFO, top-k >= 128; complete pairs and the padded last stage), 128 tasks on 16
# CTAs: the smallest FIFO configuration (a query block a task, at least top-k key blocks) is over the small tier.
_FIFO_CASES = (
    case("b128_s16384_topk128_fifo_sm16", block=128, seq_len=16384, topk=128, sms=16),
    case("b128_s16512_topk129_fifo_sm16", block=128, seq_len=16512, topk=129, sms=16),
)
# Upstream verdicts (tirx_harness, run directly; the same on the original and the marker-erased program). Racecheck
# asks for review where a warp stores to the TMEM columns it just loaded (PTX's pipelined tcgen05.ld -> tcgen05.st:
# the correction's rescale, the blk64 softmax's P over its own S); Synccheck stops with "analysis incomplete" on the
# 128-stage FIFO frontiers. The large frontiers take hours upstream and are not run there.
_REVIEW = {"racecheck": "review", "racecheck-port": "review"}
_SYNC_INCOMPLETE = {"synccheck": "incomplete", "synccheck-port": "incomplete"}
_UPSTREAM = {
    "b128_s1024_h2_topk6_rescale_sm2": _REVIEW,
    "b128_s16384_topk128_fifo_sm16": _SYNC_INCOMPLETE,
    "b128_s16512_topk129_fifo_sm16": _SYNC_INCOMPLETE,
    **{label: _REVIEW for label in (
        "b64_s1024_topk12_rescale_sm2", "b64_s1536_topk24_rescale_sm2", "b64_s1024_topk9_sm2", "b64_s1024_topk10_lens_sm2",
        "b64_s1536_topk22_lens_rescale_sm2", "b64_s256_topk4_sm2", "b64_s512_h2_topk8_sm2", "b64_s256_topk3_lens_sm2")},
}
_SMALL_CASES = tuple({**c, "expected_verdicts": _UPSTREAM[c["label"]]} if c["label"] in _UPSTREAM else c
                     for c in _SMALL_CASES)
_FIFO_CASES = tuple({**c, "expected_verdicts": _UPSTREAM[c["label"]]} for c in _FIFO_CASES)
_UPSTREAM_TOO_LONG = {"upstream_not_run": "upstream Racecheck and Synccheck take hours at this size"}


def _builds(config):
    """Whether the original's entry builds the row: its blk64 dynamic-shape path does not trace on the pinned
    toolchain (records/vsa_multishape/plan.md, known gaps)."""
    resolved = original._config(**{key: value for key, value in config.items() if key != "label"})
    return resolved["block_size"] == 128 or original._dispatch_shape(resolved, num_sms=148)["blk64_shape"] is not None


# The original's benchmark rows its entry builds (14 of 18).
_BENCH_CASES = tuple({**c, "sms": None, "rescale": False, "lens_pattern": None, "force_static": False}
                     for c in original.CONFIGS if _builds(c))
def _bench(label, sms=148):
    """A benchmark row as a frontier: the dispatch for ``sms`` SMs (B200: 148)."""
    config = next(c for c in original.CONFIGS if c["label"] == label)
    return {**config, "label": f"pressure_{label}", "sms": sms, "rescale": False, "lens_pattern": None,
            "force_static": False, **_UPSTREAM_TOO_LONG}


# The persistent schedule is static (task cta + k * num_ctas): the small frontiers' CTAs run more tasks (4-12) than
# a benchmark row's (1-7) and the FIFO frontiers more blocks a task (128, 129) than any row the checker reaches.
_LARGE_CASES = _FIFO_CASES
# Benchmark rows on 148 SMs, one a factory: blk64 s4096 top-k 48 (512 tasks of twelve groups, cross aliasing; 103 s
# recorded as a large frontier), blk128 s16384 top-k 64 (1024 tasks of 64 blocks, the heaviest blk128 row of 16384
# keys).
_PRESSURE_CASES = tuple(_bench(label) for label in ("bsr_blk64_s4096_topk48", "pooled_blk128_s16384_topk64"))
# Every built configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(tuple(c for c in original.CONFIGS if _builds(c)), pairs=("block_size", "head_shared_mask"),
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _BENCH_CASES, view=_config)
# The benchmark rows along their axes on 148 SMs: blk64 sequence length at top-k 8 and top-k at s2048, blk128
# sequence length at top-k 13 (eight heads).
_COST_CASES = (
    tuple({**case(f"cost_b64_s{n}", block=64, seq_len=n, num_heads=8, topk=8, sms=148), "series": "b64_seq",
           "size": n} for n in (1024, 2048, 4096))
    + tuple({**case(f"cost_b64_topk{k}", block=64, seq_len=2048, num_heads=8, topk=k, sms=148), "series": "b64_topk",
             "size": k} for k in (8, 24, 32))
    + tuple({**case(f"cost_b128_s{n}", block=128, seq_len=n, num_heads=8, topk=13, sms=148), "series": "b128_seq",
             "size": n} for n in (4096, 8192, 16384))
)
_B128, _B128_ODD = "b128_s1024_h2_topk6_rescale_sm2", "b128_s1024_topk3_sm2"
_B64X, _B64N = "b64_s1536_topk24_rescale_sm2", "b64_s1024_topk12_rescale_sm2"
# A fully masked stage (S2), stream 1 idle (S2), a padded last group (S3).
_B128_MASKED, _B64_IDLE, _B64_PADDED = "b128_s256_topk1_sm1", "b64_s256_topk4_sm2", "b64_s1024_topk9_sm2"
_ERROR = {"verdict": "error"}


def _site(tag):
    """The program's lines of the repair tagged ``# Port (tag)``: its comment and its instruction."""
    lines = Path(program.__file__).read_text().split("\n")
    first = next(i for i, line in enumerate(lines) if f"# Port ({tag}):" in line)
    last = next(i for i in range(first, len(lines)) if "txl.ptx.tcgen05." in lines[i])
    return "\n".join(lines[first : last + 1]) + "\n"


def _undo(tag, *frontiers):
    """A control: the original's code at the repair ``tag`` (the fence or wait removed)."""
    site = _site(tag)
    return Fault(site, site[: len(site) - len(site.lstrip())] + "pass\n", {f: _ERROR for f in frontiers})


_PINNED_ARRIVE = """                            # no state to pin them with (records/vsa_multishape/plan.md).
                            mk.give(p_first_link, s, at=(s,), owns=p_head(s, local_warp))
"""


def _cut(snippet, frontiers, line=None):
    """A control: ``snippet`` (one occurrence) without one line (``line``, default its last); a removed call that
    spans lines (the last line ends with ``(``) is made a no-op instead."""
    if line is None:
        lines = snippet.rstrip("\n").split("\n")
        line = lines[-1] + "\n"
    if line.rstrip().endswith("("):
        indent = line[: len(line) - len(line.lstrip())]
        new = snippet.replace(line, f"{indent}(lambda *args: None)(\n")
    else:
        indent = line[: len(line) - len(line.lstrip())]
        new = snippet.replace(line, f"{indent}pass\n")
    assert new != snippet, snippet
    return Fault(snippet, new, {f: _ERROR for f in frontiers})


_FAULTS = {
    # ---- the original's code at each repair (records/vsa_multishape/plan.md, differences) ----
    # A repair that is a tcgen05 fence: the checker accepts its absence with a warning (W-tcgen); the wait::ld's
    # absence stays an error (user, 2026-11-23).
    **{f"no_{tag.replace('.', '_')}": (_undo(tag, *frontiers) if tag == "b64.wait_ld" else warned(_undo(tag, *frontiers), "W-tcgen"))
       for tag, frontiers in (
        ("b128.s_full", (_B128,)), ("b128.s_free", (_B128,)), ("b128.p_publish", (_B128,)),
        ("b128.mma_s_free", (_B128,)), ("b128.mma_p", (_B128,)),
        ("b128.corr_pv", (_B128,)), ("b128.corr_rescale", (_B128,)), ("b128.corr_oacc", (_B128, _B128_ODD)),
        ("b128.corr_free", (_B128, _B128_ODD)),
        ("b64.s_full", (_B64X, _B64N)), ("b64.s_free", (_B64X,)),
        ("b64.p_publish", (_B64X,)), ("b64.p_publish2", (_B64N,)), ("b64.wait_ld", (_B64N,)),
        ("b64.mma_s_free", (_B64X,)), ("b64.mma_p", (_B64X,)), ("b64.mma_p2", (_B64N,)),
        ("b64.corr_free", (_B64X, _B64N)), ("b64.corr_pv", (_B64X, _B64N)), ("b64.corr_rescale", (_B64X, _B64N)),
        ("b64.corr_oacc", (_B64X, _B64N)),
    )},
    # ---- each wait, arrive and fence of the original removed (its last line; a call spanning lines is made a
    # no-op) ----
    **{name: _cut(snippet, frontiers, *line) for name, snippet, frontiers, *line in (
        # blk128: the MMA warp.
        ("b128_mma_no_s_consumed_wait", '                        mk.take(s_free_link, s * 2 + (pair & 1), at=(s * 2 + (pair & 1), (txl.if_then_else((pair & 1) == 0, cbase[s * 2], cbase[s * 2 + 1]) + (pair >> 1)) & 1), owns=s_lower(s) + (s_upper(s, when=pair == 0) if s == 0 else ()))\n',
         (_B128,)),
        ("b128_mma_no_spo_empty_wait", '                        mk.take(p_first_link, s, at=(s, phase), owns=p_head(s) + o_cols(s))\n', (_B128,)),
        ("b128_mma_no_spo_full_commit", "                    issue_qk(s, kv_stage)\n                    commit(score_full_link, s, s_lower(s) + s_upper(s))\n",
         (_B128,)),
        ("b128_mma_no_oacc_full_commit", "                    commit(oacc_full_link, s, o_cols(s))\n", (_B128, _B128_MASKED)),
        # blk128: the epilogue warp.
        ("b128_epi_no_oepi_full_wait", '                mk.take(staged_link, 0, at=(0, oepi_phase), owns=(W(o_smem),))\n', (_B128,)),
        ("b128_epi_no_wait_group_read", "                txl.ptx.cp.async_.bulk.wait_group.read(0)\n", (_B128,)),
        # blk128: the softmax warps.
        ("b128_sm_no_spo_full_wait", '                mk.take(score_full_link, s, at=(s, score_phase), owns=s_lower(s, local_warp) + s_upper(s, local_warp))\n', (_B128,)),
        ("b128_sm_no_wait_ld", """                        txl.assign(old_scale, txl.float32(1.0))

                txl.ptx.tcgen05.wait__ld.sync.aligned()
""", (_B128,)),
        ("b128_sm_no_s_consumed_arrive", '                mk.give(s_free_link, s * 2 + ((i >> 1) & 1), at=(s * 2 + ((i >> 1) & 1),), owns=s_lower(s, local_warp, last == txl.bool(False)) + s_upper(s, local_warp))\n', (_B128,)),
        ("b128_sm_no_p_wait_st", "                    if fragment == 2:\n                        txl.ptx.tcgen05.wait__st.sync.aligned()\n",
         (_B128,)),
        # blk128: the correction warps.
        ("b128_corr_no_stats_sync", '                        mk.take(stats_link, s * 4 + corr_warp, at=(3 + s * 4 + corr_warp,), owns=stats_cells(s, corr_warp))\n', (_B128,)),
        ("b128_corr_no_pv_done_wait", '                        mk.take(pv_done_link, s, at=(s, pv_corr_phase), owns=o_cols(s, corr_warp))\n', (_B128,)),
        ("b128_corr_no_rescale_wait_st", """                    tmem_store16(values, address)
                txl.ptx.tcgen05.wait__st.sync.aligned()

            def store_combined(scale0, scale1):""", (_B128,), "                txl.ptx.tcgen05.wait__st.sync.aligned()\n"),
        ("b128_corr_no_oepi_empty_wait", '                mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=(W(o_smem),))\n                iket_end(tok)\n', (_B128,),
         '                mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=(W(o_smem),))\n'),
        ("b128_corr_no_proxy_fence", "                txl.ptx.fence.proxy.async_.shared__cta()\n                txl.ptx.tcgen05.wait__ld",
         (_B128,), "                txl.ptx.fence.proxy.async_.shared__cta()\n"),
        ("b128_corr_no_final_wait_ld", """                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.tcgen05.wait__ld.sync.aligned()
""", (_B128,)),
        # blk64: the MMA warp.
        ("b64_mma_no_s_consumed_wait", '                    mk.take(s_free_link, s * 2 + (k & 1), at=(s * 2 + (k & 1), (txl.if_then_else((k & 1) == 0, cbase[s * 2], cbase[s * 2 + 1]) + (k >> 1)) & 1), owns=s_lower(s) + (s_upper(s, when=k == 0) if s == 0 else ()))\n', (_B64X,)),
        ("b64_mma_no_spo_empty_wait_cross", """                    mk.take(kv_full_link, v0, at=(v0, v0p), owns=piece_of(v0))
                    iket_end(tok)
                    tok = iket_range("mma-wait-p")
                    mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))
                    iket_end(tok)
                    # Port (b64.mma_p): """, (_B64X,), "                    mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))\n"),
        ("b64_mma_no_spo_empty_wait", """                    mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))
                    iket_end(tok)
                    # Port (b64.mma_p2): """, (_B64N,), "                    mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))\n"),
        ("b64_mma_no_spo_full_commit", "                # Without cross aliasing the commit also covers the PV before it: O travels with S (records/vsa_multishape/plan.md).\n                commit(score_full_link, s, s_lower(s) + s_upper(s) + (o_cols(s) if o_held else ()))\n",
         (_B64X, _B64N, _B64_PADDED)),
        ("b64_mma_no_oacc_full_commit", "                    commit(pv_done_link, s, s_upper(1, when=n_stream1 == 0) if s == 0 else ())\n                commit(oacc_full_link, s, o_cols(s))\n",
         (_B64X, _B64N, _B64_IDLE)),
        # blk64: the softmax warps.
        ("b64_sm_no_spo_full_wait", '                mk.take(score_full_link, s, at=(s, score_phase), owns=s_lower(s, local_warp) + s_upper(s, local_warp) + carried)\n', (_B64X, _B64N)),
        ("b64_sm_no_wait_ld", "                if cross_alias:\n                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_B64X,)),
        ("b64_sm_no_s_consumed_arrive", '                    mk.give(s_free_link, s * 2 + ((g >> 1) & 1), at=(s * 2 + ((g >> 1) & 1),), owns=s_lower(s, local_warp, last == txl.bool(False)) + s_upper(s, local_warp, n_stream1 > 0))\n', (_B64X,)),
        ("b64_sm_no_p_wait_st", """                        tmem_store16(packed_p, tmem_base + s * 128 + fragment * 16 + row_hi)
                        if fragment == 2:
                            txl.ptx.tcgen05.wait__st.sync.aligned()
""", (_B64N,)),
        ("b64_sm_no_spo_empty_arrive", _PINNED_ARRIVE, (_B64N,),
         "                            mk.give(p_first_link, s, at=(s,), owns=p_head(s, local_warp))\n"),
        # blk64: the correction warps.
        ("b64_corr_no_o_free_wait_ld", "            def o_free_arrive():\n                txl.ptx.tcgen05.wait__ld.sync.aligned()\n",
         (_B64X, _B64N)),
        ("b64_corr_no_stats_sync", '                    mk.take(stats_link, s * 4 + c, at=(3 + s * 4 + c,), owns=stats_cells(s, c) + (() if cross_alias else o_cols(s, c, g >= 2)))\n', (_B64X, _B64N)),
        ("b64_corr_no_pv_done_wait", '                            mk.take(pv_done_link, s, at=(s, pv_corr_phase[s]), owns=o_cols(s, c))\n', (_B64X,)),
        ("b64_corr_no_rescale_wait_st", """                    tmem_store16(values, address)
                txl.ptx.tcgen05.wait__st.sync.aligned()

            o_free_arrive()""", (_B64X, _B64N), "                txl.ptx.tcgen05.wait__st.sync.aligned()\n"),
        ("b64_corr_no_exchange_sync", """                    acc_own = load_combine(own_lo + half * 32, half == 1)
                    txl.ptx.bar.sync(pair_bar, txl.uint32(64))
""", (_B64X, _B64N)),
        ("b64_corr_no_exchange_reuse_sync", "                        txl.ptx.bar.sync(pair_bar, txl.uint32(64))\n", (_B64X, _B64N)),
    )},
    # ---- the links ----
    "b128_no_kv_empty_take": Fault(
        "                    mk.take(kv_empty_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))\n",
        "", {_B128: _ERROR}),
    "b128_no_kv_full_take": Fault(
        """                    tok = iket_range("mma-wait-kv")
                    mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))
""", """                    tok = iket_range("mma-wait-kv")
""", {_B128: _ERROR}),
    "b128_no_kv_empty_init": Fault(
        "            mk.give(kv_empty_link, stage, at=(stage, 1), completion=\"init\", owns=W(kv_smem[stage]))\n",
        "            pass\n", {_B128: _ERROR}),
    "b128_kv_full_without_stage": Fault(
        """tx=TILE_BYTES, pred=leader,
                            owns=W(kv_smem[kv_stage]))""", """tx=TILE_BYTES, pred=leader,
                            owns=())""", {_B128: _ERROR}),
    "b64_no_kv_empty_take": Fault(
        "                        mk.take(kv_empty_link, piece + band, at=(piece + band, piece_phase),\n",
        "                        (lambda *args, **kwargs: None)(kv_empty_link, piece + band, at=(piece + band, piece_phase),\n",
        {_B64X: _ERROR, _B64N: _ERROR}),
    "b64_no_v_kv_empty_take": Fault(
        "                        mk.take(kv_empty_link, piece + half, at=(piece + half, piece_phase),\n",
        "                        (lambda *args, **kwargs: None)(kv_empty_link, piece + half, at=(piece + half, piece_phase),\n",
        {_B64X: _ERROR, _B64N: _ERROR}),
    "b64_no_k_kv_full_take": Fault("                mk.take(kv_full_link, k0, at=(k0, k0p), owns=piece_of(k0))\n", "",
                                   {_B64X: _ERROR, _B64N: _ERROR}),
    "b64_no_kv_empty_init": Fault(
        "            mk.give(kv_empty_link, index, at=(index, 1), completion=\"init\", owns=piece_of(index))\n",
        "            pass\n", {_B64X: _ERROR}),
    # A piece named as its first 16 KiB only.
    "b64_half_piece": Fault("            return (W(v_smem[index * 2]), W(v_smem[index * 2 + 1]))\n",
                            "            return (W(v_smem[index * 2]),)\n", {_B64X: _ERROR, _B64N: _ERROR}),
    # ---- the declared memory ----
    "b128_no_o_smem": Fault('mk.give(staged_free_link, 0, at=(0, 1), completion="init", owns=(W(o_smem),))',
                             'mk.give(staged_free_link, 0, at=(0, 1), completion="init", owns=())', {_B128: _ERROR}),
    "b128_short_kv_box": Fault("(sid * 128, sid * 128 + 128)", "(sid * 128, sid * 128 + 127)", {_B128: _ERROR}),
    "b128_short_o_box": Fault(
        "owns=W((o_map, (0, 64), (tile * TILE_ROWS, tile * TILE_ROWS + TILE_ROWS),",
        "owns=W((o_map, (0, 64), (tile * TILE_ROWS, tile * TILE_ROWS + TILE_ROWS - 1),", {_B128: _ERROR}),
    "b64_short_k_box": Fault("R((k_map, (0, 64), (sids[b] * 64, sids[b] * 64 + 64)",
                             "R((k_map, (0, 64), (sids[b] * 64, sids[b] * 64 + 63)", {_B64X: _ERROR}),
    "b64_short_out_words": Fault("W(out[own_words : own_words + 32])", "W(out[own_words : own_words + 31])",
                                 {_B64X: _ERROR}),
}


class VsaMultishape(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(["sms", "rescale", "lens_pattern", "force_static"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/vsa_multishape/plan.md, differences 2-4).
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that hand over S, P, the freed S and O",
               kind="tcgen05", ptx="9.7.17.6.4.2", control="no_b128_s_full"),
        Defect("no tcgen05.fence::before_thread_sync before the arrives that free S, publish P and free O",
               kind="tcgen05", ptx="9.7.17.6.3", control="no_b128_p_publish"),
        Defect("blk64 without cross aliasing frees the S columns it loaded without tcgen05.wait::ld",
               kind="async", ptx="9.7.17.6.4.5", control="no_b64_wait_ld"),
    )

    def get_kernel(self, module, config):
        return build(module, config, self.backend)

    def checker_inputs(self, config):
        c = _config(config)
        block, seq_len, heads, topk = c["block_size"], c["seq_len"], c["num_heads"], c["topk"]
        state = original._dispatch_shape(original._config(**c), num_sms=_sms(config))
        q, k, v, lists, lens = _data(config)
        out = aligned_copy(np.full((seq_len, heads, 128), np.nan, ml_dtypes.bfloat16))
        scale = np.float32(original.LOG2_E / math.sqrt(128))
        common = {"num_tasks": np.int32(state["num_tasks"]), "topk": np.int32(topk),
                  "num_ctas": np.int32(state["num_ctas"]), "scale_log2": scale}
        if block == 128:
            return {"q_map": _tensor_map(q, seq_len, heads, 128, 1), "k_map": _tensor_map(k, seq_len, heads, 128, 1),
                    "v_map": _tensor_map(v, seq_len, heads, 128, 1), "o_map": _tensor_map(out, seq_len, heads, 128, 1),
                    "blocks": lists, "tiles_per_head": np.int32(state["num_blocks"]), **common}
        if lens is None:
            lens = np.full(state["num_blocks"], block, np.int32)
        return {"q_map": _tensor_map(q, seq_len, heads, 64, 2), "k_map": _tensor_map(k, seq_len, heads, 64, 1),
                "v_map": _tensor_map(v, seq_len, heads, 64, 2), "out": out.view(np.int32).reshape(-1),
                "q2k": lists, "lens": lens, "num_blocks": np.int32(state["num_blocks"]),
                "num_heads": np.int32(heads), **common}

    def checker_options(self, config):
        return {}




EXAMPLE = VsaMultishape()
