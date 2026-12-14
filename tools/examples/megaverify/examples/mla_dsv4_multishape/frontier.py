# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the DeepSeek-V4 sparse MLA (multishape split-K program and the H128 BF16 prefill
dual-issuer program); see records/mla_dsv4_multishape/plan.md."""

from __future__ import annotations

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, warned
from examples.support import aligned_copy
from . import program
from tirx_kernels.mla import mla_dsv4_multishape as original

D = original.D
_ENTRY = tuple(original._ROW_KEYS) + ("seed",)
GPU_SMS = 148      # the B200 SM count setup's tail planner reads (torch's multi_processor_count)


def case(label, *, sms=GPU_SMS, cta_items=None, lens=None, pattern=None, **config):
    """A configuration of the original's entry (``prepare_data``'s keys) and ``sms``, the SM count ``setup``'s tail
    planner reads. ``cta_items``: a large frontier's launches built for fewer work items (each CTA's work is the
    benchmark's), as ``{launch index: (item_base, n_items)}``. ``lens``: tokens whose sparse length is replaced
    (``{token: length}``); ``pattern``: ``"rising"`` (see ``tensors``)."""
    resolved = original._config(**config)
    out = {"label": label, **resolved, "sms": sms}
    for key, value in (("cta_items", cta_items), ("lens", lens), ("pattern", pattern)):
        if value is not None:
            out[key] = value
    return out


def derive(config):
    """What ``_candidate_setup`` derives from the entry's shapes: the launches, each (family, factory arguments,
    item_base)."""
    fp8 = config["kv_dtype"] == "float8_e4m3fn"
    heads = int(config["num_heads"])
    tokens, _ = original._query_lengths(config)
    topk = int(config["sparse_topk"])
    swa_rows, comp_rows = original._pool_row_counts(config)
    if not fp8 and heads == 128 and tokens > 64 and config["compressed_page_size"]:
        return [("h128", dict(s_q=tokens, topk=topk, swa_rows=swa_rows, comp_rows=comp_rows), 0)]
    prefill = tokens > 64
    groups = (heads + 63) // 64
    h_valid = min(heads, 64)
    kblk = (topk + original.BN - 1) // original.BN
    nstage = 4 if fp8 else 2
    tail = None
    if prefill:
        splits, bpc = 1, kblk
        tail = original._tail_plan(tokens * groups, kblk, fp8, nstage, h_valid, num_sms=config["sms"])
    else:
        p = original.plan(heads, tokens, topk, fp8, prefill=False)
        splits, bpc, nstage = p["splits"], p["bpc"], p["nstage"]
    items = tokens * groups
    main_nstage = 3 if (not fp8 and prefill and h_valid == 64) else nstage
    common = dict(fp8=fp8, h_total=heads, h_valid=h_valid, groups=groups, q_tokens=tokens, ktot=topk,
                  swa_rows=swa_rows, comp_rows=comp_rows)
    if tail is None:
        return [("splitk", dict(common, splits=splits, bpc=bpc, nstage=main_nstage, n_items=items), 0)]
    items_main, c_tail, bpc_tail = tail
    return [("splitk", dict(common, splits=1, bpc=kblk, nstage=main_nstage, n_items=items_main), 0),
            ("splitk", dict(common, splits=c_tail, bpc=bpc_tail, nstage=nstage, n_items=items - items_main),
             items_main)]


def launches(config):
    """``derive``'s launches with a large frontier's reduced work items applied: (family, arguments, item_base)."""
    out = []
    for i, (family, params, base) in enumerate(derive(config)):
        items = config.get("cta_items") or {}
        reduced = items.get(i, items.get(str(i)))     # a case passed through JSON has string keys
        if reduced is not None:
            base, n = reduced
            params = dict(params, n_items=n)
        out.append((family, params, base))
    return out


def h128_factory(module):
    """The H128 BF16 prefill factory of ``module``: the program's module-level one, or the original's nested
    ``make_kernel`` (the closure of ``_H128_BF16_PREFILL_SETUP``)."""
    if hasattr(module, "make_h128_kernel"):
        return module.make_h128_kernel
    setup = module._H128_BF16_PREFILL_SETUP
    cells = dict(zip(setup.__code__.co_freevars, setup.__closure__ or ()))
    return cells["make_kernel"].cell_contents


def build(module, config, backend_config):
    """The kernels ``_candidate_setup`` launches for ``config``: one, or the split tail's two (checked as an ordered
    sequence; the source runs them on two streams, and they share no written memory)."""
    kernels = []
    for family, params, _ in launches(config):
        if family == "h128":
            kernel = h128_factory(module)(**params, backend_config=backend_config)
        else:
            kernel = module.make_kernel(**params, backend_config=backend_config)
        kernels.append(getattr(kernel, "func", kernel))
    return kernels[0] if len(kernels) == 1 else tuple(kernels)


# ---------------------------------------------------------------------------------------------------------------
# Inputs: prepare_data's tensors in numpy (same shapes, index structure and lengths; values from numpy's generator).
# ---------------------------------------------------------------------------------------------------------------
def _bits(values, fp8):
    if fp8:
        return values.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return values.astype(ml_dtypes.bfloat16).view(np.uint16)


def tensors(config):
    """``prepare_data``'s tensors (query, pools, indices, lengths, sinks) as numpy arrays of the kernel's storage
    dtypes (bf16 / e4m3 bit patterns). ``pattern``: ``"rising"`` makes every compressed row larger than the SWA rows
    (each later block raises the row maximum)."""
    rng = np.random.default_rng(config["seed"])
    fp8 = config["kv_dtype"] == "float8_e4m3fn"
    heads, num_seqs, max_q_len = int(config["num_heads"]), int(config["num_seqs"]), int(config["max_q_len"])
    swa_page, comp_page = int(config["swa_page_size"]), int(config["compressed_page_size"])
    comp_topk = int(config["compressed_topk"])
    _, q_lens = original._query_lengths(config)
    sum_q = sum(q_lens)
    query = rng.standard_normal((sum_q, heads, D), np.float32) * original.QUERY_RANDOM_SCALE
    sinks = (rng.standard_normal(heads, np.float32) * original.SINK_STD).astype(np.float32)

    def pool(seq_len_base, page_size, offset):
        seq_lens = seq_len_base + page_size * np.arange(num_seqs)
        pages = (int(seq_lens.max()) + page_size - 1) // page_size
        table = rng.permutation(num_seqs * pages).reshape(num_seqs, pages)
        cache = np.clip(rng.standard_normal((num_seqs * pages * page_size, D), np.float32)
                        * original.KV_RANDOM_SCALE + offset, -1.0, 1.0)
        return seq_lens, table, cache

    seq_lens, swa_table, swa = pool(int(config["swa_seq_len"]), swa_page, original.SWA_KV_OFFSET)
    comp = None
    if comp_page:
        comp_base = max(int(config["compressed_seq_len"]), comp_topk, max_q_len)
        comp_lens, comp_table, comp = pool(comp_base, comp_page, original.COMPRESSED_KV_OFFSET)
        if config.get("pattern") == "rising":
            # Q all ones: SWA scores near -100, compressed ones near +200 (each a rescale in log2 units > 8).
            comp = np.clip(comp + 0.15, -1.0, 1.0)
            query = np.ones_like(query)

    def flat(logical, table, page):
        safe = np.maximum(logical, 0)
        physical = table[safe // page] * page + safe % page
        return np.where(logical >= 0, physical, -1).astype(np.int32)

    rows, lens = [], []
    for b in range(num_seqs):
        for qi in range(q_lens[b]):
            token = int(seq_lens[b]) - q_lens[b] + qi
            valid = min(original.SWA_TOPK, token + 1)
            logical = np.full(original.SWA_TOPK, -1, np.int64)
            logical[:valid] = np.arange(token - valid + 1, token + 1)
            row = [flat(logical, swa_table[b], swa_page)]
            active = original.SWA_TOPK
            if comp_page:
                c_len = int(comp_lens[b])
                sample = rng.permutation(c_len)[:comp_topk]
                logical = np.full(comp_topk, -1, np.int64)
                logical[: sample.size] = sample
                row.append(flat(logical, comp_table[b], comp_page))
                if comp_page == 2:
                    active += min(c_len, comp_topk)
                else:
                    active += min(max(comp_topk - (comp_topk // 16) * b - qi, 1), comp_topk)
            rows.append(np.concatenate(row))
            lens.append(active)
    lens = np.asarray(lens, np.int32)
    for i, value in (config.get("lens") or {}).items():
        if i == "cycle":
            # Lengths cycling through `value` token by token (uneven work across the H128 kernel's jobs).
            lens[:] = np.resize(np.asarray(value, np.int32), lens.shape)
        else:
            lens[i] = value
    return {
        "query": aligned_copy(_bits(query, fp8)),
        "swa": aligned_copy(_bits(swa, fp8)),
        "comp": None if comp is None else aligned_copy(_bits(comp, fp8)),
        "indices": aligned_copy(np.stack(rows).astype(np.int32)),
        "lens": lens,
        "sinks": sinks,
    }


def launch_inputs(config, t=None):
    """The arguments of each launch, by parameter name (the launches share every array)."""
    t = tensors(config) if t is None else t
    heads = int(config["num_heads"])
    scale_log2 = np.float32(original.BMM1_SCALE * original.LOG2E)
    bmm2 = np.float32(original.BMM2_SCALE)
    swa = t["swa"].reshape(-1)
    comp = swa if t["comp"] is None else t["comp"].reshape(-1)
    out = aligned_copy(np.zeros(t["query"].shape, np.uint16))
    result = []
    for family, params, base in launches(config):
        if family == "h128":
            result.append({"q": t["query"], "swa": swa, "comp": comp, "indices": t["indices"].reshape(-1),
                           "topk_lens": t["lens"], "sinks": t["sinks"], "out": out, "scale_log2": scale_log2,
                           "bmm2_scale": bmm2})
        else:
            result.append({"q": t["query"].reshape(-1), "swa": swa, "comp": comp,
                           "indices": t["indices"].reshape(-1), "lens": t["lens"], "sinks": t["sinks"],
                           "out": out.reshape(-1), "scale_log2": scale_log2, "bmm2_scale": bmm2,
                           "item_base": np.int32(base)})
    return result[0] if len(result) == 1 else result


def _row(label, **changes):
    row = {k: v for k, v in next(c for c in original.CONFIGS if c["label"] == label).items() if k != "label"}
    return {**row, **changes}


def _one(label, **changes):
    """A release row with one query token (one request of length 1, dense)."""
    return _row(label, num_seqs=1, max_q_len=1, query_layout="dense", **changes)


_SMALL = (
    # Layout E (64 heads), one rank: two blocks, no exchange.
    case("d_h64_swa_bf16", **_one("decode_h64_swa512_swa128_bf16_hnd")),
    case("d_h64_swa_fp8", **_one("decode_h64_swa512_swa128_fp8_hnd")),
    # Layout G (8 heads), one rank.
    case("d_h8_swa_bf16", **_one("decode_h8_swa512_swa128_bf16_hnd")),
    case("d_h8_swa_fp8", **_one("decode_h8_swa512_swa128_fp8_hnd")),
    # Five ranks of two blocks, the receive window over Q; FP8: three stages, the short split decode.
    case("d_h64_c5b2_bf16", **_one("decode_h64_swa512_topk4x_c1024_k512_bf16_hnd")),
    case("d_h64_c5b2_fp8", **_one("decode_h64_swa512_topk4x_c1024_k512_fp8_hnd")),
    # ... a 70-slot token: rank 0 two blocks (the second partial), ranks 1-4 none.
    case("d_h64_c5b2_bf16_len70", **_one("decode_h64_swa512_topk4x_c1024_k512_bf16_hnd"), lens={0: 70}),
    # Two-pass (one block a rank), layout E: five and seven ranks, guarded index columns (260, 388 slots).
    case("d_h64_c5b1_bf16", **_one("decode_h64_swa512_topk128x_c128_k132_bf16_hnd")),
    case("d_h64_c5b1_fp8", **_one("decode_h64_swa512_topk128x_c128_k132_fp8_hnd")),
    case("d_h64_c7b1_bf16", **_one("decode_h64_swa1024_topk128x_c256_k260_bf16_hnd")),
    case("d_h64_c7b1_fp8", **_one("decode_h64_swa1024_topk128x_c256_k260_fp8_hnd")),
    # ... a 32-token sequence: the second SWA block all -1 (rank 1's row maximum -inf).
    case("d_h64_c5b1_bf16_swa32", **_one("decode_h64_swa512_topk128x_c128_k132_bf16_hnd", swa_seq_len=32)),
    # Two-pass, layout G: three to six ranks.
    case("d_h8_c3b1_bf16", **_one("decode_h8_swa512_topk4x_c1024_k64_bf16_hnd")),
    case("d_h8_c3b1_fp8_len100", **_one("decode_h8_swa512_topk4x_c1024_k64_fp8_hnd"), lens={0: 100}),
    case("d_h8_c5b1_fp8", **_one("decode_h8_swa512_topk128x_c128_k132_fp8_hnd")),
    case("d_h16_c4b1_fp8", **_one("decode_h16_swa512_topk4x_c1024_k128_fp8_hnd")),
    case("d_h32_c6b1_bf16", **_one("decode_h32_swa512_topk4x_c1024_k256_bf16_hnd")),
    case("d_h32_c5b1_fp8_swa32", **_one("decode_h32_swa512_topk128x_c128_k132_fp8_hnd", swa_seq_len=32)),
)


# Upstream Racecheck and Synccheck on the original and on the marker-erased program (records/mla_dsv4_multishape/plan.md, defects 1 and 2):
# Racecheck reports the layout G two-pass statistics race and the FP8 two-pass staging race on the original; the
# erased split-K program is clean. On H128 Racecheck asks for review of reads through the ring's pool aliases on the
# original; on the erased program both stop at the contract's `fence.release.sync_restrict` helper, which NumSim does
# not execute.
_CLEAN = {"racecheck": "clean", "synccheck": "clean", "racecheck-port": "clean", "synccheck-port": "clean"}
_ORIGINAL_RACE = {**_CLEAN, "racecheck": "error"}
_UPSTREAM = {
    **{label: _ORIGINAL_RACE for label in ("d_h64_c5b1_fp8", "d_h64_c7b1_fp8", "d_h8_c3b1_bf16", "d_h8_c3b1_fp8_len100",
                                         "d_h8_c5b1_fp8", "d_h16_c4b1_fp8", "d_h32_c6b1_bf16", "d_h32_c5b1_fp8_swa32")},
    **{label: {"racecheck": "review", "synccheck": "clean", "racecheck-port": "incomplete",
               "synccheck-port": "incomplete"} for label in ("h128_q65_short", "h128_q65_long_rising",
                                                               "h128_s386_short")},
}
_SMALL = tuple({**c, "expected_verdicts": _UPSTREAM.get(c["label"], _CLEAN)} for c in _SMALL)

# Split-K at the benchmark's per-CTA work, on fewer work items (the kernel is not persistent: a CTA's work is its
# item's): the prefill rows' ten blocks on three stages (BF16, Q copied into TMEM) and four (FP8), the FP8 H = 128
# main launch (18 blocks) with its split tail (four ranks of five blocks, the receive window in its own memory);
# the decode H = 128 rows' four blocks a rank on two stages with the exchange, and four ranks of two blocks on four
# stages (the window over Q and the unused stages). Rising scores: O rescaled.
_SMALL_SK_DEEP = (
    case("d_h128_c5b4_bf16_rising_items4", **_row("decode_h128_swa512_topk4x_c1024_k1024_bf16_hnd"),
         pattern="rising", cta_items={0: (0, 4)}),
    case("d_h128_c4b2_fp8", **_one("decode_h128_swa1024_topk128x_c256_k260_fp8_hnd")),
    case("p_h64_bf16_rising_items4", **_row("prefill_h64_swa4096_topk4x_c4096_k512_bf16_hnd"),
         pattern="rising", cta_items={0: (0, 4)}),
    case("p_h64_fp8_items4", **_row("prefill_h64_swa16384_topk4x_c16384_k512_fp8_hnd"),
         pattern="rising", cta_items={0: (0, 4)}),
    case("p_h128_fp8_tail_items2", **_row("prefill_h128_swa16384_topk4x_c16384_k1024_fp8_hnd"),
         pattern="rising", cta_items={0: (0, 2), 1: (740, 2)}),
)
_SMALL = _SMALL + tuple({**c, "expected_verdicts": _CLEAN} for c in _SMALL_SK_DEEP)
# Benchmark rows at their shape: the split-K's heaviest per-CTA work and largest grid (the FP8 H = 128 prefill, 740
# CTAs of 18 blocks and the split tail), its Q-in-TMEM prefill (386 CTAs), the decode row whose window is its own
# memory (120 CTAs; recorded as a large frontier, 14 s).
_PRESSURE = (
    case("pressure_prefill_h128_swa16384_topk4x_c16384_k1024_fp8_hnd",
         **_row("prefill_h128_swa16384_topk4x_c16384_k1024_fp8_hnd")),
    case("pressure_prefill_h64_swa16384_topk4x_c16384_k512_bf16_hnd",
         **_row("prefill_h64_swa16384_topk4x_c16384_k512_bf16_hnd")),
    case("pressure_decode_h128_swa512_topk4x_c1024_k1024_fp8_hnd",
         **_row("decode_h128_swa512_topk4x_c1024_k1024_fp8_hnd")),
)


def _bench():
    return tuple(case(c["label"], **{k: v for k, v in c.items() if k != "label"}) for c in original.CONFIGS)


# The H128 BF16 prefill kernel: one job a cluster below 386 tokens (65 tokens, short lengths), and the release
# row's persistent static schedule (386 tokens on 152 CTAs, about five jobs a CTA) with short uneven lengths.
_H128 = (
    case("h128_q65_short", **_row("prefill_h128_swa4096_topk4x_c4096_k1024_bf16_hnd", num_seqs=1, max_q_len=65,
                                  query_layout="dense"), lens={"cycle": (1, 70, 129, 200, 0, 64)}),
    # Every slot of some tokens (18 blocks: the five-unit ring and the four mask stages wrap), rising scores (O
    # rescaled when the compressed blocks start).
    case("h128_q65_long_rising", **_row("prefill_h128_swa4096_topk4x_c4096_k1024_bf16_hnd", num_seqs=1, max_q_len=65,
                                        query_layout="dense"), lens={"cycle": (1152, 1, 450, 129)}, pattern="rising"),
)
_H128 = _H128 + (
    # The release row's static persistent schedule (152 CTAs at 386 tokens, the only persistent grid: about five
    # jobs a cluster) with short uneven lengths (S1, S6 across jobs).
    case("h128_s386_short", **_row("prefill_h128_swa4096_topk4x_c4096_k1024_bf16_hnd"),
         lens={"cycle": (64, 200, 1, 130, 400, 70)}),
)
_H128_LARGE = (
    # The release row as it runs: the benchmark's jobs a cluster at their lengths.
    case("large_h128_s386", **_row("prefill_h128_swa16384_topk4x_c16384_k1024_bf16_hnd")),
)
_H128 = tuple({**c, "expected_verdicts": _UPSTREAM.get(c["label"], _CLEAN)} for c in _H128)


# Cost: the decode row along its tokens (one to four clusters of five ranks), the FP8 prefill row along its work items
# (each a CTA of ten blocks), and the H128 kernel along its tokens (one job a cluster, short lengths).
_COST = (
    tuple({**case(f"cost_d_h64_c5b2_t{n}", **_row("decode_h64_swa512_topk4x_c1024_k512_bf16_hnd", num_seqs=1,
                                                   max_q_len=n, query_layout="dense")), "series": "decode_tokens",
           "size": n} for n in (1, 2, 4))
    + tuple({**case(f"cost_p_h64_fp8_items{n}", **_row("prefill_h64_swa16384_topk4x_c16384_k512_fp8_hnd"),
                    cta_items={0: (0, n)}), "series": "prefill_items", "size": n} for n in (2, 4, 8))
    + tuple({**case(f"cost_h128_t{n}", **_row("prefill_h128_swa4096_topk4x_c4096_k1024_bf16_hnd", num_seqs=1,
                                               max_q_len=n, query_layout="dense"),
                    lens={"cycle": (1, 70, 129, 200, 0, 64)}), "series": "h128_tokens", "size": n}
            for n in (65, 97, 129))
)

# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(_bench(), pairs=("num_heads", "kv_dtype", "query_layout"),
                     covered=_SMALL + _H128 + _H128_LARGE + _PRESSURE + _bench(),
                     view=lambda c: {k: c[k] for k in _ENTRY if k != "seed"})

_E = "error"
_D1 = "d_h64_swa_bf16"                       # layout E, one rank, two blocks
_D2 = "d_h8_c3b1_bf16"                       # layout G two-pass, three ranks
_D3 = "d_h64_c5b1_fp8"                       # layout E two-pass FP8, five ranks
_D4 = "d_h64_c5b2_bf16"                      # five ranks of two blocks, the receive window over Q
_R4 = "p_h64_fp8_items4"                     # ten blocks on four stages (each reused twice), rescales
_QT = "p_h64_bf16_rising_items4"             # Q in TMEM, ten blocks on three stages
_H1 = "h128_q65_long_rising"                 # H128, 18-block jobs, rescales
_HP = "h128_s386_short"                      # H128 persistent schedule


def _drop(text, *frontiers, count=1):
    """A control that deletes ``text`` (a repair, a link's take or give, the source's wait or fence)."""
    return Fault(text, "", {f: _E for f in frontiers}, count=count)


def _swap(old, new, *frontiers, count=1):
    return Fault(old, new, {f: _E for f in frontiers}, count=count)


_FAULTS = {
    # ---- split-K: repairs and port differences undone (records/mla_dsv4_multishape/plan.md) ----
    "sk_no_dealloc_fence": warned(_drop("""            # Repair: the O loads before the final synchronization and the deallocation (records/mla_dsv4_multishape/plan.md).
            txl.ptx["tcgen05.fence::before_thread_sync"]()

        roles""".replace("\n\n        roles", "\n"), _D4), 'W-tcgen'),
    "sk_no_dealloc_fence_c1": warned(_drop("""                # Repair: the O loads before the final synchronization and the deallocation (records/mla_dsv4_multishape/plan.md).
                txl.ptx["tcgen05.fence::before_thread_sync"]()
                return""".replace("\n                return", ""), _D1), 'W-tcgen'),
    "sk_no_stats_warp_sync": _swap("""                txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(128))""", """                pass""", _D2),
    "sk_pv_half_original": Fault(("""return (1 if c >= 2 else 0) if fp8 and not small else c // 4""",
                                  """mk.take(pv_half_l, txl.if_then_else(c >= 2, 1, 0), at=(txl.if_then_else(c >= 2, 1, 0), 0),"""),
                                 ("""return c // 4""", """mk.take(pv_half_l, c // 4, at=(c // 4, 0),"""), {_D3: _E}),
    "sk_q_ready_gives_nothing": _swap("""mk.give(q_ready_l, 0, at=(0,), owns=q_region(), completion="target")""",
                                      """mk.give(q_ready_l, 0, at=(0,), owns=(), completion="target")""", _D1),
    "sk_k_ready_gives_nothing": _swap("""                mk.give(k_ready_l, stage, at=(stage,), completion="cp_async", owns=tuple(
                    k_piece(stage, 16 * lw + rq * 4 + txl.shift_right(lane, txl.int32(3)), a, sub)
                    for rq in range(4) for a in range(natom)))""", """                mk.give(k_ready_l, stage, at=(stage,), completion="cp_async", owns=())""", _D1),
    "sk_k_empty_take_dropped": _swap("""                    mk.take(k_empty_l, stage, at=(stage, txl.bitwise_xor((k // nstage) & 1, 1)),
                            owns=(k_stage(stage), mask_words(stage)))""", """                    pass""", _R4),
    "sk_s_ready_without_stage": _swap("""                    mk.give(s_ready_l, sbuf, at=(sbuf,), completion="tcgen05",
                            owns=(s_tmem(sbuf), k_stage(stage))""", """                    mk.give(s_ready_l, sbuf, at=(sbuf,), completion="tcgen05",
                            owns=(s_tmem(sbuf),)""", _D1),
    "sk_s_free_gives_nothing": _swap("""mk.give(s_free_l, sbuf, at=(sbuf,), owns=s_tmem(sbuf, warp))""",
                                     """mk.give(s_free_l, sbuf, at=(sbuf,), owns=())""", _R4),
    "sk_q_tmem_ready_take_dropped": _drop("""                        mk.take(q_tmem_ready_l, 0, at=(0, 0), owns=q_region())
""", _QT),
    "sk_peer_ready_gives_nothing": _swap("""mk.give(peer_ready_l, 0, at=(0,), owns=recv_slots(rank, r))""",
                                         """mk.give(peer_ready_l, 0, at=(0,), owns=())""", _D4),
    "sk_recv_full_gives_nothing": _swap("""                    mk.give(recv_full_l, slot, at=(slot,), completion="target",
                            owns=recv_slot(dest, rank, slot, ctas=(dest, dest + 1)))""", """                    mk.give(recv_full_l, slot, at=(slot,), completion="target", owns=())""", _D4),
    "sk_announce_q_from_s_ready_nothing": _swap("""                                mk.take(s_ready_l, last % n_sbuf, at=(last % n_sbuf, (last // n_sbuf) & 1),
                                        owns=over_q(True))""", """                                mk.take(s_ready_l, last % n_sbuf, at=(last % n_sbuf, (last // n_sbuf) & 1),
                                        owns=())""", _D4),
    # ---- split-K: the source's own waits, barriers and fences removed ----
    "sk_no_p_ready_wait": _drop("""                    mk.take(p_ready_l, sbuf, at=(sbuf, (k // 2) & 1),
                            owns=(p_buf(sbuf), k_stage(stage), R(maskbuf[stage, 0:4]), tmem(O_BASE, O_BASE + o_width)))
""", _D1),
    "sk_no_p_free_wait_before_p": _drop("""                        mk.take(p_free_l, txl.bitwise_and(k, 1), at=(txl.bitwise_and(k, 1), txl.bitwise_xor((k // 2) & 1, 1)),
                                owns=(p_buf(txl.bitwise_and(k, 1)),
                                      k_stage((k - 2) % nstage, active=k - 2 + nstage >= n_blk)))
""", _R4),
    "sk_no_rescale_wait": _drop("""                        mk.take(p_free_l, (k - 1) % 2, at=((k - 1) % 2, ((k - 1) // 2) & 1),
                                owns=tmem(O_BASE, O_BASE + o_width, warp))
""", _R4),
    "sk_no_tail_wait": _drop("""                    mk.take(p_free_l, last % 2, at=(last % 2, (last // 2) & 1),
                            owns=(p_buf(last % 2), k_stage(last % nstage), tmem(O_BASE, O_BASE + o_width, warp)))
""", _D1),
    "sk_no_cta_bar": _swap("""                txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(128 if small else 256))
""", """                pass
""", _D1),
    "sk_no_stats_publish_bar": _drop("""                txl.ptx["bar.sync"](txl.uint32(11), txl.uint32(32 + (32 if small else 64)))
""", _D4),
    "sk_no_s_free_fence": warned(_swap("""                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(s_free_l, sbuf, at=(sbuf,), owns=s_tmem(sbuf, warp))""",
                                """                    mk.give(s_free_l, sbuf, at=(sbuf,), owns=s_tmem(sbuf, warp))""", _R4), 'W-tcgen'),
    "sk_no_pair_sync": _swap("""            def pair_sync():
                txl.ptx["bar.sync"](
                    txl.uint32(4) + txl.cast(pid, "uint32"), txl.uint32(32 if small else 64)
                )""", """            def pair_sync():
                pass""", _D1),
    "sk_no_send_proxy_fence": _swap("""                    stage_exchange(c)
                txl.ptx["fence.proxy.async.shared::cta"]()""", """                    stage_exchange(c)""", _D4),
    # ---- H128: repairs and port differences undone (records/mla_dsv4_multishape/plan.md) ----
    "h_dealloc_in_role": _swap("""            txl.ptx["bar.sync"](txl.uint32(0), txl.uint32(128))
            # Repair (records/mla_dsv4_multishape/plan.md): the deallocation moves after the final cluster_sync.""",
                               """            txl.ptx["bar.sync"](txl.uint32(0), txl.uint32(128))
            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](txl.uint32(0), txl.uint32(512))""", _H1),
    "h_no_qk_relay_fence": warned(_drop("""                # Port: the Q copies' completion, observed through q_consumed, relayed to the deallocation (records/mla_dsv4_multishape/plan.md).
                txl.ptx["tcgen05.fence::before_thread_sync"]()
""", _H1), 'W-tcgen'),
    "h_q_consumed_multicast": _swap(
        """q_consumed_l = mk.link(mk.contracts.Mbarrier, committed(q_consumed), cta_group=2, cta_mask=1)""",
        """q_consumed_l = mk.link(mk.contracts.Mbarrier, committed(q_consumed), cta_group=2, cta_mask=3)""", _HP),
    # ---- H128: each link's give or take without its memory ----
    "h_no_so_full_wait": _swap("""                    mk.take(so_full_l, pbuf, at=(pbuf, txl.bitwise_and(txl.shift_right(pv_blk.stage, 1), 1)),
                            owns=(p_buf(pbuf, group=True), ring_unit(pv_ring.stage, group=True),
                                  tm(TMEM_O, 256, group=True, active=txl.Not(is_first))))
""", "", _H1),
    "h_k_empty_gives_nothing": _swap("""                    mk.give(k_empty_l, pv_ring.stage, at=(pv_ring.stage,), owns=ring_unit(pv_ring.stage, group=True),
                            completion="tcgen05")""", """                    mk.give(k_empty_l, pv_ring.stage, at=(pv_ring.stage,), owns=(), completion="tcgen05")""", _H1),
    "h_gather_gives_nothing": _swap("""                        mk.give(k_ready_l, ring.stage, at=(ring.stage,), owns=unit_piece(ring.stage, wg1_warp_idx),
                                completion="target")""", """                        mk.give(k_ready_l, ring.stage, at=(ring.stage,), owns=(), completion="target")""", _H1),
    "h_valid_full_gives_nothing": _swap("""mk.give(valid_full_l, mask_pipe.stage, at=(mask_pipe.stage,), owns=mask_bytes)""",
                                        """mk.give(valid_full_l, mask_pipe.stage, at=(mask_pipe.stage,), owns=())""", _H1),
    "h_tq_ready_gives_nothing": _swap("""mk.give(tq_ready_l, 0, at=(0,), owns=tm(TMEM_Q, 128, group=True), completion="tcgen05")""",
                                      """mk.give(tq_ready_l, 0, at=(0,), owns=(), completion="tcgen05")""", _HP),
    # ---- H128: the source's own waits, barriers and fences removed ----
    "h_no_m_ready_wait": _swap("""                        mk.take(m_ready_l, other, at=(other, txl.bitwise_xor(sblk.phase, 1) if sel == 0 else sblk.phase),
                                owns=(W(m_buf[other, 0:64], ctas=mine),
                                      W(m_buf[sel, 0:sized_(64, c0 + k > 1)], ctas=mine)))""", """                        pass""", _H1),
    "h_no_li_empty_wait": _swap("""                mk.take(li_empty_l, 0, at=(0, txl.bitwise_xor(jobs.epoch.phase, 1)), owns=li_mine)""",
                                """                pass""", _HP),
    "h_no_q_released_wait": _swap("""            mk.take(q_released_l, 0, at=(0, output_epoch), owns=tm(TMEM_O, 256, warp_=warp_idx))""",
                                  """            pass""", _H1),
    "h_no_rescale_wait": _swap("""                        mk.take(softmax_ready_l, other,
                                at=(other, txl.bitwise_xor(sblk.phase, 1) if sel == 0 else sblk.phase),
                                owns=tm(TMEM_O, 256, warp_=local_warp_idx))""",
                               """                        pass""", _H1),
    "h_no_pair_barrier": _swap("""                    txl.ptx["bar.sync"](pair_bar, txl.uint32(64))
                    peer_pi_max""", """                    peer_pi_max""", _H1),
    "h_no_t_out_empty_wait": _drop("""                    with txl.if_(is_first), txl.then_():
                        # O, once the store loaded the previous job's.
                        mk.take(t_out_empty_l, 0, at=(0, txl.bitwise_xor(jobs.epoch.phase, 1)),
                                owns=tm(TMEM_O, 256, group=True))""", _HP),
    "h_no_p_empty_fence": warned(_swap("""                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(p_empty_l""", """                    mk.give(p_empty_l""", _H1), 'W-tcgen'),
    "h_no_s_proxy_fence": _swap("""                    txl.ptx["fence.proxy.async.shared::cta"]()
                    mk.give(so_full_l,""", """                    mk.give(so_full_l,""", _H1),
}

# H128 Q units (records/mla_dsv4_multishape/plan.md, change H4). The original: only warp 4 waits a Q unit's release, so warps 5-7 next wait the
# unit two phases on. H4 without q_met: warps 5-7 wait, but the Q's consumption need not follow their waits (M-gen).
_H_Q_WAIT = """                    with txl.if_(wg1_warp_idx != 0), txl.then_(), mk.task("gather_q_wait", 0):
                        for unit_sel in range(2):
                            q_linear = ring.stage + unit_sel
                            q_stage = q_linear % NUM_UNITS
                            q_phase = ring.phase ^ txl.int32(1) ^ txl.bitwise_and(q_linear // NUM_UNITS, txl.int32(1))
                            mk.take(k_empty_l, q_stage, at=(q_stage, q_phase), owns=())
                            q_slot = txl.bitwise_and(q_job, txl.int32(1)) * 2 + unit_sel
                            mk.give(q_met_l, q_slot, at=(q_slot,), owns=())
"""
_H_MET_TAKE = """                            mk.take(q_met_l, q_slot, at=(q_slot, txl.bitwise_and(q_job >> 1, txl.int32(1))), owns=())
"""
_H_Q_SPAN = _H_Q_WAIT + """                    gather_task = mk.task("gather", 0)
                    gather_task.__enter__()
                    load_indices(cur_u32, wg1_s_q_idx, 0)

                    for unit_sel in range(2):
                        with txl.if_(wg1_warp_idx == 0), txl.then_():
                            mk.take(k_empty_l, ring.stage, at=(ring.stage, txl.bitwise_xor(ring.phase, 1)),
                                    owns=ring_unit(ring.stage))
                            q_slot = txl.bitwise_and(q_job, txl.int32(1)) * 2 + unit_sel
""" + _H_MET_TAKE
_FAULTS["h_q_unit_wait_one_lane"] = Fault(
    _H_Q_SPAN, _H_Q_SPAN.replace(_H_Q_WAIT, "").replace(_H_MET_TAKE, ""),
    {"h128_s386_short": "error"})
_FAULTS["h_q_wait_without_met"] = Fault(
    _H_MET_TAKE, "", {"h128_s386_short": {"verdict": "error", "pattern": r"\(M-gen\)"}})


class MlaDsv4Multishape(Example):
    original, program = original, program
    meta = frozenset({"sms", "cta_items", "pattern", "lens"})
    small = _SMALL + _H128
    large = _H128_LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    bench = _bench()
    faults = _FAULTS
    cost = _COST
    # The original's defects the checker found (the port repairs them; records/mla_dsv4_multishape/plan.md).
    defects = (
        Defect("split-K layout G two-pass: warps 5-7 read the CTA's statistics warp 4's lanes stored, ordered only "
               "through lane 0's stats_full arm", kind="sync", ptx="8.7.1", control="sk_no_stats_warp_sync",
               upstream="racecheck"),
        Defect("split-K FP8 layout E two-pass: chunks 2-3 staged over V bytes the second PV half may still read "
               "(only pv_half[0] waited)", kind="async", ptx="9.7.18.12.1 / 8.7.1", control="sk_pv_half_original",
               upstream="racecheck"),
        Defect("split-K: the epilogue's tcgen05.ld not fenced before the synchronization of the deallocation",
               kind="tcgen05", ptx="9.7.18.6", control="sk_no_dealloc_fence_c1"),
        Defect("H128: CTA 1's arrives on CTA 0's p_empty, so_full and t_out_empty at CTA scope", kind="scope",
               ptx="8.7.1", control=None),
        Defect("H128: cta_group::2 deallocation without synchronizing the peer CTA's Tensor Memory accesses",
               kind="lifetime", ptx="9.7.18.7.1", control="h_dealloc_in_role"),
        Defect("H128: only warp 4 waits a Q unit's release; warps 5-7 next wait the unit two phases on", kind="phase",
               ptx="", control="h_q_unit_wait_one_lane"),
    )

    def get_kernel(self, module, case):
        return build(module, case, self.backend)

    def checker_inputs(self, case):
        return launch_inputs(case)


EXAMPLE = MlaDsv4Multishape()
