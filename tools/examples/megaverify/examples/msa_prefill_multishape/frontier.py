# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the MSA sparse-attention prefill (union route; prep, main and combine of the reverse
route); see records/msa_prefill_multishape/plan.md."""

from __future__ import annotations

import ctypes

import ml_dtypes
import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from examples.support import aligned_zeros
from . import program
from tirx_kernels.msa import msa_prefill_multishape as original

HEAD_DIM, BLK_N, BLK_M = original.HEAD_DIM, original.BLK_N, original.BLK_M
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run", "sms", "blank_tokens", "rising"}
_ENTRY = ("batch_size", "seqlen_q", "seqlen_kv", "num_qo_heads", "num_kv_heads", "topk", "kv_layout", "kv_dtype",
          "seed")


def ceildiv(a, b):
    return (a + b - 1) // b


def case(label, *, sms=148, blank_tokens=0, rising=False, **config):
    """A configuration of the original's entry (``prepare_data``'s keys) and ``sms``, the SM count the launch is built
    for (``setup``'s ``multi_processor_count``). ``blank_tokens``: the first tokens of the batch select no block (the
    selections the entry accepts; ``prepare_data`` draws at least one per token). ``rising``: flat K whose scores
    rise by 96 per block toward the sequence's start (Q all ones), so the union kernel, which visits blocks from the
    last, rescales O at every block."""
    resolved = original._config(**{k: v for k, v in config.items()})
    return {"label": label, **resolved, "sms": sms, "blank_tokens": blank_tokens, "rising": rising}


def _entry(config):
    return {key: config[key] for key in _ENTRY}


def derive(config):
    """What ``setup`` derives from the tensors' shapes: the route and every factory argument."""
    batch, seqlen_q, seqlen_kv = config["batch_size"], config["seqlen_q"], config["seqlen_kv"]
    hq, hkv, topk = config["num_qo_heads"], config["num_kv_heads"], config["topk"]
    paged = config["kv_layout"] == "paged"
    kv_fp8 = config["kv_dtype"] == "float8_e4m3fn"
    total_q, total_k = batch * seqlen_q, batch * seqlen_kv
    pages_per_seq = ceildiv(seqlen_kv, BLK_N)
    # setup: the page table's width, else the blocks of the flat K tensor (every sequence's).
    selectable = pages_per_seq if paged else ceildiv(total_k, BLK_N)
    route = "union" if topk / max(selectable, 1) >= original.DENSITY_THRESHOLD else "reverse"
    d = dict(route=route, batch=batch, total_q=total_q, total_k=total_k, hq=hq, hkv=hkv, topk=topk, paged=paged,
             kv_fp8=kv_fp8, gqa=hq // hkv, num_sms=config["sms"], pages_per_seq=pages_per_seq)
    if route == "union":
        d["max_blocks"] = selectable
        d["mask_words"] = max(1, ceildiv(selectable, 32))
        d["max_pages"] = pages_per_seq if paged else 1
        d["kv_depth"] = 3 if kv_fp8 else 4
    else:
        d["nblk"] = selectable
        d["max_pages"] = pages_per_seq if paged else 1
        d["cap"] = ceildiv(total_q, 32) * 32
        d["nitems"] = hkv * batch * selectable
        d["num_chunks"] = ceildiv(total_q, original.PREP_THREADS)
        d["item_batch"] = 10 if kv_fp8 else original.BATCH
        d["combine_rows"] = 16 if topk == 8 else 32
        d["combine_ctas"] = ceildiv(total_q * hq, d["combine_rows"])
        d["tma_combine"] = topk in (4, 8)
        d["max_batches"] = ceildiv(hkv * total_q * topk, BLK_M // d["gqa"]) + d["nitems"]
    return d


def build(module, config, backend_config):
    """``setup``'s kernels for ``config``, from ``module`` (the original or the program): the union kernel, or the
    reverse route's (prep, main, combine) launch sequence."""
    d = derive(config)
    if d["route"] == "union":
        return module.make_union_kernel(
            total_q=d["total_q"], hq=d["hq"], hkv=d["hkv"], topk=d["topk"], mask_words=d["mask_words"],
            paged=d["paged"], max_pages=d["max_pages"], kv_fp8=d["kv_fp8"], num_ctas=d["num_sms"],
            kv_depth=d["kv_depth"], backend_config=backend_config).func
    prep = module.make_prep_kernel(
        total_q=d["total_q"], hq=d["hq"], hkv=d["hkv"], topk=d["topk"], nblk=d["nblk"], cap=d["cap"],
        num_seqs=d["batch"], paged=d["paged"], num_chunks=d["num_chunks"], item_batch=d["item_batch"],
        num_ctas_main=d["num_sms"], backend_config=backend_config).func
    main = module.make_main_kernel(
        total_q=d["total_q"], hq=d["hq"], hkv=d["hkv"], topk=d["topk"], nblk=d["nblk"], cap=d["cap"],
        num_seqs=d["batch"], paged=d["paged"], max_pages=d["max_pages"], kv_fp8=d["kv_fp8"], num_ctas=d["num_sms"],
        compact_s2f6=False, fused_combine=original.FUSED_COMBINE, backend_config=backend_config).func
    factory = module.make_combine_kernel_tma if d["tma_combine"] else module.make_combine_kernel
    options = {"compact_s2f6": False} if d["tma_combine"] else {}
    combine = factory(total_q=d["total_q"], hq=d["hq"], hkv=d["hkv"], topk=d["topk"], num_ctas=d["combine_ctas"],
                      backend_config=backend_config, **options).func
    return prep, main, combine


# ---------------------------------------------------------------------------------------------------------------
# Inputs: prepare_data's tensors, drawn in numpy (bf16 / fp8 bit patterns), and setup's buffers and TensorMaps.
# ---------------------------------------------------------------------------------------------------------------
def _q2k(rng, batch, seqlen_q, seqlen_kv, hkv, topk):
    """``_make_q2k_indices``: per (token, kv head) a sorted random subset of the blocks the token may see under
    bottom-right causal masking, padded with -1."""
    total_q = batch * seqlen_q
    out = np.full((hkv, total_q, topk), -1, np.int32)
    offset = seqlen_kv - seqlen_q
    for row in range(total_q):
        visible = ceildiv(offset + row % seqlen_q + 1, BLK_N)
        for h in range(hkv):
            chosen = np.sort(rng.permutation(visible)[: min(topk, visible)])
            out[h, row, : chosen.size] = chosen
    return out


def _bits(values, dtype):
    if dtype == "float8_e4m3fn":
        return values.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return values.astype(ml_dtypes.bfloat16).view(np.uint16)


def _zeros(shape, dtype):
    """A zeroed array whose allocation starts 128-byte aligned (TensorMap bases, vector accesses): the checker
    places an array by its owning allocation, so the aligned view must own its bytes."""
    view = aligned_zeros(shape, dtype)
    owner = (ctypes.c_uint8 * max(view.nbytes, 1)).from_address(view.ctypes.data)
    owner._keep = view
    return np.ctypeslib.as_array(owner)[: view.nbytes].view(view.dtype).reshape(shape)


def _aligned(values):
    out = _zeros(values.shape, values.dtype)
    out[...] = values
    return out


def _tensor_map(base, dtype, dims, strides, box):
    """``original._encode``: element strides 1, no interleave, 128-byte swizzle, out-of-bound elements zero."""
    from tirx_harness.numsim.cases import TensorMap

    return TensorMap(base=base, dtype=dtype, global_shape=dims, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(dims), swizzle="128B", fill_mode="none").numpy()


def tensors(config):
    """``prepare_data``'s tensors as numpy arrays (q, k, v bit patterns; paged K/V in reverse-ordered pages)."""
    rng = np.random.default_rng(1000 + config["seed"])
    batch, seqlen_q, seqlen_kv = config["batch_size"], config["seqlen_q"], config["seqlen_kv"]
    hq, hkv, topk = config["num_qo_heads"], config["num_kv_heads"], config["topk"]
    total_q, total_k = batch * seqlen_q, batch * seqlen_kv
    kv_dtype = config["kv_dtype"]
    q = _bits((rng.standard_normal((total_q, hq, HEAD_DIM), np.float32) / 3), "bfloat16")
    k = _bits((rng.standard_normal((total_k, hkv, HEAD_DIM), np.float32) / 3), kv_dtype)
    if config.get("rising"):
        q = _bits(np.ones((total_q, hq, HEAD_DIM), np.float32), "bfloat16")
        blocks = ceildiv(seqlen_kv, BLK_N)
        level = 0.75 * (blocks - (np.arange(seqlen_kv) // BLK_N))
        k = _bits(np.broadcast_to(np.tile(level, batch)[:, None, None], (total_k, hkv, HEAD_DIM)).copy(), kv_dtype)
    v = _bits((rng.standard_normal((total_k, hkv, HEAD_DIM), np.float32) / 3), kv_dtype)
    q2k = _q2k(rng, batch, seqlen_q, seqlen_kv, hkv, topk)
    q2k[:, : config.get("blank_tokens", 0), :] = -1
    out = {"q": _aligned(q), "q2k": q2k,
           "cu_q": np.arange(0, total_q + 1, seqlen_q, dtype=np.int32),
           "cu_k": np.arange(0, total_k + 1, seqlen_kv, dtype=np.int32), "page_table": None, "seqused": None}
    if config["kv_layout"] == "paged":
        pages = ceildiv(seqlen_kv, BLK_N)
        total_pages = batch * pages

        def to_pages(x):
            padded = np.zeros((batch, pages * BLK_N, hkv, HEAD_DIM), x.dtype)
            padded[:, :seqlen_kv] = x.reshape(batch, seqlen_kv, hkv, HEAD_DIM)
            paged = padded.reshape(batch, pages, BLK_N, hkv, HEAD_DIM).transpose(0, 1, 3, 2, 4)
            return paged.reshape(total_pages, hkv, BLK_N, HEAD_DIM)[::-1].copy()

        k, v = to_pages(k), to_pages(v)
        out["page_table"] = np.arange(total_pages - 1, -1, -1, dtype=np.int32).reshape(batch, pages)
        out["seqused"] = np.full(batch, seqlen_kv, np.int32)
        out["cu_k"] = None
    out["k"], out["v"] = _aligned(k), _aligned(v)
    return out


def _kv_maps(t, d):
    k, v, hkv = t["k"], t["v"], d["hkv"]
    rows = k.shape[0]
    if d["kv_fp8"]:
        dtype = "float8_e4m3fn"
        if d["paged"]:
            dims, strides, box = (HEAD_DIM, BLK_N, hkv, rows), (HEAD_DIM, BLK_N * HEAD_DIM, hkv * BLK_N * HEAD_DIM), (
                HEAD_DIM, BLK_N, 1, 1)
        else:
            dims, strides, box = (HEAD_DIM, rows, hkv), (hkv * HEAD_DIM, HEAD_DIM), (HEAD_DIM, BLK_N, 1)
    else:
        dtype = "bfloat16"
        if d["paged"]:
            dims = (HEAD_DIM // 2, BLK_N, 2, hkv, rows)
            strides = (HEAD_DIM * 2, HEAD_DIM, BLK_N * HEAD_DIM * 2, hkv * BLK_N * HEAD_DIM * 2)
            box = (HEAD_DIM // 2, BLK_N, 2, 1, 1)
        else:
            dims, strides, box = (HEAD_DIM // 2, rows, hkv * 2), (hkv * HEAD_DIM * 2, HEAD_DIM), (HEAD_DIM // 2, BLK_N, 2)
    return _tensor_map(k, dtype, dims, strides, box), _tensor_map(v, dtype, dims, strides, box)


def launch_inputs(config, t=None):
    """The arguments of each launch ``setup`` makes, by parameter name (one dict per launch of the reverse route;
    the launches share the intermediate arrays)."""
    d = derive(config)
    t = tensors(config) if t is None else t
    total_q, hq, hkv, gqa, topk = d["total_q"], d["hq"], d["hkv"], d["gqa"], d["topk"]
    scale_log2 = np.float32(HEAD_DIM**-0.5 * original.LOG2E)
    dummy = np.zeros(4, np.int32)
    out = _zeros((total_q * hq * HEAD_DIM // 2,), np.int32)
    q2k = t["q2k"].reshape(-1)
    cu_k = t["cu_k"] if t["cu_k"] is not None else dummy
    page_table = t["page_table"].reshape(-1) if d["paged"] else dummy
    seqused = t["seqused"] if d["paged"] else dummy
    k_map, v_map = _kv_maps(t, d)
    if d["route"] == "union":
        tok = BLK_M // gqa
        dims, strides, box = (HEAD_DIM // 2, hq, total_q, 2), (HEAD_DIM * 2, hq * HEAD_DIM * 2, HEAD_DIM), (
            HEAD_DIM // 2, gqa, tok, 2)
        return {"q_map": _tensor_map(t["q"], "bfloat16", dims, strides, box), "k_map": k_map, "v_map": v_map,
                "o_map": _tensor_map(out, "bfloat16", dims, strides, box), "out": out, "q2k": q2k,
                "cu_q": t["cu_q"], "cu_k": cu_k, "page_table": page_table, "seqused": seqused,
                "sched": np.zeros(2, np.int32), "scale_log2": scale_log2, "num_seqs": np.int32(d["batch"])}
    nitems, cap = d["nitems"], d["cap"]
    shared = {
        "cursor": np.zeros(nitems, np.int32), "edge_table": np.zeros(nitems * cap, np.int32),
        "deg": np.zeros(hkv * total_q, np.int32), "arrivals": np.zeros(hkv * total_q, np.int32),
        "plan": np.zeros(8, np.int32), "batch_tab": np.zeros(d["max_batches"] * 12, np.int32),
    }
    o_part = _zeros((total_q * hq * topk * HEAD_DIM // 2,), np.int32)
    parts = {"q_part": np.zeros(total_q * hq * topk, np.int32), "m_part": np.zeros(total_q * hq * topk, np.float32),
             "l_part": np.zeros(total_q * hq * topk, np.float32)}
    prep = {"q2k": q2k, "cu_q": t["cu_q"], "cu_k": cu_k, "seqused": seqused, "out": out, **shared}
    q_map = _tensor_map(t["q"], "bfloat16", (HEAD_DIM, hq * total_q), (HEAD_DIM * 2,), (HEAD_DIM // 2, gqa))
    main = {"q_map": q_map, "k_map": k_map, "v_map": v_map, "out": out, "q_raw": t["q"].view(np.int32).reshape(-1),
            "cu_q": t["cu_q"], "cu_k": cu_k, "page_table": page_table, "seqused": seqused, "o_part": o_part,
            "sched": np.zeros(2, np.int32), "scale_log2": scale_log2, **shared, **parts}
    if d["tma_combine"]:
        rows = total_q * hq
        part_map = _tensor_map(o_part, "bfloat16", (HEAD_DIM // 2, 2, topk, rows),
                               (HEAD_DIM, HEAD_DIM * 2, topk * HEAD_DIM * 2), (HEAD_DIM // 2, 2, topk, d["combine_rows"]))
        combine = {"part_map": part_map, "out": out, "deg": shared["deg"], **parts}
    else:
        combine = {"out": out, "deg": shared["deg"], "o_part": o_part, "m_part": parts["m_part"],
                   "l_part": parts["l_part"]}
    return [prep, main, combine]


def _bf16(**c):
    return {"kv_layout": "flat", "kv_dtype": "bfloat16", "seed": 0, **c}


# Small frontiers, on one or two SMs: a CTA runs many union tasks or reverse batches, so the metadata slots, the edge
# slots and the Q, K/V and staging rings are reused. Causal masking puts every task's or tile's queries on their
# blocks' diagonals; query counts not a multiple of a group or tile end in a partial one.
_SMALL = (
    # union: GQA 16 (16 tokens a task, 7 tasks on one CTA, the last a partial tile), tokens with no selection.
    case("union_g16", **_bf16(batch_size=1, seqlen_q=100, seqlen_kv=512, num_qo_heads=16, num_kv_heads=1, topk=4),
         sms=1, blank_tokens=3),
    # union: scores rising block by block (the visiting order), so every later block rescales O.
    case("union_rescale_g16", **_bf16(batch_size=1, seqlen_q=64, seqlen_kv=512, num_qo_heads=16, num_kv_heads=1,
                                       topk=4), sms=1, rising=True),
    # union on the 148-SM schedule, one KV block a task: 256 short tasks, a CTA runs one or two, so the two softmax
    # warpgroups stage tiles back to back (records/msa_prefill_multishape/plan.md, difference 5).
    case("union_short_tasks", **_bf16(batch_size=1, seqlen_q=1024, seqlen_kv=128, num_qo_heads=64, num_kv_heads=4,
                                       topk=4, seed=43), sms=148),
    # union: GQA 8, two kv heads, two sequences on two SMs.
    case("union_g8_b2", **_bf16(batch_size=2, seqlen_q=40, seqlen_kv=256, num_qo_heads=16, num_kv_heads=2, topk=4),
         sms=2),
    # union: paged, two kv heads, two sequences.
    case("union_paged_g8", **_bf16(batch_size=2, seqlen_q=70, seqlen_kv=384, num_qo_heads=16, num_kv_heads=2, topk=4,
                                    kv_layout="paged"), sms=2),
    # union: fp8 K/V (the staging ring, warps 8-11 expand).
    case("union_fp8_g16", **_bf16(batch_size=1, seqlen_q=40, seqlen_kv=512, num_qo_heads=16, num_kv_heads=1, topk=4,
                                   kv_dtype="float8_e4m3fn"), sms=1),
    # union: paged fp8, two sequences.
    case("union_fp8_paged", **_bf16(batch_size=2, seqlen_q=40, seqlen_kv=384, num_qo_heads=16, num_kv_heads=1, topk=4,
                                     kv_layout="paged", kv_dtype="float8_e4m3fn"), sms=1),
    # reverse: top-k 4 (TMA combine, 32 rows a CTA), GQA 16, tokens with no selection.
    case("reverse_g16_t4", **_bf16(batch_size=1, seqlen_q=40, seqlen_kv=2176, num_qo_heads=16, num_kv_heads=1,
                                    topk=4), sms=1, blank_tokens=2),
    # reverse: fp8 top-k 8 (the epilogue expands the blocks; TMA combine, 16 rows a CTA), two sequences.
    case("reverse_fp8_t8_b2", **_bf16(batch_size=2, seqlen_q=24, seqlen_kv=2176, num_qo_heads=16, num_kv_heads=1,
                                       topk=8, kv_dtype="float8_e4m3fn"), sms=1),
    # reverse: paged, GQA 4, two kv heads, two sequences, two SMs.
    case("reverse_paged_g4", **_bf16(batch_size=2, seqlen_q=70, seqlen_kv=2176, num_qo_heads=8, num_kv_heads=2, topk=4,
                                      kv_layout="paged"), sms=2),
    # reverse: paged fp8, GQA 8, two kv heads.
    case("reverse_fp8_paged_g8", **_bf16(batch_size=2, seqlen_q=60, seqlen_kv=2176, num_qo_heads=16, num_kv_heads=2,
                                          topk=4, kv_layout="paged", kv_dtype="float8_e4m3fn"), sms=2),
    # reverse: top-k 12 (the row combine).
    case("reverse_t12_rows", **_bf16(batch_size=1, seqlen_q=50, seqlen_kv=6400, num_qo_heads=16, num_kv_heads=1,
                                      topk=12), sms=1),
)

_BENCH = tuple({**c, "sms": 148, "blank_tokens": 0, "rising": False} for c in original.CONFIGS)


def _release(label, **changes):
    """A release row (``original.CONFIGS``) on 148 SMs, with ``changes``."""
    row = {k: v for k, v in next(c for c in original.CONFIGS if c["label"] == label).items() if k != "label"}
    return {**row, **changes}


# Large frontiers: the two reverse release rows as they run (148 SMs), and the union row's per-CTA work on fewer SMs:
# one kv head of its four (256 of its 1024 tasks, up to 32 blocks each) on 37 SMs, about seven tasks a CTA as on
# 148.
_LARGE = (
    case("large_union_q4096_sm37", **_release("flat_bf16_b1_q4096_kv4096_h64", num_qo_heads=16, num_kv_heads=1),
         sms=37),
    case("large_flat_fp8_b3_q1024_kv8192_h32", **_release("flat_fp8_b3_q1024_kv8192_h32")),
    case("large_paged_bf16_b3_q4096_kv8192_h8", **_release("paged_bf16_b3_q4096_kv8192_h8")),
)

# The union release row as it runs (148 SMs: 1024 tasks of up to 32 blocks).
_PRESSURE = (
    case("pressure_flat_bf16_b1_q4096_kv4096_h64", **_release("flat_bf16_b1_q4096_kv4096_h64")),
)

# Upstream Racecheck and Synccheck on the original and on the marker-erased program (each launch of the reverse
# route on the state the previous ones leave). Racecheck reports the fp8 expansion's missing proxy fence (records/msa_prefill_multishape/plan.md,
# difference 2) and, with Synccheck, the staged-output order (difference 5) on the original; the erased program is
# clean everywhere. Neither models the tcgen05 fences of difference 1.
_CLEAN = {"racecheck": "clean", "synccheck": "clean", "racecheck-port": "clean", "synccheck-port": "clean"}
_UPSTREAM = {
    "union_fp8_g16": {**_CLEAN, "racecheck": "error"},
    "union_fp8_paged": {**_CLEAN, "racecheck": "error"},
    "union_short_tasks": {**_CLEAN, "racecheck": "error", "synccheck": "error"},
    "large_union_q4096_sm37": {**_CLEAN, "synccheck": "error"},
    "pressure_flat_bf16_b1_q4096_kv4096_h64": {**_CLEAN, "synccheck": "error"},
    # Synccheck stops at its event limit (1M events a run) on the main kernel of the reverse release rows.
    "large_flat_fp8_b3_q1024_kv8192_h32": {**_CLEAN, "synccheck": "incomplete", "synccheck-port": "incomplete"},
    "large_paged_bf16_b3_q4096_kv8192_h8": {**_CLEAN, "synccheck": "incomplete", "synccheck-port": "incomplete"},
}
_SMALL = tuple({**c, "expected_verdicts": _UPSTREAM.get(c["label"], _CLEAN)} for c in _SMALL)
_LARGE = tuple({**c, "expected_verdicts": _UPSTREAM.get(c["label"], _CLEAN)} for c in _LARGE)
_PRESSURE = tuple({**c, "expected_verdicts": _UPSTREAM.get(c["label"], _CLEAN)} for c in _PRESSURE)
# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(original.CONFIGS, pairs=("kv_layout", "kv_dtype", "num_qo_heads", "topk"),
                     covered=_SMALL + _LARGE + _PRESSURE + _BENCH, view=_entry)

# Cost: each route along its sequence length (the union row's heads and top-k; the paged reverse row's).
_COST = tuple(
    {**case(f"cost_union_q{n}", **_release("flat_bf16_b1_q4096_kv4096_h64", seqlen_q=n, seqlen_kv=n)),
     "series": "union_seqlen", "size": n} for n in (256, 512, 1024)
) + tuple(
    {**case(f"cost_reverse_q{n}", **_release("paged_bf16_b3_q4096_kv8192_h8", seqlen_q=n)),
     "series": "reverse_seqlen_q", "size": n} for n in (1024, 2048, 4096)
)

_E = "error"
_U, _UF, _R, _RF = "union_g16", "union_fp8_g16", "reverse_g16_t4", "reverse_fp8_t8_b2"


def _drop(text, *frontiers, count=1):
    """A control that deletes ``text`` (a repair, a wait or a fence)."""
    return Fault(text, "", {f: _E for f in frontiers}, count=count)


def _swap(old, new, *frontiers, count=1):
    return Fault(old, new, {f: _E for f in frontiers}, count=count)


_FAULTS = {
    # ---- main: each repair undone (records/msa_prefill_multishape/plan.md, difference 1) ----
    "main_no_s_full_fence": warned(_drop("""                    # Port: S was written by the QK the commit tracks (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.cuda.iket.range_end(ws_tok[0])
""", _R), 'W-tcgen'),
    "main_no_s_empty_fence": warned(_drop("""                    # Port: the S loads are ordered before S is freed (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    s_empty.arrive(stage)
""".replace("                    s_empty.arrive(stage)\n", ""), _R), 'W-tcgen'),
    "main_no_p_full_fence": warned(_drop("""                    # Port: the P stores are ordered before P is published (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
""", _R), 'W-tcgen'),
    "main_no_pv_fence": warned(_drop("""                                # Port: P came from the softmax's tcgen05.st, the free O stage from the epilogue's
                                # tcgen05.ld (records/msa_prefill_multishape/plan.md).
                                txl.ptx.tcgen05.fence__after_thread_sync()
""", _R), 'W-tcgen'),
    # ---- main: each link's take (probe or wait) replaced by the bare test or wait ----
    "main_mma_edges_take": _swap("""                                with txl.if_(edges_taken != tq), txl.then_():
                                    mk.take(edges_ready_l, eslot, at=(eslot, (tq // ESLOTS) & 1),
                                            owns=edge_slot(eslot, R))
""", """                                with txl.if_(edges_taken != tq), txl.then_():
""", _R),
    "main_mma_q_full_take": _drop("""                                            mk.take(q_full_l, stage, at=(stage, par), owns=W(q_smem[stage]))
""", _R),
    "main_gather_q_empty_take": _drop("""                                mk.take(q_empty_l, stage, at=(stage, par), owns=W(q_smem[stage]))
""", _R),
    "main_load_edges_free_take": _drop("""                        mk.take(edges_free_l, eslot, at=(eslot, (t_seq // ESLOTS) & 1), owns=edge_slot(eslot, W))
""", _R),
    "main_epi_kv_issued_take": _drop("""                                        mk.take(kv_issued_l, s_, at=(s_, (conv_use // KV_STAGES) & 1),
                                                owns=kv_ring_stage(s_, 0))
""", _RF),
    "main_epi_kv_tma_take": _drop("""                                        mk.take(kv_tma_l, s_, at=(s_, (conv_use // KV_STAGES) & 1),
                                                owns=kv_ring_stage(s_, 1))
""", _RF),
    # ---- main: gives naming nothing ----
    "main_q_rows_not_given": _swap("""owns=W(q_bytes[row_byte : row_byte + GQA * (HEAD_DIM // 2) * F16_BYTES]))""",
                                   """owns=())""", _R),
    "main_kv_release_names_nothing": _swap("""mk.give(kv_empty_l, s_, at=(s_,), completion="tcgen05",
                                                            owns=kv_ring_stage(s_))""",
                                           """mk.give(kv_empty_l, s_, at=(s_,), completion="tcgen05",
                                                            owns=())""", _R),
    # ---- main: the original's own waits removed (a probe with the take that follows it) ----
    "main_no_s_empty_probe": Fault(("""                                    txl.assign(
                                        ready,
                                        txl.bitwise_and(ready, try_bar(s_empty, stage, par ^ 1)),
                                    )
""", """                                            mk.take(s_empty_l, stage, at=(stage, par), owns=tcols(stage * 256 + 64, 64))
"""), ("", ""), {_R: _E}),
    "main_no_row_max_barrier": _drop("""                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))
""", _R),
    # ---- main: memory declared short ----
    "main_short_partial_row": _swap(
        """W(o_part[pidx * pwords : pidx * pwords + txl.Select(has_mass, pwords, 0)]),""",
        """W(o_part[pidx * pwords : pidx * pwords + txl.Select(has_mass, pwords - 1, 0)]),""", _R),
    "main_short_q_rows": _swap("""                                                (q_row, q_row + GQA))))""",
                               """                                                (q_row, q_row + GQA - 1))))""", _R),
    # ---- PDL: main reads prep's cursor and edges without griddepcontrol.wait ----
    "main_no_pdl_wait": _swap("""        if USE_PDL:
            txl.ptx.griddepcontrol.launch_dependents()

        if USE_PDL:
            txl.ptx.griddepcontrol.wait()
""", """        if USE_PDL:
            txl.ptx.griddepcontrol.launch_dependents()
""", _R),
    # ---- prep and combine ----
    "prep_no_done_take": _drop("""            mk.take(done, 0, at=(2, N_PREP), owns=R(cursor[:]))
""", _R),
    "prep_short_out_rows": _swap("""W(out[token_rows : token_rows + txl.Select(tok_abs < TOTAL_Q, GQA * (HEAD_DIM // 2), 0)]),""",
                                 """W(out[token_rows : token_rows + txl.Select(tok_abs < TOTAL_Q, GQA * (HEAD_DIM // 2) - 1, 0)]),""",
                                 _R),
    "combine_short_out": _swap(
        """W(out[row * (HEAD_DIM // 2) + lane8 * 8 : row * (HEAD_DIM // 2) + lane8 * 8 + live * 8]),
        ))

        combine_task.__exit__""",
        """W(out[row * (HEAD_DIM // 2) + lane8 * 8 : row * (HEAD_DIM // 2) + lane8 * 8 + live * 7]),
        ))

        combine_task.__exit__""", _R),
    # ---- union: each repair undone (records/msa_prefill_multishape/plan.md, differences 1, 4) ----
    "union_no_s_ready_fence": warned(_drop("""                s_ready.wait(wg_id, score_epoch.phase)
                # Port: S was written by the QK the commit tracks (records/msa_prefill_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
""".replace("                s_ready.wait(wg_id, score_epoch.phase)\n", ""), _U), 'W-tcgen'),
    "union_no_s_consumed_fence": warned(_drop("""                # Port: the S loads are ordered before S is freed (records/msa_prefill_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                s_consumed.arrive(wg_id)
""".replace("                s_consumed.arrive(wg_id)\n", ""), _U), 'W-tcgen'),
    "union_no_qk_fence": warned(_drop("""                                    # Port: S is free once the softmax's tcgen05.ld completed (records/msa_prefill_multishape/plan.md).
                                    txl.ptx.tcgen05.fence__after_thread_sync()
""", _U), 'W-tcgen'),
    "union_no_rescale_fence": warned(_drop("""                        # Port: O was written by the PV the commit tracks (records/msa_prefill_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        rescale_o_rows(acc_scale)
""".replace("                        rescale_o_rows(acc_scale)\n", ""), "union_rescale_g16"), 'W-tcgen'),
    "union_no_p_head_fence": warned(_drop("""                        # Port: P's head and the rescaled O are ordered before they are published (records/msa_prefill_multishape/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
""", _U), 'W-tcgen'),
    "union_no_staging_wait": _drop("""                    # Repair: the previous tile is staged before this one waits for its store (records/msa_prefill_multishape/plan.md, difference
                    # 5); one parity bit then names one phase of o_smem_free.
                    mk.take(staged_l, seq_x - 1, at=(0, (seq_x + 1) & 1), owns=())
""", "union_short_tasks"),
    # The original's form: union_free counts 320 and warps 8-11 do not arrive.
    "union_expand_no_union_free": Fault(
        ("""                            # Port: the block count back to the slot's reuse (records/msa_prefill_multishape/plan.md, difference 4).
                            mk.give(union_free_l, slot_t, at=(slot_t,), owns=block_count)
""", """        union_free.init(256 + 32 + 32 + (128 if kv_fp8 else 0))"""),
        ("", """        union_free.init(256 + 32 + 32)"""), {_UF: _E}),
    # ---- union: each link's take replaced by the bare wait ----
    "union_mma_union_ready_bare": _swap(
        """mk.take(union_ready_l, slot_m, at=(slot_m, (it_m >> 1) & 1), owns=meta_slot(slot_m, R))""",
        """union_ready.wait(slot_m, (it_m >> 1) & 1)""", _U),
    "union_load_union_free_bare": _swap(
        """                                    mk.take(union_free_l, slot, at=(slot, ((it >> 1) + 1) & 1), owns=meta_slot(slot, W))
                                    union_token""",
        """                                    union_free.wait(slot, ((it >> 1) + 1) & 1)
                                    union_token""", _U),
    "union_mma_q_full_bare": _swap("""mk.take(q_full_l, i_q, at=(i_q, q_epoch.phase), owns=W(q_smem[i_q]))""",
                                   """q_load.full.wait(i_q, q_epoch.phase)""", _U),
    "union_load_kv_empty_bare": _swap("""                                            mk.take(kv_empty_l, kv_pipe.stage, at=(kv_pipe.stage, kv_pipe.phase),
                                                    owns=W(k_smem[kv_pipe.stage]))
                                            with txl.if_(elected()), txl.then_():""",
                                      """                                            kv_load.empty.wait(kv_pipe.stage, kv_pipe.phase)
                                            with txl.if_(elected()), txl.then_():""", _U),
    "union_load_stg_empty_bare": _swap("""mk.take(stg_empty_l, stg_pipe.stage, at=(stg_pipe.stage, stg_pipe.phase),
                                                    owns=W(stg_smem[stg_pipe.stage]))""",
                                       """stg_load.empty.wait(stg_pipe.stage, stg_pipe.phase)""", _UF),
    "union_expand_stg_full_bare": _swap("""                                mk.take(stg_full_l, stg_pipe.stage, at=(stg_pipe.stage, stg_pipe.phase),
                                        owns=W(stg_smem[stg_pipe.stage]))""",
                                        """                                stg_load.full.wait(stg_pipe.stage, stg_pipe.phase)""", _UF),
    # ---- union: the takes of the original's own waits removed ----
    "union_no_o_staged_wait": _drop("""                            mk.take(staged_l, seq_s, at=(0, seq_s & 1), owns=W(o_smem))
""", _U),
    "union_no_store_read_wait": _swap("""                                txl.ptx.cp.async_.bulk.wait_group.read(0)
""", """                                pass
""", _U),
    "union_no_s_consumed_wait": _drop("""                                    mk.take(s_free_l, gstep_m * N_TILES + i_q, at=(i_q, gstep_m & 1), owns=tcols(
                                        i_q * MMA_N, txl.Select(txl.And(i_q == 0, n == 0), MMA_N, MMA_N // 2)))
""", _U),
    # ---- union: memory declared short ----
    "union_short_out_row": _swap("""mk.take(launcher, it_x, owns=W(out[out_base : out_base + HEAD_DIM // 2]))""",
                                 """mk.take(launcher, it_x, owns=W(out[out_base : out_base + HEAD_DIM // 2 - 1]))""", _U),
    "union_short_q_box": _swap("""                                                (q_row0, q_row0 + TOK_PER_TILE), (0, 2))))""",
                               """                                                (q_row0, q_row0 + TOK_PER_TILE - 1), (0, 2))))""", _U),
}

_BACKEND = {"cuda": {"arch": "sm_100a",
                     "ptxas": ["-v", "--warn-on-local-memory-usage", "--register-usage-level=6"]}}


class MsaPrefillMultishape(Example):
    original, program = original, program
    backend = _BACKEND
    meta = frozenset({"sms", "blank_tokens", "rising"})
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    cost = _COST
    bench = _BENCH
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/msa_prefill_multishape/plan.md).
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that hand over S, P and O (main, union)",
               kind="tcgen05", ptx="9.7.17.6.4", control="main_no_s_full_fence"),
        Defect("no tcgen05.fence::before_thread_sync before the arrives that free S and O and publish P (main, union)",
               kind="tcgen05", ptx="9.7.17.6.4", control="main_no_s_empty_fence"),
        Defect("union: warpgroup 1 may stage its O tile while the TMA store of its previous tile still reads o_smem "
               "(one parity bit, two writers)", kind="phase", ptx="9.7.9.26.1", control="union_no_staging_wait"),
    )

    def get_kernel(self, module, case):
        return build(module, case, self.backend)

    def fault_kernel(self, fault, case):
        """A control whose ``old`` and ``new`` are tuples edits several places, each exactly once."""
        f = self.faults[fault["label"]]
        if not isinstance(f.old, tuple):
            return super().fault_kernel(fault, case)
        source = self.source.read_text()
        for old, new in zip(f.old, f.new):
            if source.count(old) != 1:
                raise RuntimeError(f"{fault['label']}: expected 1 source match, found {source.count(old)}")
            source = source.replace(old, new)
        mutated = self.get_kernel(self.load_program(source, fault["label"]), case)
        self._witnesses[id(mutated)] = [{"before": old, "after": new, "matches": 1} for old, new in zip(f.old, f.new)]
        return mutated

    def checker_inputs(self, case):
        return launch_inputs(case)


EXAMPLE = MsaPrefillMultishape()
