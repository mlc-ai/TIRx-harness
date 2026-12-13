# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MSA q16 two-tile validation matrices: metadata slot reuse, split merge, idle steps."""

from pathlib import Path
import sys
import types

import numpy as np
import tvm_ffi

from examples.example import Defect, Example, covering
from . import program
from tirx_kernels.msa import msa_decode_multishape as original



def case(label, batch, hkv, ctas, blocks, **options):
    """A configuration of the original's entry (prepare_data's keys: q16 two-tile, 16 query heads per KV head, top-16
    blocks of 128 tokens), the CTA count the kernel is built for, and the checker's selection option ``masked``."""
    return {"label": label, "batch_size": batch, "seqlen_q": 16, "seqlen_kv": blocks * 128, "num_qo_heads": 16 * hkv,
            "num_kv_heads": hkv, "topk": 16, "kv_layout": "flat", "q_dtype": "bfloat16", "kv_dtype": "bfloat16",
            "seed": 0, "ctas": ctas, **options}



# items5_ctas1: one CTA runs five items (the dynamic schedule's deepest reuse): both metadata slots and both Q
#   tiles used a third time, the four K/V stages 30 times.
# items3_ctas2_split: two CTAs, one item split into halves merged across CTAs.
# items3_ctas2_masked: selections that leave warps idle in some blocks, and an
#   item whose tokens select nothing.
# items16_ctas6: four KV heads, 16 items on six CTAs, four of them split.
# large_items7_ctas2_kv4096: the release row's per-CTA work (512 items on 148 CTAs: three or four items of 16
#   blocks, 68 split) on two CTAs: seven items, one split.
# Upstream checkers on the original: Racecheck reports the metadata slot race
# (change 1: the MMA warp reads union_meta while the loader rewrites it), and
# Synccheck, on every frontier with a split item, the merge deadlock (change
# 4: thread 0 resets the flag before the warpgroup's other warps observe it).
# Upstream Racecheck on the marker-erased program asks for review: a softmax
# warp rescales O in place (tcgen05.ld, then tcgen05.st to the same columns),
# which PTX's pipeline table orders (ld -> st, one warp, 9.7.18.6.2) and
# upstream's table of five pairings does not name.
PORT_LD_ST_REVIEW = {"racecheck-port": "review"}
ORIGINAL_SLOT_RACE = {"racecheck": "error", **PORT_LD_ST_REVIEW}
ORIGINAL_SLOT_RACE_AND_MERGE_DEADLOCK = {"racecheck": "error", "synccheck": "error", **PORT_LD_ST_REVIEW}
_CHECKER_CASES = (
    {**case("items5_ctas1", 5, 1, 1, 3), "expected_verdicts": {**ORIGINAL_SLOT_RACE, "synccheck": "clean"}},
    {**case("items3_ctas2_split", 3, 1, 2, 3), "expected_verdicts": ORIGINAL_SLOT_RACE_AND_MERGE_DEADLOCK},
    {**case("items3_ctas2_masked", 3, 1, 2, 3, masked=True), "expected_verdicts": ORIGINAL_SLOT_RACE_AND_MERGE_DEADLOCK},
    {**case("items16_ctas6", 4, 4, 6, 4), "expected_verdicts": ORIGINAL_SLOT_RACE_AND_MERGE_DEADLOCK},
)
_LARGE_CASES = (
    {**case("large_items7_ctas2_kv4096", 7, 1, 2, 32), "expected_verdicts": ORIGINAL_SLOT_RACE_AND_MERGE_DEADLOCK},
)
# The release row as it runs on 148 CTAs.
_PRESSURE_CASES = (
    {**case("pressure_mtp_bf16_b128_q16_kv4096_h64", 128, 4, 148, 32, seed=50),
     "upstream_not_run": "upstream Racecheck and Synccheck take hours at this size"},
)

_RELEASE = next(c for c in original.CONFIGS if c["label"] == "mtp_bf16_b128_q16_kv4096_h64")
_GPU_BENCH_CASES = (_RELEASE,)
# The configurations that route to q16_twotile (16 query tokens, 16 query heads per KV head, top-k 16, flat BF16):
# the release row alone, a benchmark row.
_Q16_CONFIGS = [c for c in original.CONFIGS if c["seqlen_q"] == 16 and c["num_qo_heads"] == 16 * c["num_kv_heads"]
                and c["topk"] == 16 and c["kv_layout"] == "flat" and c["kv_dtype"] == "bfloat16"]

_FAULT_CASES = (
    # The original's slot release: only the softmax threads arrive.
    {"label": "metadata_free_without_mma", "expected": {"items5_ctas1": {"verdict": "error"}}},
    {"label": "no_score_load_wait", "expected": {"items5_ctas1": {"verdict": "error"}}},
    {"label": "no_score_fence", "expected": {"items5_ctas1": {"verdict": "warning", "pattern": "accepted: W-tcgen"}}},
    {"label": "no_p_tail_fence", "expected": {"items5_ctas1": {"verdict": "warning", "pattern": "accepted: W-tcgen"}}},
    {"label": "no_output_fence", "expected": {"items5_ctas1": {"verdict": "warning", "pattern": "accepted: W-tcgen"}}},
    # The MMA warp's P-tail take without its tcgen05.fence::after_thread_sync (change 3, the waiting side).
    {"label": "no_p_tail_after_fence",
     "expected": {"items5_ctas1": {"verdict": "warning", "pattern": "accepted: W-tcgen"}}},
    # The loader rewrites a K/V stage without waiting for the MMA warp's release.
    {"label": "no_kv_empty_take", "expected": {"items5_ctas1": {"verdict": "error"}}},
    # A warpgroup's idle step (a block none of its tokens selects) no longer returns its S columns.
    {"label": "idle_without_scores", "expected": {"items3_ctas2_masked": {"verdict": "error"}}},
    {"label": "merge_without_acquire", "expected": {"items3_ctas2_split": {"verdict": "error"}}},
    # The original's merge: every thread of half 1 polls the flag, thread 0 resets it with no join (change 4).
    {"label": "merge_poll_all_threads", "expected": {"items3_ctas2_split": {"verdict": "error"}}},
)

_FAULT_WITNESSES = {}
_KEEP = []


_ENTRY_META = ("ctas", "masked")


def _aligned(shape, dtype):
    dtype = np.dtype(dtype)
    size = int(np.prod(shape))
    storage = np.zeros(size * dtype.itemsize + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset : offset + size * dtype.itemsize].view(dtype).reshape(shape)


def _frontier_data(config):
    """A frontier's Q, K, V (bf16 bits) and selections. Every token selects every
    block of its request up to 16; `masked` empties some selections."""
    batch, hkv = config["batch_size"], config["num_kv_heads"]
    blocks = config["seqlen_kv"] // 128
    hq, total_q, kv_len = 16 * hkv, batch * 16, blocks * 128
    total_k = batch * kv_len
    q = _aligned((total_q, hq, 128), np.uint16)
    q.fill(0x3F00)
    k = _aligned((total_k, hkv, 128), np.uint16)
    k.fill(0x3C80)
    k[::kv_len] = 0x4080
    v = _aligned((total_k, hkv, 128), np.uint16)
    v.fill(0x3E80)
    q2k = np.tile(np.arange(16, dtype=np.int32), (hkv, total_q, 1))
    q2k[q2k >= blocks] = -1
    if config.get("masked"):
        q2k[:, 14:16, :] = -1  # two tokens of the first request: a warp with no selection
        q2k[:, 16:32, 1:] = -1  # the second request selects one block
    return q, k, v, q2k


class MsaDecodeMultishape(Example):
    original, program = original, program
    small = _CHECKER_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = covering(_Q16_CONFIGS, covered=_CHECKER_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                        view=lambda c: {k: v for k, v in c.items() if k not in {"label", "expected_verdicts",
                                                                                 "upstream_not_run", *_ENTRY_META}})
    bench = _GPU_BENCH_CASES
    FAULTS = _FAULT_CASES
    # The original's defects the checker found (the port repairs them; records/msa_decode_multishape/plan.md).
    defects = (
        Defect('MMA warp reads metadata slot but never arrives on union_free', kind='sync', ptx='8.7.1', control='metadata_free_without_mma', upstream='racecheck'),
        Defect('no tcgen05.wait::ld before s_consumed arrive', kind='async', ptx='9.7.18.6.4.5', control='no_score_load_wait'),
        Defect('no tcgen05.fence::before_thread_sync before s_consumed', kind='tcgen05', ptx='9.7.18.6.4.4', control='no_score_fence'),
        Defect('no tcgen05.fence::before_thread_sync before p_ready_2', kind='tcgen05', ptx='9.7.18.6.4.4', control='no_p_tail_fence'),
        Defect('no tcgen05.fence::before_thread_sync before o_free', kind='tcgen05', ptx='9.7.18.6.4.4', control='no_output_fence'),
        Defect('no tcgen05.fence::after_thread_sync on S/P/O waiters', kind='tcgen05', ptx='9.7.18.6.4.4',
               control='no_p_tail_after_fence'),
        Defect('merge flag reset by thread 0 races 128-thread poll (deadlock)', kind='phase', ptx='', upstream='synccheck',
               control='merge_poll_all_threads'),
    )

    def kernel(self, config):
        batch, hkv = config["batch_size"], config["num_kv_heads"]
        if "ctas" in config:
            sms = config["ctas"]
        else:
            import torch

            sms = torch.cuda.get_device_properties(0).multi_processor_count
        return program.get_kernel(batch, hkv, sms)

    def checker_inputs(self, config):
        """The frontier's Q, K, V and selections (`_frontier_data`)."""
        from tirx_harness.numsim.cases import TensorMap

        batch, hkv, ctas = config["batch_size"], config["num_kv_heads"], config["ctas"]
        blocks = config["seqlen_kv"] // 128
        hq, total_q, kv_len = 16 * hkv, batch * 16, blocks * 128
        total_k = batch * kv_len

        def tensor_map(base, shape, strides, box):
            return TensorMap(base=base, dtype="bfloat16", global_shape=shape, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(shape), swizzle="128B").numpy()

        q, k, v, q2k = _frontier_data(config)
        _KEEP.append((q, k, v))  # the tensor maps point into them
        items = batch * hkv
        slots = max(items - (items // min(ctas, items)) * min(ctas, items), 1) * 2
        return {
            "q_map": tensor_map(q, (64, hq, total_q, 2), (256, hq * 256, 128), (64, 16, 8, 2)),
            "k_map": tensor_map(k, (64, total_k, hkv * 2), (hkv * 256, 128), (64, 128, 2)),
            "v_map": tensor_map(v, (64, total_k, hkv * 2), (hkv * 256, 128), (64, 128, 2)),
            "out": _aligned((total_q * hq * 128,), np.uint16),
            "q2k": q2k.reshape(-1),
            "cu_k": np.arange(batch + 1, dtype=np.int32) * kv_len,
            "sched": np.zeros(2, np.int32),
            "mrg_o": _aligned((slots * 128 * 128,), np.float32),
            "mrg_ml": _aligned((slots * 2 * 128,), np.float32),
            "mrg_ctl": np.zeros(slots * 2, np.int32),
            "scale_log2": np.float32(128**-0.5 * original.LOG2E),
        }

    def checker_options(self, config):
        return {}

    def fault_kernel(self, fault, config):
        """Trace one transient source mutant without changing ``program.py``.

        Each edit names consecutive source lines by their text without indentation
        and replaces them with lines indented as the first of them.
        """
        lines = Path(program.__file__).read_text().split("\n")
        label = fault["label"]
        edits = []

        def replace(old, new=()):
            old = [line.strip() for line in old]
            starts = [i for i in range(len(lines) - len(old) + 1)
                      if all(lines[i + k].strip() == old[k] for k in range(len(old)))]
            if len(starts) != 1:
                raise RuntimeError(f"{label}: expected 1 source match, found {len(starts)}: {old!r}")
            i = starts[0]
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            lines[i : i + len(old)] = [indent + line for line in new]
            edits.append({"before": old, "after": list(new)})

        if label == "metadata_free_without_mma":
            replace(["union_free.init(256 + 32)"], ["union_free.init(256)"])
            replace(["mk.give(meta_free, it_m, at=(slot_m,), owns=(",
                     "R(union_meta[slot_m * 8 : slot_m * 8 + 1]),",
                     "R(output_lane_masks[slot_m : slot_m + 1, :, :, :]),",
                     "))"])
        elif label == "no_score_load_wait":
            replace(["txl.ptx.tcgen05.wait__ld.sync.aligned()", "txl.ptx.tcgen05.fence__before_thread_sync()", "give_scores()"],
                    ["txl.ptx.tcgen05.fence__before_thread_sync()", "give_scores()"])
        elif label == "no_score_fence":
            replace(["txl.ptx.tcgen05.fence__before_thread_sync()", "give_scores()"], ["give_scores()"])
        elif label == "no_p_tail_fence":
            replace(["txl.ptx.tcgen05.fence__before_thread_sync()  # change 3", "give_p_tail()"], ["give_p_tail()"])
        elif label == "no_output_fence":
            replace(["txl.ptx.tcgen05.wait__ld.sync.aligned()", "txl.ptx.tcgen05.fence__before_thread_sync()  # change 3"],
                    ["txl.ptx.tcgen05.wait__ld.sync.aligned()"])
        elif label == "no_p_tail_after_fence":
            replace(["mk.take(p_tail, gstep_m * N_TILES + i_q, at=(i_q, tmem_epoch.phase),",
                     "owns=tm((1 - i_q) * MMA_N + MMA_N // 2 + K_SPLIT // 2, (BLK_N - K_SPLIT) // 2))",
                     "txl.ptx.tcgen05.fence__after_thread_sync()"],
                    ["mk.take(p_tail, gstep_m * N_TILES + i_q, at=(i_q, tmem_epoch.phase),",
                     "        owns=tm((1 - i_q) * MMA_N + MMA_N // 2 + K_SPLIT // 2, (BLK_N - K_SPLIT) // 2))"])
        elif label == "no_kv_empty_take":
            replace(["mk.take(kv_empty, kv_seq - KV_DEPTH, at=(kv_pipe.stage, kv_pipe.phase),",
                     "owns=W(k_smem[kv_pipe.stage]))"])
        elif label == "idle_without_scores":
            replace(["def idle_body():", "give_scores()"], ["def idle_body():"])
        elif label == "merge_poll_all_threads":
            replace(['with mk.task("merge", (it_x, warp_cta)):',
                     "# Change 4: thread 0 acquires the partial and relays it at a",
                     "# warpgroup join; the flag is reset after that join.",
                     "with txl.if_(tid_in_wg == 0), txl.then_():",
                     "mk.take(merge, merge_slot, at=(ctl_base + 1, 1), owns=merge_whole(R, merge_slot))",
                     "mk.give(relay, merge_slot, at=(1 + wg_id,),",
                     "owns=merge_whole(R, merge_slot, txl.Select(tid_in_wg == 0, 1, 0)))",
                     'with mk.task("merge_after", (it_x, warp_cta)):',
                     "mk.take(relay, merge_slot, at=(1 + wg_id,), owns=merge_piece(R, merge_slot, tid_in_wg))"],
                    ['with mk.task("merge_after", (it_x, warp_cta)):',
                     "    mk.take(merge, merge_slot, at=(ctl_base + 1, 1), owns=merge_piece(R, merge_slot, tid_in_wg))"])
        elif label == "merge_without_acquire":
            replace(["with txl.if_(tid_in_wg == 0), txl.then_():",
                     "mk.take(merge, merge_slot, at=(ctl_base + 1, 1), owns=merge_whole(R, merge_slot))"])
        else:
            raise ValueError(f"unknown fault: {label}")
        source = "\n".join(lines)

        module_name = f"examples.msa_decode_multishape.frontier_{label}"
        mutant = types.ModuleType(module_name)
        mutant.__file__ = str(program.__file__)
        mutant.__package__ = "examples.msa_decode_multishape"
        sys.modules[module_name] = mutant
        exec(compile(source, str(program.__file__), "exec", dont_inherit=True), mutant.__dict__)
        mutated = mutant.get_kernel(config["batch_size"], config["num_kv_heads"], config["ctas"])
        _FAULT_WITNESSES[id(mutated)] = edits
        return mutated

    def fault_witness(self, fault, config, baseline, mutated):
        edits = _FAULT_WITNESSES.pop(id(mutated), None)
        changed = not tvm_ffi.structural_equal(baseline, mutated)
        return {"kind": "source_patch_and_structural_change", "edits": edits,
                "structural_changed": changed, "passed": bool(edits) and changed}


EXAMPLE = MsaDecodeMultishape()
