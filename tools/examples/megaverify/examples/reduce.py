# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The two-stage reduction of the user guide: C[r] = sum_k A[r, k], in two kinds of task.

partial_sum (i, j) sums the 32 x 32 tile A[i, j] row by row into B[i, j]; final_sum i adds up the four partial
sums of row block i. A global counter per row block hands B from the first stage to the second.

The original has two bugs: partial_sum hands B on before all its threads wrote it (race), and it sums 31 of the
32 columns of its tile (value).

    python examples/reduce.py                              # the original: the race
    python examples/reduce.py --fix race                   # the race fixed: the value
    python examples/reduce.py --fix race value             # both fixed: clean
    python examples/reduce.py --fix race value --count 3   # the counter waits for three of the four partial sums
"""
import argparse

import numpy as np
import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check import check
from tirx_harness.megaverify.permission import R, W

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=4)
parser.add_argument("--fix", nargs="*", choices=("race", "value"), default=())
args = parser.parse_args()

N = 2                                   # row blocks of 32 rows; A is (32 N) x 128, four 32-column tiles per row block


@txl.kernel()
def reduce(A: txl.Tensor((32 * N, 128), "float32"), B: txl.Tensor((32 * N, 4), "float32"),
           C: txl.Tensor((32 * N,), "float32"), cnt: txl.Tensor((N,), "uint32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=5 * N, block=32),
                     backend_config={"cuda": {"arch": "sm_100a"}})
    t, tid = txl.cta_id(), txl.thread_id()
    acc, v = txl.local_scalar("float32"), txl.local_scalar("float32")

    def partial_sum_ref(item, taken, scalars):       # B[i, j] = A[i, j].sum(1)
        return {B: [taken[A][0].sum(1, keepdims=True)]}

    def final_sum_ref(item, taken, scalars):         # C[i] = B[i, :].sum(1)
        return {C: [taken[B][0].sum(1)]}

    launch = mk.link()                                   # the kernel's inputs and outputs
    done = mk.link(mk.contracts.Counter, cnt)            # cnt[i]: red.add.release / ld.acquire poll
    for i in range(N):
        mk.give(done, -1 - i, at=(i, 0), owns=(), completion="init")   # the host zeroes cnt

    with txl.if_(t < 4 * N), txl.then_():                # stage 1: partial sums
        i, j = t // 4, t % 4
        tile = A[32 * i:32 * i + 32, 32 * j:32 * j + 32]  # A[i, j]
        part = B[32 * i:32 * i + 32, j:j + 1]             # B[i, j]
        with mk.task("partial_sum", (i, j), ref=partial_sum_ref, tol=(1e-5, 1e-6)):
            mk.take(launch, t, owns=(R(tile), W(part)))
            r = 32 * i + tid
            txl.assign(acc, txl.float32(0.0))
            with txl.serial(32 if "value" in args.fix else 31) as k:
                txl.ptx["ld.global.f32"](v, A.ptr_to([r, 32 * j + k]))
                txl.assign(acc, acc + v)
            txl.ptx["st.global.f32"](B.ptr_to([r, j]), acc)
            if "race" in args.fix:
                txl.cuda.cta_sync()                      # every thread's write of B before the give
            with txl.if_(tid == 0), txl.then_():
                mk.give(done, i, at=(i, args.count), owns=W(part))      # red.add.release on cnt[i]
            mk.give(launch, t, owns=R(tile))

    with txl.if_(t >= 4 * N), txl.then_():               # stage 2: final sums
        i = t - 4 * N
        parts = B[32 * i:32 * i + 32, :]                  # B[i, :]
        out = C[32 * i:32 * i + 32]                       # C[i]
        with mk.task("final_sum", i, ref=final_sum_ref, tol=(1e-5, 1e-6)):
            with txl.if_(tid == 0), txl.then_():
                mk.take(done, i, at=(i, args.count), owns=R(parts))     # poll cnt[i] with acquire
            txl.cuda.cta_sync()                          # the other threads read B after thread 0's poll
            mk.take(launch, t, owns=W(out))
            r = 32 * i + tid
            txl.assign(acc, txl.float32(0.0))
            with txl.serial(4) as k:
                txl.ptx["ld.global.f32"](v, B.ptr_to([r, k]))
                txl.assign(acc, acc + v)
            txl.ptx["st.global.f32"](C.ptr_to([r]), acc)
            txl.cuda.cta_sync()
            mk.give(launch, t, owns=(R(parts), W(out)))

rng = np.random.default_rng(0)
inputs = {"A": rng.standard_normal((32 * N, 128), dtype=np.float32), "B": np.zeros((32 * N, 4), np.float32),
          "C": np.zeros(32 * N, np.float32), "cnt": np.zeros(N, np.uint32)}
report = check(reduce.func, inputs, max_workers=1)
report.print()
