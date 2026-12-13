# MegaVerify examples

The example kernels of [MegaVerify](../../../docs/components/tools.md#megaverify), the correctness checker for GPU kernels in TIRx Harness
(`tirx_harness.megaverify`): 97 kernels written in TIRx and decomposed into tasks and
links, each with its check configurations, its fault controls and its GPU test against a reference.

MegaVerify checks a kernel on given inputs. If the kernel passes on an input, it has no data race or deadlock in
any execution order on that input. On these kernels it found 50 bugs in the original code of 50 of them.

## Installation

MegaVerify runs on the CPU; no GPU is needed. It requires Linux, Python 3.12 or 3.13, and a Rust toolchain.
The examples are in this checkout of TIRx Harness, under `tools/examples/megaverify`; they are not part of the
`tirx-harness` package. Their originals are the kernels of TIRx-kernels at commit `14c672d`, newer than the
`tirx-kernels` release TIRx Harness depends on. Install TIRx Harness from the checkout, then that commit of
TIRx-kernels in place of the release, and run the tools from this directory:

```bash
git clone https://github.com/mlc-ai/TIRx-harness.git
cd TIRx-harness
python -m pip install .
python -m pip install "tirx-kernels @ git+https://github.com/mlc-ai/TIRx-kernels.git@14c672dbbf038dcaee001e1777ae888cf7b78277"
cd tools/examples/megaverify
```

## Quick start

Check the example kernel, a small reduction with two planted bugs:

```bash
python examples/reduce.py                     # reports the bug
python examples/reduce.py --fix race value    # the fixed kernel passes
```

To check your own kernel, see [MegaVerify](../../../docs/components/tools.md#megaverify) in the TIRx Harness
documentation and the decomposed kernels in `examples/`.

## Layout

| Path | Contents |
|---|---|
| `examples/<name>/program.py` | One kernel, decomposed; its configurations, inputs and reference are the original's in `tirx_kernels` |
| `examples/<name>/frontier.py` | Its check configurations and fault controls |
| `examples/records/<name>/` | Its plan (which names the original in `tirx_kernels`, at a commit) and its results (`report.csv`, with the timing against the original from `bench`) |
| `examples/records/bugs.json` | The distinct bugs MegaVerify found in the original kernels, one per source family and root cause |
| `mvtools/` | The tools that run the examples |

## Running the examples

```bash
python -m mvtools.example check <name>|all     # every check configuration is clean
python -m mvtools.example faults <name>|all    # every fault control gives its expected verdict
python -m mvtools.example gpu <name>|all       # the original's run_test on the program's kernel (--gpus 0,1,...)
python -m mvtools.example bench <name>|all     # the program's kernel against the original's (--gpus N or --kcoral)
python -m mvtools.example report <name>|all    # the latest results into examples/records/<name>/report.csv
```

`gpu` and `bench` run the original's `run_test` and `run_bench` with the functions `program.py` redefines in place
of the original's. They need a GPU and the reference packages the original's `KERNEL_META` names
(`reference_requirements`).

## Changing the checker

```bash
python -m mvtools.example check all            # also each frontier's time, in pinned lanes on a quiet machine
python -m mvtools.orders all --out DIR         # the verdicts do not depend on the delivery order
python -m examples.perf_standard_run --old OLD.so --new NEW.so --log runs.jsonl    # two checker builds
python -m mvtools.example cost <name>|all --times    # the cost model's terms against the NumSim floor
```

After `check`, `faults` and `report`, `git diff examples/records/` shows every verdict that changed.

## License

The examples are part of TIRx Harness: see its [LICENSE](../../../LICENSE). A file ported from another project
says so in its header, with the project's commit, copyright and license (its SPDX expression), as its original in
TIRx-kernels does; the upstream license texts and notices are those of TIRx-kernels: its
[LICENSE](https://github.com/mlc-ai/TIRx-kernels/blob/14c672dbbf038dcaee001e1777ae888cf7b78277/LICENSE), [licenses/](https://github.com/mlc-ai/TIRx-kernels/tree/14c672dbbf038dcaee001e1777ae888cf7b78277/licenses)
and [NOTICE](https://github.com/mlc-ai/TIRx-kernels/blob/14c672dbbf038dcaee001e1777ae888cf7b78277/NOTICE).
