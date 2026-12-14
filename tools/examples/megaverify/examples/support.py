# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Helpers shared by the frontiers."""

import numpy as np


def aligned_zeros(shape, dtype):
    """A zeroed array whose base is 128-byte aligned (a TensorMap base must be)."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    allocation = np.zeros(n + 128, np.uint8)
    offset = -allocation.ctypes.data % 128
    return allocation[offset : offset + n].view(dtype).reshape(shape)


def aligned_copy(values, alignment=128):
    """A copy of ``values`` whose base is ``alignment``-byte aligned (a TensorMap base must be 128-byte aligned)."""
    source = np.asarray(values)
    storage = np.empty(source.nbytes + alignment, dtype=np.uint8)
    offset = (-storage.ctypes.data) % alignment
    result = storage[offset : offset + source.nbytes].view(source.dtype).reshape(source.shape)
    result[...] = source
    return result


def without_pdl_wait(program, config, backend_config):
    """``program`` traced without its ``griddepcontrol.wait`` instructions (the PDL P1 control, TIRx-harness tools/docs/megaverify/checker-design.md §3.17),
    and the source edit's witness. ``program.py`` itself is not changed."""
    import sys
    import types
    from pathlib import Path

    source = Path(program.__file__).read_text()
    old, new = "txl.ptx.griddepcontrol.wait()", "pass  # fault: no griddepcontrol.wait"
    matches = source.count(old)
    if matches == 0:
        raise RuntimeError(f"{program.__name__}: no griddepcontrol.wait to remove")
    name = f"{program.__name__}_missing_pdl_wait"
    mutant = types.ModuleType(name)
    mutant.__file__ = program.__file__
    mutant.__package__ = program.__package__
    sys.modules[name] = mutant
    exec(compile(source.replace(old, new), program.__file__, "exec", dont_inherit=True), mutant.__dict__)
    return mutant.get_kernel(**config, backend_config=backend_config), {"before": old, "after": new, "matches": matches}


def pdl_wait_witness(edit, baseline, mutated):
    import tvm_ffi

    changed = not tvm_ffi.structural_equal(baseline, mutated)
    return {"kind": "source_patch_and_structural_change", "edits": [edit], "structural_changed": changed,
            "passed": changed}


def patched_module(name, old, new, count=1):
    """A copy of module ``name`` with ``old`` replaced (``count`` times; None: every one, at least one)."""
    import importlib
    import types
    from pathlib import Path

    path = Path(importlib.import_module(name).__file__)
    source = path.read_text()
    found = source.count(old)
    if (found != count) if count is not None else not found:
        raise RuntimeError(f"{name}: expected {count or 'some'} matches, found {found}: {old!r}")
    copy = types.ModuleType(name + "_control")
    copy.__file__, copy.__package__ = str(path), name.rpartition(".")[0]
    exec(compile(source.replace(old, new), str(path), "exec", dont_inherit=True), copy.__dict__)
    return copy


def helper_fault(anchor, entry, module, old, new, expect, count=1):
    """A control in a shared helper module ``module`` that program.py imports ``entry`` from (where the kernel's
    barriers live): the mutant program rebinds ``entry``, after the line ``anchor`` of program.py, to a copy of the
    helper with ``old`` replaced (``patched_module``)."""
    from examples.example import Fault

    rebind = (f"from examples.support import patched_module as _control\n"
              f"{entry} = _control({module!r}, {old!r}, {new!r}, {count!r}).{entry}\n")
    return Fault(anchor, anchor + rebind, expect)
