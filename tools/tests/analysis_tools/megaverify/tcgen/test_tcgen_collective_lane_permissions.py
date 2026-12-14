import inspect

import pytest

from tests.analysis_tools.megaverify.fixtures import mega_moe_tmem_lane_frontier as fixture
from tests.analysis_tools.megaverify.support import check, error


@pytest.mark.parametrize("fault", ["all", "one_lane"])
@pytest.mark.parametrize("workers", [1, 2])
def test_collective_load_requires_every_accessed_fragment(fault, workers):
    if fault == "all":
        f, inputs = fixture.case(omit_take=True)
    else:
        source = inspect.getsource(fixture.case).replace(
            "if not omit_take:", "with txl.if_(lane != 1), txl.then_():"
        )
        namespace = dict(vars(fixture))
        exec(compile(source, "<tcgen-missing-one-lane-take>", "exec"), namespace)
        f, inputs = namespace["case"]()
    error(check(f, inputs, workers=workers), r"(?i)permission|take|given|held")
