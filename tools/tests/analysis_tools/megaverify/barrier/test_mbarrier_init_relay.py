import pytest

from tests.analysis_tools.megaverify.fixtures.alphamoe_init_relay_frontier import case
from tests.analysis_tools.megaverify.support import check, clean, error


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("mode", ["direct", "relay"])
def test_initialization_wait_can_be_relayed_by_a_real_local_barrier(mode, workers):
    func, inputs = case(mode)
    clean(check(func, inputs, workers=workers, num_sm=2))


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "mode", ["missing_fence", "missing_cluster_wait", "missing_local_wait", "release_after_signal"]
)
def test_initialization_relay_needs_each_real_predecessor(mode, workers):
    func, inputs = case(mode)
    error(
        check(func, inputs, workers=workers, num_sm=2),
        r"(?i)initialization.*published|init.*(visibility|publication)|used before mbarrier.init",
    )
