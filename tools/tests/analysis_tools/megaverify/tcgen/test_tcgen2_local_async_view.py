"""Generic shared writes reach a group-2 MMA through a cluster-scope handoff and the writers' proxy fences."""

import pytest

from tests.analysis_tools.megaverify.support import check, clean, error, warning
from tests.analysis_tools.megaverify.tcgen.tcgen2_local_async_view_fixtures import (
    group2_extended,
    group2_generation,
    group2_lifecycle,
    group2_receiver,
    group2_shared_mma,
)

CASES = [
    (group2_shared_mma, "cluster", None),
    (group2_shared_mma, "missing_proxy", "cross-proxy handoff without a proxy fence"),
    (group2_shared_mma, "consumer_only_proxy", "cross-proxy handoff without a proxy fence"),
    # W-scope (user, 2026-11-21): a cross-CTA handoff at .cta scope is a warning.
    (group2_extended, "mapped_narrow", "warning:accepted: W-scope"),
    (group2_extended, "mapped_cluster", None),
    (
        group2_extended,
        "mapped_declared_cta",
        "physical pointer provenance.*does not match PTX state space shared::cta",
    ),
    (group2_extended, "producer_all_lanes", None),
    (group2_extended, "leader_join", None),
    (group2_extended, "leader_no_join", "give releases an access not ordered before it"),
    (group2_extended, "peer_unfenced", "cross-proxy handoff without a proxy fence"),
    (group2_extended, "wrong_domain", "cross-proxy handoff without a proxy fence"),
    (group2_extended, "late_write", "cross-proxy handoff without a proxy fence"),
    (group2_extended, "missing_wait", "Mbarrier take by warp 0 did not execute its wait"),
    # The producers fence after the give and release late_ready, which the MMA lane takes first (B-later-fence);
    # CTA 1's arrival on it is at .cta scope.
    (group2_lifecycle, "postarrival_fence", "warning:accepted: W-scope"),
    (group2_generation, "fresh_generation", None),
    (group2_generation, "stale_generation", "cross-proxy handoff without a proxy fence"),
    (group2_receiver, "receiver_join", None),
    # Without the join the receiver's lane 1 MMA is ordered after neither its write nor its take of the stage.
    (
        group2_receiver,
        "receiver_no_join",
        r"unordered write/read on shared.* by warp 0 lane 1|issued by warp 0 lane 1\).* access before take",
    ),
]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("factory,case,pattern", CASES, ids=[x[1] for x in CASES])
def test_exact_group2_async_view(factory, case, pattern, workers):
    built = factory(case)
    func = built[0] if isinstance(built, tuple) else built
    result = check(func, workers=workers, num_sm=2)
    if pattern is None:
        clean(result)
    elif pattern.startswith("warning:"):
        warning(result, pattern[len("warning:") :])
    else:
        error(result, pattern)
