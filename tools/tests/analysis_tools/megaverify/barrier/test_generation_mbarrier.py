import pytest

from tests.analysis_tools.megaverify.barrier.test_cyclic_mbarrier import cyclic
from tests.analysis_tools.megaverify.support import check, clean


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("empty", [False, True])
def test_source_arrival_without_phase_uses_actual_generations(depth, empty):
    clean(check(*cyclic(depth=depth, empty=empty, phase_free_give=True)))


@pytest.mark.parametrize("fault", ["wrong_phase", "missing_peer", "missing_arrival", "stale_phase"])
def test_phase_free_give_does_not_replace_real_generation_or_peer(fault):
    report = check(
        *cyclic(depth=2, phase_free_give=True, **{fault: True}), native_loop_iteration_budget=64
    )
    assert report.verdict != "clean", report.to_dict()
    # A missing physical arrival cannot be inferred from an ownership marker;
    # it may leave the source wait blocked.
    assert report.to_dict()["errors"] or report.to_dict()["incomplete"], report.to_dict()
    assert not any("frontend" in text for text in report.to_dict()["incomplete"]), report.to_dict()
