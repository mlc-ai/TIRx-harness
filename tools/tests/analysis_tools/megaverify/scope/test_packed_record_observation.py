import pytest

from tests.analysis_tools.megaverify.fixtures.alphamoe_packed_record_frontier import case
from tests.analysis_tools.megaverify.support import check, clean


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("mode", ["packed", "split_stores", "extra_payload_read"])
def test_packed_record_observes_only_its_actual_atomic_unit(mode, workers):
    report = check(*case(mode), workers=workers, num_sm=2, native_loop_iteration_budget=4096)
    if mode == "packed":
        clean(report)
    else:
        data = report.to_dict()
        assert data["verdict"] == "incomplete", data
        assert not data["errors"], data
        what = (
            "strong accesses of partly overlapping bytes"
            if mode == "split_stores"
            else "a weak and a strong access"
        )
        assert any(
            "Residual bytes shared across clusters with a write are not modeled (" + what in reason
            for reason in data["incomplete"]
        ), data
