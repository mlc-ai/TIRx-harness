"""MkCheckReport.findings has the shape of TIRx-harness's Finding, and require_clean gates on it."""

import pytest

from tirx_harness._report import Finding, stable_finding_id
from tirx_harness.megaverify.check import CheckError, MkCheckReport


def report(**payload):
    return MkCheckReport(
        {"verdict": "clean", "errors": [], "incomplete": [], "warnings": [], **payload}
    )


def test_findings_are_harness_findings():
    r = report(
        verdict="error",
        errors=["access before take"],
        incomplete=["MMIO"],
        warnings=["W-tcgen: x"],
        numerical={
            "status": "error",
            "checked": 0,
            "errors": ["Task mma item (0,) in CTA 0: wrong"],
            "incomplete": [],
        },
    )
    findings = [Finding(**f) for f in r.findings]
    assert [(f.status, f.kind) for f in findings] == [
        ("error", "separation"),
        ("incomplete", "separation"),
        ("error", "numerical"),
    ]
    assert findings[0].id == stable_finding_id("mkcheck", "separation", "access before take")
    with pytest.raises(CheckError, match="access before take"):
        r.require_clean()


def test_warnings_are_not_findings():
    r = report(warnings=["W-tcgen: x"])
    assert r.findings == ()
    assert r.require_clean() is r


def test_numerical_error_fails_a_clean_separation_check():
    r = report(numerical={"status": "error", "checked": 0, "errors": ["wrong"], "incomplete": []})
    with pytest.raises(CheckError, match=r"\[error\] numerical: wrong"):
        r.require_clean()


def test_format_lists_findings_and_warnings():
    r = report(
        verdict="error",
        errors=["access before take"],
        warnings=["W-tcgen: x"],
        numerical={"status": "checked", "checked": 1, "errors": [], "incomplete": []},
    )
    assert r.format().splitlines() == [
        "megaverify ERROR - 1 finding(s)",
        "  [ERROR] separation: access before take",
        "  [WARNING] W-tcgen: x",
        "  numerical: checked",
    ]
    assert report().format() == "megaverify CLEAN - 0 finding(s)"
