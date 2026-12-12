import pytest

import tirx_kernels.tirx_lite as txl

# Every test of the uint32 publication module runs again under this module's poll fixture.
from tests.analysis_tools.megaverify.counter.test_counter_uint32_publication import *  # noqa: F403
from tests.analysis_tools.megaverify.counter.test_counter_uint32_publication import row_publication
from tests.analysis_tools.megaverify.support import check, error
from tirx_harness import megaverify as mk


@pytest.fixture(autouse=True)
def use_source_acquire_poll(monkeypatch):
    original = mk.contracts.Counter._take

    def poll(self, id, *, at=None):
        if self.publication != "eq" or self._publication_dtype != "uint32":
            return original(self, id, at=at)
        word, epoch = at
        value = txl.local_scalar("uint32")
        txl.ptx.ld.acquire.gpu.global_.b32(value, self.words.ptr_to([word]))
        with txl.while_(value != epoch):
            txl.ptx.ld.acquire.gpu.global_.b32(value, self.words.ptr_to([word]))

    monkeypatch.setattr(mk.contracts.Counter, "_take", poll)


@pytest.mark.parametrize(
    "mutation", ["no_first_load", "changed_body", "side_effect", "weak_predicate", "relaxed", "cta"]
)
def test_prefetched_poll_requires_the_actual_exact_protocol(monkeypatch, mutation):
    def malformed(self, id, *, at=None):
        word, epoch = at
        value = txl.local_scalar("uint32")
        order = "relaxed" if mutation == "relaxed" else "acquire"
        scope = "cta" if mutation == "cta" else "gpu"
        instruction = txl.ptx[f"ld.{order}.{scope}.global.b32"]
        if mutation == "no_first_load":
            txl.assign(value, epoch)
        else:
            instruction(value, self.words.ptr_to([word]))
        predicate = value < epoch if mutation == "weak_predicate" else value != epoch
        with txl.while_(predicate):
            instruction(value, self.words.ptr_to([word]))
            if mutation == "changed_body":
                txl.cuda.nano_sleep(txl.uint64(1))
            if mutation == "side_effect":
                txl.ptx.st.global_.b32(self.words.ptr_to([word]), txl.uint32(0))

    monkeypatch.setattr(mk.contracts.Counter, "_take", malformed)
    error(
        check(*row_publication(epoch=0x80000000), workers=2, num_sm=2),
        r"(?i)publication.*(acquire|predicate|wait|scope)|Counter take did not wait on its counter word"
        r"|read inside a Counter ContractEnter is not part of its protocol|Counter take by warp \d+ did not execute its wait",
    )
