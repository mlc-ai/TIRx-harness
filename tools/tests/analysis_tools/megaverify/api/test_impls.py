import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import cuda_kernel
from tirx_harness import megaverify as mk


def _events(kernel):
    return [event["kind"] for event in kernel.session._mk_trace["link_events"]]


def test_mbarrier_thread_give_arrives_and_take_waits():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 2)
        pool.commit()
        bar.init(32)
        handoff = mk.link(mk.contracts.Mbarrier, bar)
        with mk.task("protocol"):
            mk.give(handoff, 0, owns=())
            mk.take(handoff, 0, owns=())

    text = str(kernel.func)
    assert _events(kernel) == ["give", "take"]
    assert '"arrive", "", "", "shared", "b64"' in text
    assert "T.cuda.mbarrier_wait" in text


def test_mbarrier_target_give_arms_the_bytes_and_without_tx_emits_nothing():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(stage: txl.i32, phase: txl.i32):
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 3)
        pool.commit()
        handoff = mk.link(mk.contracts.Mbarrier, bar)
        with mk.task("protocol"):
            mk.give(handoff, 9, at=(stage, phase), completion="target", owns=())
            mk.give(handoff, 10, at=(stage, phase), completion="target", tx=64, owns=())

    text = str(kernel.func)
    assert text.count('"arrive"') == 1
    assert '"arrive", "expect_tx"' in text
    # An explicit position is used as given: no stage arithmetic is synthesized.
    assert "floormod" not in text and "floordiv" not in text


def test_mbarrier_remote_cluster_scope_arrives_with_cluster_release():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        handoff = mk.link(mk.contracts.Mbarrier, bar, remote=0, scope="cluster")
        with mk.task("protocol"):
            mk.give(handoff, 0, owns=())
            mk.take(handoff, 0, owns=())

    text = str(kernel.func)
    assert '"arrive", "release", "cluster", "shared::cluster", "b64"' in text
    # The cluster-scope wait suspends with the ordinary wait's time hint.
    assert 'T.uint32(10000000), "try_wait", "parity", "", "acquire", "cluster"' in text


def test_counter_init_is_a_relaxed_store_of_zero():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(words: txl.Tensor((8,), txl.u32)):
        done = mk.link(mk.contracts.Counter, words)
        with mk.task("cleanup"):
            mk.init(done, at=3)

    # The reset publishes nothing; C-reset-order orders it (impl-contracts §2).
    assert 'T.ptx.st(T.address_of(words[3]), T.uint32(0), "", "relaxed", "gpu", "global"' in str(
        kernel.func
    )


def test_async_group_impls_emit_the_real_commit_and_wait():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        bulk = mk.link(mk.contracts.BulkGroup)
        classic = mk.link(mk.contracts.CpAsyncGroup)
        with mk.task("protocol"):
            mk.give(bulk, 0, owns=())
            mk.take(bulk, 0, at=(1, "read"), owns=())
            mk.give(classic, 0, owns=())
            mk.take(classic, 0, at=(0,), owns=())

    text = str(kernel.func)
    assert 'T.ptx.cp("async", "bulk", "commit_group"' in text
    assert 'T.ptx.cp(T.int32(1), "async", "bulk", "wait_group", "read"' in text
    assert 'T.ptx.cp("async", "commit_group"' in text
    assert 'T.ptx.cp(T.int32(0), "async", "wait_group"' in text


def test_permission_access_restrictions_were_removed():
    with pytest.raises(TypeError, match="access"):
        mk.permission.R(object(), access="tcgen05.mma")


@pytest.mark.parametrize(
    "impl, completion, message",
    [
        (mk.contracts.Mbarrier(None), "bulk_group", "cannot realize"),
        (mk.contracts.Counter(None), "target", "ordinary thread completion"),
    ],
)
def test_impls_reject_completion_sources_they_do_not_witness(impl, completion, message):
    with pytest.raises(ValueError, match=message):
        impl._give(0, at=(0, 0), completion=completion)


def test_positions_are_not_silently_reinterpreted():
    with pytest.raises(ValueError, match="at= must be"):
        mk.contracts.Mbarrier(None)._take(0, at=3)
    with pytest.raises(ValueError, match="requires at="):
        mk.contracts.Counter(None)._take(0)
    with pytest.raises(ValueError, match="requires at="):
        mk.contracts.Counter(None)._take(0, at=3)
    with pytest.raises(ValueError, match="Counter init requires at=word"):
        mk.contracts.Counter(None).init()
    with pytest.raises(ValueError, match="scope is 'cta' or 'cluster'"):
        mk.contracts.Mbarrier(None, scope="gpu")
    with pytest.raises(ValueError, match="group take requires"):
        mk.contracts.BulkGroup()._take(0)
    with pytest.raises(ValueError, match="milestone"):
        mk.contracts.CpAsyncGroup()._take(0, at=(0, "read"))
