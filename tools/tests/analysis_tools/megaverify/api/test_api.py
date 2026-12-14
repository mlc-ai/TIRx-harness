import pytest

import tirx_kernels.tirx_lite as txl
from tests.analysis_tools.megaverify.support import W, cuda_kernel
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.api import Link


def _identity_contract(item, values, scalars):
    del scalars
    return values


def test_boundary_events_trace_in_an_ordinary_kernel():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((txl.int64(),), txl.f32)):
        pool = txl.smem_pool()
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        bar.init(1)
        ready = mk.link(mk.contracts.Mbarrier, bar)
        with mk.task("produce", 0):
            mk.give(ready, 0, owns=x)
        with mk.task("consume", 0):
            mk.take(ready, 0, owns=mk.permission.R(x))

    trace = kernel.session._mk_trace
    assert [t["name"] for t in trace["tasks"]] == ["produce", "consume"]
    assert [e["kind"] for e in trace["link_events"]] == ["give", "take"]
    assert trace["link_events"][0]["link"] is trace["link_events"][1]["link"]
    text = str(kernel.func)
    assert "T.mk.task(" in text and "T.mk.link_event(" in text
    # The zero-codegen event region brackets the Impl body so the checker can attribute its synchronization
    # accesses exactly.
    assert text.index("T.mk.link_event(") < text.index('"arrive"')


def test_tile_contract_metadata_is_static_and_unambiguous():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        with mk.task("checked", 3, ref=_identity_contract, tol=(1e-3, 2e-4)):
            pass

    tile = kernel.session._mk_trace["tasks"][0]
    number = int(tile["reference_key"].removeprefix("#"))
    assert mk.api.REFERENCES[number]["ref"] is _identity_contract
    assert tile["tol"] == (1e-3, 2e-4)
    assert f'"#{number}"' in str(kernel.func)

    # A closure is a reference too: it may name the kernel's own buffers.
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def closure():
        with mk.task("closure", ref=lambda item, taken, scalars: {}):
            pass

    with pytest.raises(TypeError, match="callable or None"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def bad_contract():
            with mk.task("bad", ref=3):
                pass

    with pytest.raises(ValueError, match="finite and non-negative"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def bad_tolerance():
            with mk.task("bad", tol=(-1.0, 0.0)):
                pass


def test_permission_can_name_a_cluster_cta_range():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        pool = txl.smem_pool()
        smem = pool.alloc((8,), txl.f32)
        bar = txl.MBarrier(pool, 1)
        pool.commit()
        ready = mk.link(mk.contracts.Mbarrier, bar, remote=0)
        with mk.task("produce"):
            mk.give(ready, 0, owns=W(smem, ctas=(0, 1)))

    event = kernel.session._mk_trace["link_events"][0]
    assert event["link"].domain == "cluster"
    assert event["owns"].ctas == (0, 1)

    with pytest.raises(TypeError, match=r"ctas=.*\(first, end\)"):
        W(object(), ctas=[0, 1])


def test_take_keeps_id_separate_from_at():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel():
        smem = txl.smem_pool()
        bar = txl.MBarrier(smem, 3)
        ready = mk.link(mk.contracts.Mbarrier, bar)
        state = txl.RingState(3)
        with mk.task("consume"):
            mk.take(ready, 7, at=(state.stage, state.phase), owns=())

    trace = kernel.session._mk_trace
    assert trace["link_events"][0]["id"] == 7
    assert len(trace["link_events"][0]["at"]) == 2
    text = str(kernel.func)
    assert "[stage[0]]" in text
    assert "phase[0] ^" in text
    assert "floormod" not in text and "floordiv" not in text


def test_launcher_boundary_is_a_zero_codegen_marker():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.f32)):
        launcher = mk.link()
        with mk.task("root"):
            mk.take(launcher, 0, owns=mk.permission.R(x))
            mk.give(launcher, 0, owns=mk.permission.R(x))

    events = kernel.session._mk_trace["link_events"]
    assert [event["kind"] for event in events] == ["take", "give"]
    assert all(event["link"].contract is None for event in events)
    assert events[0]["owns"].kind.value == "R"
    text = str(kernel.func)
    assert '"Launch"' in text
    assert "T.ptx" not in text

    with pytest.raises(ValueError, match="thread completion"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def bad_give():
            launcher = mk.link()
            with mk.task("bad"):
                mk.give(launcher, 0, owns=(), completion="target")

    with pytest.raises(ValueError, match="no physical at="):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def bad_position():
            launcher = mk.link()
            with mk.task("bad"):
                mk.take(launcher, 0, at=0, owns=())

    with pytest.raises(ValueError, match="requires a link with a device contract"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def bad_init():
            with mk.task("bad"):
                mk.init(mk.link())


def test_launch_give_through_an_mbarrier_is_written_outside_every_tile():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(x: txl.Tensor((32,), txl.f32)):
        smem = txl.smem_pool()
        stage = smem.alloc([2, 32], txl.f32)
        empty = txl.MBarrier(smem.pool, 2)
        empty.init(1)
        b = mk.link(mk.contracts.Mbarrier, empty)
        for s in range(2):
            mk.give(b, s - 2, owns=stage[s], completion="init")
        with mk.task("fill", 0):
            mk.take(b, -2, owns=stage[0])

    events = kernel.session._mk_trace["link_events"]
    assert [(e["kind"], e["completion"], e["task"]) for e in events[:2]] == [
        ("give", "init", None),
        ("give", "init", None),
    ]
    assert events[2]["kind"] == "take" and events[2]["task"] == 0
    assert '"arrive"' not in str(kernel.func)

    with pytest.raises(ValueError, match="outside every"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def inside():
            smem = txl.smem_pool()
            stage = smem.alloc([32], txl.f32)
            empty = txl.MBarrier(smem.pool, 1)
            empty.init(1)
            b = mk.link(mk.contracts.Mbarrier, empty)
            with mk.task("bad"):
                mk.give(b, -1, owns=stage, completion="init")

    with pytest.raises(ValueError, match="contracted link"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def launcher_init():
            mk.give(mk.link(), 0, owns=(), completion="init")


def test_init_belongs_to_the_counter_only():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(words: txl.Tensor((8,), txl.u32)):
        done = mk.link(mk.contracts.Counter, words)
        with mk.task("cleanup"):
            mk.init(done, at=3)

    event = kernel.session._mk_trace["link_events"][0]
    assert event["kind"] == "init" and event["at"] == 3

    with pytest.raises(ValueError, match="Mbarrier has no initialization"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def mbarrier_init():
            smem = txl.smem_pool()
            bar = txl.MBarrier(smem, 1)
            b = mk.link(mk.contracts.Mbarrier, bar)
            with mk.task("bad"):
                mk.init(b)


def test_permission_can_name_a_tensor_map_backing_region():
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(weights: txl.Ptr(txl.TensorMap)):
        launcher = mk.link()
        with mk.task("reader"):
            mk.take(launcher, 0, owns=mk.permission.R(weights))

    permission = kernel.session._mk_trace["link_events"][0]["owns"]
    assert permission.kind.value == "R"
    assert permission.value.same_as(kernel.func.params[0])


def test_owns_has_one_unambiguous_grammar():
    def give(owns):
        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def kernel(
            x: txl.Tensor((8,), txl.f32), y: txl.Tensor((8,), txl.f32), z: txl.Tensor((8,), txl.f32)
        ):
            launcher = mk.link()
            with mk.task("produce"):
                mk.give(launcher, id=0, owns=owns(x, y, z))

        return kernel.session._mk_trace["link_events"][0]["owns"]

    assert give(lambda x, y, z: W((x, 1, 5))).kind.value == "W"
    assert give(lambda x, y, z: W((x, 8, 24, 1, 5))).kind.value == "W"
    assert len(give(lambda x, y, z: (x, y, z))) == 3
    assert len(give(lambda x, y, z: (x, y, z, x, y))) == 5
    with pytest.raises(TypeError, match=r"TMEM interval or rectangle must be explicit"):
        give(lambda x, y, z: (x, 1, 5))
    with pytest.raises(TypeError, match="must use an explicit permission"):
        give(lambda x, y, z: ((x, 1, 5),))
    with pytest.raises(TypeError, match=r"TMEM interval or rectangle must be explicit"):
        give(lambda x, y, z: (x, 8, 24, 1, 5))
    with pytest.raises(TypeError, match="must use an explicit permission"):
        give(lambda x, y, z: ((x, 8, 24, 1, 5),))
    with pytest.raises(TypeError, match=r"use \(\) for none"):
        give(lambda x, y, z: None)
    with pytest.raises(TypeError, match="tuples, not lists"):
        give(lambda x, y, z: [x])


def test_tmem_rectangle_marker_preserves_both_physical_axes():
    from tirx_harness.megaverify import _marker

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(storage: txl.Tensor((1,), txl.u32)):
        launch = mk.link()
        with mk.task("row_fragment"):
            mk.take(launch, 0, owns=W((storage, 8, 24, 64, 96)))
            mk.give(launch, 0, owns=W((storage, 8, 24, 64, 96)))

    rectangle = _marker._owned_view(W((kernel.func.params[0], 8, 24, 64, 96)))
    columns = _marker._owned_view(W((kernel.func.params[0], 64, 96)))
    assert str(rectangle[2]) == str(columns[2]) == "tmem"
    assert [[int(bound) for bound in axis] for axis in rectangle[4]] == [[8, 16], [64, 32]]
    assert [[int(bound) for bound in axis] for axis in columns[4]] == [[64, 32]]
    events = kernel.session._mk_trace["link_events"]
    assert [event["kind"] for event in events] == ["take", "give"]
    assert [tuple(event["owns"].value[1:]) for event in events] == [(8, 24, 64, 96)] * 2


def test_a_boundary_takes_an_exported_impl_class():
    class LocalImpl:
        def give(self, event, *, completion):
            pass

        def take(self, event):
            pass

    with pytest.raises(ValueError, match="class exported by mk.contracts"):
        mk.link(LocalImpl)
    with pytest.raises(ValueError, match="contracts exported by mk.contracts"):
        Link(LocalImpl())
    with pytest.raises(ValueError, match="class exported by mk.contracts"):
        mk.link(mk.contracts.Mbarrier(None))


@pytest.mark.parametrize("mode,dtype", [("ge", txl.i64), ("eq", txl.i32)])
def test_counter_publication_keeps_release_store_and_exact_value(mode, dtype):
    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(words: txl.Tensor((1,), dtype)):
        ready = mk.link(mk.contracts.Counter, words, publication=mode)
        with mk.task("producer"):
            mk.give(ready, 4, at=(0, 37), owns=())
        with mk.task("consumer"):
            mk.take(ready, 4, at=(0, 37), owns=())

    script = str(kernel.func)
    assert f'"publication_{mode}"' in script
    assert "T.ptx.st(" in script
    assert "T.ptx.red(" not in script and "T.ptx.atom(" not in script
    assert "37" in script


@pytest.mark.parametrize(
    "options,pattern",
    [
        ({"publication": "unknown"}, "publication is"),
    ],
)
def test_counter_publication_rejects_counting_options(options, pattern):
    with pytest.raises(ValueError, match=pattern):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def kernel(words: txl.Tensor((1,), txl.i32)):
            mk.link(mk.contracts.Counter, words, **options)


def test_publication_counter_rejects_implicit_reset():
    with pytest.raises(ValueError, match="reset"):

        @cuda_kernel(warps=1, grid=1, check_ir=False)
        def kernel(words: txl.Tensor((1,), txl.i32)):
            ready = mk.link(mk.contracts.Counter, words, publication="eq")
            with mk.task("publish"):
                mk.init(ready, at=0)
