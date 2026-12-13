"""The kernel allocates and initializes the synchronization storage. A contract
emits every mbarrier arrival and wait and every counter wait of a handoff; the
kernel keeps only the asynchronous instructions whose completion a give names.
"""

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tirx_harness.megaverify._marker import FENCE_RELEASE_SHARED_CTA
from tvm_tirx import ir
from tvm_tirx.tirx.script import ir_builder as I


def _stage(e, depth):
    e = getattr(e, "identity", e)
    return e % depth if isinstance(e, int) else tvm_tirx.tirx.floormod(e, depth)


def _phase(e, depth):
    e = getattr(e, "identity", e)
    q = e // depth if isinstance(e, int) else tvm_tirx.tirx.floordiv(e, depth)
    return q % 2 if isinstance(q, int) else tvm_tirx.tirx.floormod(q, 2)


class LinkContract:
    _domain = None

    def init(self, *, at=None):
        raise ValueError(f"{type(self).__name__} has no initialization")

    def _give(self, id, *, at=None, completion, tx=None):
        raise NotImplementedError

    def _take(self, id, *, at=None):
        raise NotImplementedError

    def _marker_position(self, kind, id, at):
        return at


# The suspend time hint of the ordinary mbarrier wait lowering
# (TIRx CUDA backend ``tvm_builtin_cuda_mbarrier_wait``).
SUSPEND_HINT = 0x989680


def fence_release_shared_cta():
    I.evaluate(ir.Call(ir.Op.get(FENCE_RELEASE_SHARED_CTA), [], ty=ir.PrimType("void")))


def try_wait(address, parity, *, scope, hint=SUSPEND_HINT, sem="acquire"):
    ready = txl.local_scalar("uint32", init=txl.uint32(0))
    parity = txl.cast(parity, "uint32")
    instruction = txl.ptx[f"mbarrier.try_wait.parity.{sem}.{scope}.shared::cta.b64"]
    with txl.while_(ready == txl.uint32(0)):
        if hint is None:
            instruction(ready, address, parity)
        else:
            instruction(ready, address, parity, txl.uint32(hint))


class Mbarrier(LinkContract):
    """``remote``: arrivals land on ``bar``'s copy in that CTA; takes always wait
    on the local ``bar``. Local arming of a cluster handoff uses a local
    barrier with ``link(..., domain="cluster")``.
    ``cta_group`` must match the TCGen instruction whose completion the give
    publishes; ``cta_mask`` (the CTAs whose barrier copies the commit multicasts
    to) is independent of it.
    ``scope``: the memory scope of the release/acquire pair, the source's own.
    At cluster scope, a give executed in the CTA its arrivals land on may use
    the local CTA-scope arrive: the take waits in that CTA, so both scopes
    contain both threads (PTX memory model, morally strong).
    The tcgen05 fences around a Tensor Memory handoff are the program's own
    code, as in the source; the checker warns where one is missing (W-tcgen).
    ``shared=True``: the handoffs carry the giving CTA's shared memory only,
    which the fence and relaxed arrive release (PTX 9.7.15.4).
    Arrivals ignore a give's phase: the barrier's hardware generations
    distinguish reuses of one stage.
    """

    def __init__(
        self,
        bar,
        *,
        remote=None,
        cta_group=1,
        cta_mask=None,
        scope="cta",
        wait_hint=None,
        shared=False,
    ):
        if scope not in ("cta", "cluster"):
            raise ValueError("Mbarrier scope is 'cta' or 'cluster'")
        if type(cta_group) is not int or cta_group not in (1, 2):
            raise ValueError("Mbarrier cta_group must be the static integer 1 or 2")
        if type(shared) is not bool:
            raise TypeError("Mbarrier shared is a bool")
        if shared and scope != "cluster":
            raise ValueError("Mbarrier shared=True applies to a cluster-scope link")
        self.shared = shared
        self._marker_launch = "physical_generation"
        self._remote_view = remote if getattr(remote, "_remote_cta_id", None) is not None else None
        if self._remote_view is not None:
            if remote.depth != bar.depth:
                raise ValueError("Mbarrier remote view must have the local barrier's depth")
            remote = remote._remote_cta_id
        self.bar, self.remote = bar, remote
        self.cta_group, self.cta_mask, self.scope = cta_group, cta_mask, scope
        self._validate_wait_hint(wait_hint)
        self.wait_hint = wait_hint
        self._domain = (
            "cluster" if remote is not None or cta_mask is not None or scope == "cluster" else "cta"
        )
        self._marker_resources = () if bar is None else (bar.buf,)

    def _position(self, id, at):
        if at is None:
            return _stage(id, self.bar.depth), _phase(id, self.bar.depth)
        if not isinstance(at, tuple) or len(at) != 2:
            raise ValueError("Mbarrier at= must be (stage, phase)")
        return at

    def _ptr(self, stage):
        if self._remote_view is not None:
            return self._remote_view.ptr_to([stage])
        if self.remote is None:
            return self.bar.ptr_to([stage])
        from tvm_tirx.backend.cuda.lang.pipeline import _map_addr_into_cta

        return _map_addr_into_cta(self.bar.ptr_to([stage]), self.remote)

    def _in_barrier_cta(self):
        rank = txl.cuda.mov_sreg(32, "cluster_ctarank")
        return txl.cast(rank, "int32") == txl.cast(self.remote, "int32")

    def _give_stage(self, id, at):
        if isinstance(at, tuple) and len(at) == 1:
            return at[0]
        return self._position(id, at)[0]

    @staticmethod
    def _validate_give_arrival_count(count):
        if type(count) is not int or not 1 <= count <= (1 << 20) - 1:
            raise ValueError("Mbarrier per-give arrival_count is a static integer in1..2^20-1")

    def _give(self, id, *, at=None, completion, tx=None, arrival_count=None, pred=None):
        if pred is not None and (
            arrival_count is not None
            or not (
                completion in ("thread", "tcgen05") or (completion == "target" and tx is not None)
            )
        ):
            raise ValueError(
                "Mbarrier pred= applies to a thread, tcgen05 or armed target give "
                "without arrival_count"
            )
        if arrival_count is not None:
            armed = completion == "target" and self.remote is None
            if (completion != "thread" and not armed) or tx is not None:
                raise ValueError(
                    "Mbarrier per-give arrival_count applies to thread completion, or to a local "
                    "target give armed by mk.arm, without tx"
                )
            self._validate_give_arrival_count(arrival_count)
        count = 1 if arrival_count is None else arrival_count
        stage = self._give_stage(id, at)
        if completion == "init":
            return
        if completion == "thread":
            if pred is not None:
                self._predicated_arrive(stage, pred, count)
                return
            if self.remote is None:
                if count == 1:
                    self.bar._arrive(self.bar.ptr_to([stage]))
                else:
                    self.bar._arrive(self.bar.ptr_to([stage]), count=count)
            elif self.scope == "cluster":

                def cluster_arrive():
                    if self.shared:
                        fence_release_shared_cta()
                    sem = "relaxed" if self.shared else "release"
                    arrive = txl.ptx[f"mbarrier.arrive.{sem}.cluster.shared::cluster.b64"]
                    if count == 1:
                        arrive(self._ptr(stage))
                    else:
                        arrive(self._ptr(stage), txl.uint32(count))

                if self.shared:
                    cluster_arrive()
                else:
                    with txl.if_(self._in_barrier_cta()):
                        with txl.then_():
                            if count == 1:
                                self.bar._arrive(self.bar.ptr_to([stage]))
                            else:
                                self.bar._arrive(self.bar.ptr_to([stage]), count=count)
                        with txl.else_():
                            cluster_arrive()
            elif self._remote_view is not None:
                # The source's own mapped pointer and counted arrive form.
                txl.ptx.mbarrier.arrive.shared__cluster.b64(self._ptr(stage), txl.uint32(count))
            else:
                if count == 1:
                    self.bar.arrive(stage, remote=self.remote)
                else:
                    txl.ptx.mbarrier.arrive.shared__cluster.b64(self._ptr(stage), txl.uint32(count))
            return
        if completion == "target":
            if tx is None:
                if arrival_count is not None:
                    txl.ptx.mbarrier.arrive.release.cta.shared__cta.b64(
                        self.bar.ptr_to([stage]), txl.uint32(count)
                    )
                return
            tx = txl.uint32(tx)
            if pred is not None:
                if self.remote is not None:
                    raise ValueError("a predicated target give arms a local barrier")
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    self.bar.ptr_to([stage]), tx, pred=pred
                )
                return
            if self.remote is None:
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(self.bar.ptr_to([stage]), tx)
            elif self.scope == "cluster" and self.shared:
                fence_release_shared_cta()
                txl.ptx.mbarrier.arrive.expect_tx.relaxed.cluster.shared__cluster.b64(
                    self._ptr(stage), tx
                )
            elif self.scope == "cluster":
                with txl.if_(self._in_barrier_cta()):
                    with txl.then_():
                        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(self.bar.ptr_to([stage]), tx)
                    with txl.else_():
                        txl.ptx.mbarrier.arrive.expect_tx.release.cluster.shared__cluster.b64(
                            self._ptr(stage), tx
                        )
            else:
                txl.ptx.mbarrier.arrive.expect_tx.shared__cluster.b64(self._ptr(stage), tx)
            return
        if completion == "tcgen05":
            if self._remote_view is not None:
                raise ValueError(
                    "Mbarrier remote views apply to thread/target arrivals, not TCGen commits"
                )
            self.bar.arrive(stage, cta_group=self.cta_group, cta_mask=self.cta_mask, pred=pred)
            return
        if completion == "cp_async":
            if self.remote is not None:
                raise ValueError("cp.async completion arrives on the issuing CTA's barrier")
            txl.ptx["cp.async.mbarrier.arrive.noinc.shared::cta.b64"](self.bar.ptr_to([stage]))
            return
        raise ValueError(f"Mbarrier cannot realize {completion!r} completion")

    def _predicated_arrive(self, stage, pred, count):
        if self.remote is None:
            if count == 1:
                self.bar._arrive(self.bar.ptr_to([stage]), pred=pred)
            else:
                self.bar._arrive(self.bar.ptr_to([stage]), count=count, pred=pred)
            return
        if self.scope == "cta":
            arrive = txl.ptx["mbarrier.arrive.shared::cluster.b64"]
        else:
            if self.shared:
                fence_release_shared_cta()
            sem = "relaxed" if self.shared else "release"
            arrive = txl.ptx[f"mbarrier.arrive.{sem}.cluster.shared::cluster.b64"]
        arrive(self._ptr(stage), txl.uint32(count), pred=pred)

    def arm(self, id, *, at=None, tx):
        if self.remote is not None:
            raise ValueError("Mbarrier standalone arm currently requires a local barrier")
        stage = self._give_stage(id, at)
        instruction = getattr(txl.ptx.mbarrier.expect_tx.relaxed, self.scope)
        instruction.shared__cta.b64(self.bar.ptr_to([stage]), txl.uint32(tx))

    @staticmethod
    def _validate_wait_hint(hint):
        if hint is None or (type(hint) is str and hint == "none"):
            return
        if type(hint) is not int or not 0 <= hint <= 0xFFFFFFFF:
            raise ValueError("Mbarrier wait_hint is None, 'none', or a static uint32 integer")

    def _take(self, id, *, at=None):
        stage, phase = self._position(id, at)
        hint = self.wait_hint
        if hint is None and self.scope == "cluster":
            # The ordinary cta-scope wait suspends with SUSPEND_HINT; the
            # cluster-scope intrinsic spins without one.
            hint = SUSPEND_HINT
        if hint is not None:
            sem = "acquire"
            # The source's own parity when the barrier has no phase offset (no `^ 0` node).
            parity = phase if self.bar.phase_offset == 0 else phase ^ self.bar.phase_offset
            try_wait(
                self.bar.ptr_to([stage]),
                parity,
                scope=self.scope,
                hint=None if hint == "none" else hint,
                sem=sem,
            )
        else:
            self.bar.wait(stage, phase)

    def _marker_position(self, kind, id, at):
        return (self._give_stage(id, at) if kind == "give" else self._position(id, at)[0],)


class NamedBarrier(LinkContract):
    """Both operations contribute their actual participating threads to
    ``count``. The barrier's observed generation identifies reuse.

    ``rendezvous=True`` uses the source's single ``bar.sync`` per participant:
    give declares its pending publication without an instruction; the same
    lanes' matching take executes bar.sync, publishing on its real arrival
    and acquiring only on completion. A pending give cannot escape launch end.
    """

    _domain = "cta"
    _marker_resources = ()

    def __init__(self, *, count, rendezvous=False):
        if type(count) is not int or not 32 <= count <= 1024 or count % 32:
            raise ValueError("NamedBarrier count must be a static multiple of 32 in 32..1024")
        if type(rendezvous) is not bool:
            raise ValueError("NamedBarrier rendezvous must be a static bool")
        self.count = count
        self.rendezvous = rendezvous
        self._marker_launch = "named_rendezvous" if rendezvous else ""

    def _position(self, at):
        if not isinstance(at, tuple) or len(at) != 1:
            raise ValueError("NamedBarrier at= must be (name,)")
        name = at[0]
        if isinstance(name, (int, bool)) and (type(name) is not int or not 0 <= name < 16):
            raise ValueError("NamedBarrier name must be in 0..15")
        return name

    def _marker_position(self, kind, id, at):
        return (self._position(at), self.count)

    def _give(self, id, *, at=None, completion, tx=None):
        if completion != "thread" or tx is not None:
            raise ValueError("NamedBarrier supports only thread-completed gives")
        name = self._position(at)
        if not self.rendezvous:
            txl.ptx.bar.arrive(txl.cast(name, "uint32"), txl.uint32(self.count))

    def _take(self, id, *, at=None):
        txl.ptx.bar.sync(txl.cast(self._position(at), "uint32"), txl.uint32(self.count))


class WarpSync(LinkContract):
    """The warp's own ``__syncwarp`` as a rendezvous (PTX ``bar.warp.sync``: the
    participating threads' memory accesses before it are ordered before their
    accesses after it).

    The source keeps its ``__syncwarp``. A give publishes at the next
    ``__syncwarp`` all its lanes reach; a take acquires at the most recent
    ``__syncwarp`` of its lanes, which must be one.
    """

    _domain = "cta"
    _marker_resources = ()
    _marker_launch = "warp_rendezvous"

    def _give(self, id, *, at=None, completion, tx=None):
        if completion != "thread" or tx is not None or at is not None:
            raise ValueError("WarpSync gives are thread-completed and take no at= or tx=")

    def _take(self, id, *, at=None):
        if at is not None:
            raise ValueError("WarpSync takes no at=")

    def _marker_position(self, kind, id, at):
        return ()


class Counter(LinkContract):
    """``at=(word, target)`` names the count a take waits to reach or exceed.
    Each give has one elected issuer. Counts and targets must fit a
    non-wrapping signed 32-bit word. An unused give result lowers to a
    non-returning reduction.

    By default the kernel resets a word with ``init`` before its first give or
    after its last give, for reuse across launches. An initial
    ``give(..., at=(word, b), completion="init")`` instead declares that the
    word holds ``b`` at every launch (0 when the host zeroes it, or
    ``(epoch - 1) * A`` for a word that keeps counting across ordered launches);
    targets then start at ``b`` and no reset is needed. A target-zero take of a
    host-zeroed word must actually observe the initial zero, before any release
    increments the word.

    ``publication="ge"`` or ``"eq"`` instead preserves a single writer's
    release-store protocol; ``at=(word, value)`` names the published value. A
    stale launch value must not satisfy a take, and the checker verifies the
    unique writer and exact publication observed by each take.

    ``sense=True`` is the sense-reversing grid barrier: round ``r`` is handoff
    ``r`` at ``at=(word, A)`` with A givers. The word is never reset; its
    launch value's low 31 bits are zero. The contract keeps, in one register of
    each thread, what the thread's last give read; a take compares with it, so
    no program passes the value (spec decisions #90).
    """

    _domain = "grid"

    def __init__(self, words, *, publication=None, poll="acquire", sense=False):
        if poll not in ("acquire", "relaxed"):
            raise ValueError("Counter poll is 'acquire' or 'relaxed'")
        if sense and (
            publication is not None
            or poll != "acquire"
            or str(getattr(words, "dtype", "")) != "uint32"
        ):
            raise ValueError("sense=True applies to uint32 words, without publication= or poll=")
        self.sense = bool(sense)
        if poll == "relaxed" and (
            publication is not None or str(getattr(words, "dtype", "")) != "uint32"
        ):
            raise ValueError("poll='relaxed' applies to an additive Counter on uint32 words")
        self.poll = poll
        if publication is None:
            if words is not None and str(words.dtype) not in ("int32", "uint32"):
                raise ValueError("additive Counter storage must be int32 or uint32")
        if publication not in (None, "ge", "eq"):
            raise ValueError("Counter publication is None, 'ge', or 'eq'")
        if publication is not None:
            dtype = str(getattr(words, "dtype", ""))
            if dtype not in ("int32", "int64") and not (dtype == "uint32" and publication == "eq"):
                raise ValueError(
                    "publication Counter storage must be signed int32 or int64, "
                    "or uint32 with publication='eq'"
                )
            self._publication_dtype = dtype
        self.words = words
        self.publication = publication
        self._marker_resources = () if words is None else (words,)
        self._marker_launch = f"publication_{publication}" if publication is not None else "count"
        if publication == "eq" and self._publication_dtype == "uint32":
            self._marker_launch = "publication_eq_u32"
        if self.sense:
            self._marker_launch = "sense"

    def _declare(self):
        """Called by ``mk.link``, at the kernel's top level: a sense link's register, which every
        give writes and the round's take reads."""
        if self.sense:
            self._old = txl.local_scalar("uint32")

    def _position(self, at):
        if not isinstance(at, tuple) or len(at) != 2:
            raise ValueError("Counter requires at=(word, target)")
        index, target = at
        if self.sense:
            if isinstance(target, (int, bool)) and (
                type(target) is not int or not 1 <= target <= 0x80000000
            ):
                raise ValueError("a sense-reversing Counter round has 1..2^31 givers")
            return self.words.ptr_to([index]), target
        if self.publication is None and isinstance(target, (int, bool)):
            if type(target) is not int or not 0 <= target <= 0x7FFFFFFF:
                raise ValueError(
                    "Counter target must be a nonnegative int32 value without wraparound"
                )
        return self.words.ptr_to([index]), target

    def init(self, *, at=None):
        if self.sense:
            raise ValueError("a sense-reversing Counter is never reset")
        if self.publication is not None:
            raise ValueError(
                "publication Counter reset requires an explicit publication-reset contract"
            )
        if isinstance(at, tuple) or at is None:
            raise ValueError("Counter init requires at=word")
        # The reset publishes nothing (C-reset-order orders it with the gives
        # and takes). A strong store, so that a take's polls overlapping it are
        # no data race.
        txl.ptx.st.relaxed.gpu.global_.u32(self.words.ptr_to([at]), txl.uint32(0))

    def _marker_position(self, kind, id, at):
        if kind == "init":
            if isinstance(at, tuple) or at is None:
                raise ValueError("Counter init requires at=word")
            return (at,)
        return at

    def _give(self, id, *, at=None, completion, tx=None, weight=None, flip=None):
        if self.sense:
            if completion != "thread" or tx is not None or weight is not None or flip is None:
                raise ValueError("a sense-reversing Counter give is a thread give with flip=")
            ptr, givers = self._position(at)
            old = self._old
            if isinstance(givers, int):
                flipped = txl.uint32(0x80000000 - (givers - 1))
            else:
                flipped = txl.uint32(0x80000000) - (txl.cast(givers, "uint32") - txl.uint32(1))
            if isinstance(flip, bool):
                txl.ptx.atom.release.gpu.global_.add.u32(
                    old, ptr, flipped if flip else txl.uint32(1)
                )
                return None
            with txl.if_(flip):
                with txl.then_():
                    txl.ptx.atom.release.gpu.global_.add.u32(old, ptr, flipped)
                with txl.else_():
                    txl.ptx.atom.release.gpu.global_.add.u32(old, ptr, txl.uint32(1))
            return None
        if flip is not None:
            raise ValueError("flip= applies only to a sense-reversing Counter give")
        if completion == "init":
            if not (
                self.publication is None
                and isinstance(at, tuple)
                and len(at) == 2
                and tx is None
                and weight is None
            ):
                raise ValueError("Counter init give requires at=(word, launch value)")
            return None
        if completion != "thread" or tx is not None:
            raise ValueError("Counter supports only ordinary thread completion")
        ptr, target = self._position(at)
        if weight is not None and self.publication is not None:
            raise ValueError("weight= applies only to an additive Counter give")
        if isinstance(weight, (int, bool)) and (
            type(weight) is not int or not 1 <= weight <= 0x7FFFFFFF
        ):
            raise ValueError("Counter weight must be a positive int32 value without wraparound")
        if self.publication is not None:
            suffix = (
                "u32"
                if self._publication_dtype == "uint32"
                else "s64"
                if self._publication_dtype == "int64"
                else "s32"
            )
            txl.ptx[f"st.release.gpu.global.{suffix}"](
                ptr, txl.cast(target, self._publication_dtype)
            )
            return None
        dtype = str(self.words.dtype) if weight is not None else "uint32"
        suffix = "s32" if dtype == "int32" else "u32"
        delta = txl.cast(1 if weight is None else weight, dtype)
        old = txl.local_scalar(dtype, init=txl.cast(0, dtype))
        txl.ptx[f"atom.release.gpu.global.add.{suffix}"](old, ptr, delta)
        return old + delta == txl.cast(target, dtype)

    def _take(self, id, *, at=None):
        ptr, target = self._position(at)
        if self.sense:
            # Compared with what this thread's last give read (self._old), never with a value the
            # program passes.
            value = txl.local_scalar("uint32")
            txl.cuda.wait_until(
                value,
                ptr,
                txl.bitwise_and(txl.bitwise_xor(value, self._old), txl.uint32(0x80000000))
                != txl.uint32(0),
                scope="gpu",
                ptx_type="b32",
            )
            return
        if self.publication is not None:
            value = txl.local_scalar(self._publication_dtype)
            target = txl.cast(target, self._publication_dtype)
            predicate = txl.GE(value, target) if self.publication == "ge" else txl.EQ(value, target)
            if self._publication_dtype == "uint32":
                txl.cuda.wait_until(value, ptr, predicate, scope="gpu", ptx_type="b32")
            else:
                txl.cuda.wait_until(value, ptr, predicate, scope="gpu")
            return
        if self.poll == "relaxed":
            value = txl.local_scalar("uint32")
            expected = txl.local_scalar("uint32", init=txl.cast(target, "uint32"))
            txl.ptx.ld.relaxed.gpu.global_.u32(value, ptr)
            with txl.while_(value != expected):
                txl.ptx.ld.relaxed.gpu.global_.u32(value, ptr)
            txl.ptx.ld.acquire.gpu.global_.u32(value, ptr)
            return
        value = txl.local_scalar("int32")
        txl.cuda.wait_until(value, ptr, value >= target, "gpu", "global", "b32", 0)


class _GroupWait(LinkContract):
    _domain = "warp"
    _marker_resources = ()
    _milestones = ("full",)

    def _pending(self, at):
        if not isinstance(at, tuple) or len(at) not in (1, 2):
            raise ValueError("a group take requires at=(n,) or at=(n, milestone)")
        pending, milestone = at[0], at[1] if len(at) == 2 else "full"
        if type(pending) is not int or pending < 0:
            raise ValueError("a group take's pending count is a static nonnegative integer")
        if milestone not in self._milestones:
            raise ValueError(f"{type(self).__name__} take milestone is one of {self._milestones}")
        return pending, milestone

    def _give(self, id, *, at=None, completion, tx=None):
        if completion != "thread" or tx is not None or at is not None:
            raise ValueError(f"{type(self).__name__} give is one plain commit")
        self._commit()

    def _take(self, id, *, at=None):
        self._wait(*self._pending(at))

    def _marker_position(self, kind, id, at):
        pending, milestone = self._pending(at) if kind == "take" else (0, "full")
        return () if kind == "give" else (pending, int(milestone == "read"))


class BulkGroup(_GroupWait):
    _marker_launch = "bulk"
    _milestones = ("full", "read")

    def _commit(self):
        txl.ptx.cp.async_.bulk.commit_group()

    def _wait(self, pending, milestone):
        if milestone == "read":
            txl.ptx.cp.async_.bulk.wait_group.read(pending)
        else:
            txl.ptx.cp.async_.bulk.wait_group(pending)


class CpAsyncGroup(_GroupWait):
    _marker_launch = "cp_async"

    def _commit(self):
        txl.ptx.cp.async_.commit_group()

    def _wait(self, pending, milestone):
        txl.ptx.cp.async_.wait_group(pending)


class Lamport(LinkContract):
    """Records that carry their own readiness (impl-contracts §9). A record is
    ``width`` aligned bytes (4, 8 or 16) of ``element``-byte elements (1, 2 or 4);
    it is not ready while any element is ``sentinel``. No permission travels:
    ``owns=()`` always. The writer must never store the sentinel; a record that
    holds it after its give is never taken (a deadlock the checker reports).

    ``give(..., at=(ptr, words))`` stores ``width // 4`` uint32 words, as they
    are, with one strong store at ``scope``. ``init(at=ptr)`` stores the
    sentinel in every element. A take polls until no element is the sentinel:
    without ``report``, ``at=(ptr, w)`` loads the record into the ``width // 4``
    uint32 registers ``w``. With ``report=True`` (``scope="gpu"``, 16-byte
    records, the sentinel 0x80000000, 0x8000 or 0x80: the patterns of
    ``.mbarrier::report::validity::per_16bytes``), ``at=(src, dst, nbytes, bar,
    phase)`` copies ``nbytes`` of records into the shared memory ``dst`` with a
    validity-reporting bulk copy: lane 0 issues it on the ``layout::v1``
    mbarrier ``bar``, the warp waits; ``phase``, the barrier's phase bit (a
    uint32 local), is updated in place. A give is then one 128-bit store, since
    the copy samples one element of each record, and gives and inits are
    followed by ``fence.proxy.async.global``.
    """

    _domain = "grid"
    _marker_resources = ()

    def __init__(self, *, scope, width=16, element=4, sentinel=0x80000000, report=False):
        if scope not in ("gpu", "sys"):
            raise ValueError("Lamport scope is 'gpu' or 'sys'")
        if width not in (4, 8, 16):
            raise ValueError("a Lamport record is 4, 8 or 16 bytes")
        if element not in (1, 2, 4) or not 0 <= sentinel < 1 << (8 * element):
            raise ValueError(
                "a Lamport element is 1, 2 or 4 bytes, and the sentinel one of its values"
            )
        if report and (scope != "gpu" or width != 16 or sentinel != 0x80 << (8 * (element - 1))):
            raise ValueError(
                "a Lamport take with report= copies 16-byte records at GPU scope; "
                "the sentinel is 0x80000000, 0x8000 or 0x80 (the element's sign bit)"
            )
        self.scope, self.width, self.element, self.sentinel, self.report = (
            scope,
            width,
            element,
            sentinel,
            report,
        )
        mode = "lamport_report" if report else "lamport_load"
        self._marker_launch = f"{mode}:{element}:{sentinel:x}"

    def _marker_position(self, kind, id, at):
        """A give's words: the checker checks no element is the sentinel."""
        return self._operands(at, "give") if kind == "give" else ()

    @property
    def _words(self):
        return self.width // 4

    def _operands(self, at, what):
        """``at[1]``'s ``width // 4`` words: a list, a tuple or a local array."""
        if not isinstance(at, tuple) or len(at) != 2:
            raise ValueError(
                f"a Lamport {what} requires at=(ptr, words), {self._words} uint32 words"
            )
        words = at[1]
        if isinstance(words, (list, tuple)):
            if len(words) != self._words:
                raise ValueError(f"a Lamport {what} requires {self._words} uint32 words")
            return tuple(words)
        return tuple(words[k] for k in range(self._words))

    def _vector(self):
        return {1: "b32", 2: "v2.b32", 4: "v4.b32"}[self._words]

    def _filled(self):
        """A uint32 word with the sentinel in every element."""
        word = 0
        for k in range(4 // self.element):
            word |= self.sentinel << (8 * self.element * k)
        return txl.uint32(word)

    def _pending(self, words):
        """Whether any element of ``words`` is the sentinel."""
        mask, s = (1 << (8 * self.element)) - 1, self.sentinel
        hits = []
        for word in words:
            for k in range(4 // self.element):
                shift = 8 * self.element * k
                part = (
                    word
                    if self.element == 4
                    else txl.bitwise_and(txl.shift_right(word, txl.uint32(shift)), txl.uint32(mask))
                )
                hits.append(part == txl.uint32(s))
        pending = hits[0]
        for hit in hits[1:]:
            pending = txl.Or(pending, hit)
        return pending

    def _give(self, id, *, at=None, completion, tx=None):
        if completion != "thread" or tx is not None:
            raise ValueError("a Lamport give is a thread give")
        ptr, words = at[0], self._operands(at, "give")
        if self.report:
            packed = txl.local_scalar("uint128")
            txl.ptx.mov.b128(packed, *words)
            txl.ptx.st.relaxed.gpu.global_.b128(ptr, packed)
        else:
            txl.ptx[f"st.relaxed.{self.scope}.global.{self._vector()}"](ptr, *words)
        self._proxy_fence()

    def init(self, *, at=None):
        if at is None or isinstance(at, tuple):
            raise ValueError("a Lamport init requires at=ptr")
        fill = self._filled()
        txl.ptx[f"st.global.{self._vector()}"](at, *([fill] * self._words))
        self._proxy_fence()

    def _proxy_fence(self):
        """A copy take reads the record through the async proxy: the generic write
        needs a proxy fence (PTX 9.7.10.28.2)."""
        if self.report:
            txl.ptx.fence.proxy.async_.global_()

    def _take(self, id, *, at=None):
        if not self.report:
            ptr, w = at[0], self._operands(at, "take")
            load = txl.ptx[f"ld.relaxed.{self.scope}.global.{self._vector()}"]
            load(*w, ptr)
            with txl.while_(self._pending(w)):
                load(*w, ptr)
            return
        if not isinstance(at, tuple) or len(at) != 5:
            raise ValueError(
                "a Lamport take with report= requires at=(src, dst, nbytes, bar, phase)"
            )
        src, dst, nbytes, bar, phase = at
        copy = (
            "cp.async.bulk.relaxed.gpu.shared::cta.global.mbarrier::complete_tx::bytes"
            f".mbarrier::report::validity::per_16bytes::{self.sentinel:x}.b128"
        )
        nbytes = txl.cast(nbytes, "uint32")
        report = txl.local_scalar("uint32", init=txl.uint32(1))
        ready = txl.local_scalar("uint32")
        with txl.while_(report != txl.uint32(0)):
            with txl.if_(txl.lane_id() == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bar, nbytes)
                txl.ptx[copy](dst, src, nbytes, bar)
            txl.cuda.mbarrier_wait(bar, phase)
            txl.ptx["mbarrier.test_wait.parity.phase_type::primary.shared.b64"](
                ready, report, bar, phase
            )
            txl.assign(phase, txl.bitwise_xor(phase, txl.uint32(1)))


# Closed: a target-local object with init/give/take methods would silently
# extend the trusted base without a reusable contract proof. Cluster barriers
# and TCGEN pipeline order do not cross tasks.
LINK_CONTRACTS = frozenset(
    {
        Mbarrier,
        NamedBarrier,
        WarpSync,
        Counter,
        BulkGroup,
        CpAsyncGroup,
        Lamport,
    }
)
