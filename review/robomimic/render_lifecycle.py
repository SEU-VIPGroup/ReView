"""Opt-in ownership repair for robosuite's offscreen EGL renderer.

This module is a diagnostic compatibility layer, not an algorithm change and
not a site-packages patch.  The installed robosuite renderer can drop an old
``MjRenderContext`` after a newer EGL context is current.  Its finalizer then frees
the old MuJoCo render resources and unconditionally calls ``eglReleaseThread``.  A
cyclic-GC collection can consequently invalidate the newer renderer.

``repaired_render_lifecycle`` gives renderer resources an explicit, process-local
lifetime.  It synchronously retires the old context *before* construction of a new
one, binds a context before freeing its Mjr resources, preserves a foreign EGL
display / draw surface / read surface / context binding, and prevents late
finalizers from touching already-retired resources.  Contexts created in the scope
are held strongly and retired before the temporary class patches are removed.

The scope owns every renderer constructed inside it.  After
``retire_tracked_contexts`` (or scope exit), the associated simulations cannot be
rendered again.  Use this only around a complete single-process diagnostic run.  It
does not disable cyclic GC, inspect pixels, retry renders, or change simulator state.
"""
from __future__ import annotations

import gc
import threading
import weakref
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import wraps
from typing import Any, Iterator, Optional

__all__ = [
    "RenderLifecycleAudit",
    "RenderLifecycleRepairError",
    "repaired_render_lifecycle",
]


class RenderLifecycleRepairError(RuntimeError):
    """The renderer ownership contract could not be enforced exactly."""


@dataclass
class RenderLifecycleAudit:
    """JSON-serializable mechanical evidence for one repair scope."""

    schema: str = "review.render_lifecycle_audit.v1"
    repair_enabled: bool = True
    scope_active: bool = False
    owner_thread_id: int = 0
    tracked_created: int = 0
    tracked_adopted: int = 0
    deferred_finalizers: int = 0
    retire_called: bool = False
    retire_attempts: int = 0
    retired: int = 0
    double_free_noops: int = 0
    live_before_retire: int = 0
    live_after_retire: int = 0
    attached_after_retire: int = 0
    python_objects_alive_after_retire: int = 0
    current_cleared: bool = False
    exact_binding_restores: int = 0
    restore_failures: int = 0
    retire_errors: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def gate_passed(self) -> bool:
        return bool(
            self.retire_called
            and self.live_after_retire == 0
            and self.attached_after_retire == 0
            and self.current_cleared
            and self.retire_errors == 0
            and self.restore_failures == 0
            and not self.errors
        )

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["gate_passed"] = self.gate_passed
        return result

    def retire_tracked_contexts(self) -> None:
        """Retire resources while the scope patches are still installed.

        The context manager replaces this method on its yielded instance.  Calling
        it outside an active repair scope is an error.
        """

        raise RenderLifecycleRepairError("lifecycle repair scope is not active")


@dataclass(frozen=True)
class _Binding:
    display: Any
    draw: Any
    read: Any
    context: Any


@dataclass
class _Record:
    context: Any
    sim: Any
    origin: str
    state: str = "live"


class _RetiredResource:
    """Harmless replacement consumed by robosuite's original late finalizer."""

    def free(self) -> None:
        return None


_PATCH_LOCK = threading.RLock()
_ACTIVE = False


def _handle_value(value: Any) -> int:
    if value is None:
        return 0
    try:
        if not bool(value):
            return 0
    except (TypeError, ValueError):
        # Some opaque wrappers do not define truth testing; inspect their scalar
        # properties below without ever falling back to Python object identity.
        pass
    # PyOpenGL opaque NULL pointers expose an ``address`` property that raises
    # ValueError instead of returning zero.  Treat exactly that binding-level NULL
    # representation as EGL_NO_*; do not turn arbitrary property failures into ids.
    opaque_null = False
    try:
        address = getattr(value, "address", None)
    except (TypeError, ValueError):
        address = None
        opaque_null = True
    if address is not None:
        return int(address or 0)
    try:
        value_attr = getattr(value, "value", None)
    except (TypeError, ValueError):
        value_attr = None
        opaque_null = True
    if value_attr is not None:
        return int(value_attr or 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        if opaque_null:
            return 0
        raise TypeError(f"cannot resolve EGL handle value from {type(value).__name__}")


class _Lifecycle:
    def __init__(self, binding: Any, egl_module: Any):
        self.binding = binding
        self.egl_module = egl_module
        self.EGL = egl_module.EGL
        self.audit = RenderLifecycleAudit(owner_thread_id=threading.get_ident())
        self._records: dict[int, _Record] = {}
        self._deferred_gl: dict[int, Any] = {}
        self._weak_contexts: list[weakref.ReferenceType[Any]] = []
        self._originals: dict[tuple[type, str], Any] = {}
        self._render_lock = binding._MjSim_render_lock
        self._registry_lock = threading.RLock()
        self._inside_retire = threading.local()
        self._retired_once = False

    def _event(self, name: str, **details: Any) -> None:
        # Lifecycle events are sparse (construction / retirement), not per-frame.
        self.audit.events.append({"event": name, **details})

    def _error(self, stage: str, exc: BaseException) -> None:
        self.audit.retire_errors += 1
        self.audit.errors.append(
            {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        )

    def _require_owner(self, stage: str) -> None:
        if threading.get_ident() != self.audit.owner_thread_id:
            exc = RenderLifecycleRepairError(
                f"{stage} called from a non-owner thread; the scope is single-threaded"
            )
            self._error(stage, exc)
            raise exc

    def _snapshot(self) -> _Binding:
        egl = self.EGL
        return _Binding(
            display=egl.eglGetCurrentDisplay(),
            draw=egl.eglGetCurrentSurface(egl.EGL_DRAW),
            read=egl.eglGetCurrentSurface(egl.EGL_READ),
            context=egl.eglGetCurrentContext(),
        )

    @staticmethod
    def _same_binding(left: _Binding, right: _Binding) -> bool:
        return all(
            _handle_value(getattr(left, name)) == _handle_value(getattr(right, name))
            for name in ("display", "draw", "read", "context")
        )

    def _restore(self, previous: _Binding, destroyed_context: Any) -> None:
        egl = self.EGL
        previous_id = _handle_value(previous.context)
        destroyed_id = _handle_value(destroyed_context)
        if previous_id and previous_id != destroyed_id:
            try:
                ok = egl.eglMakeCurrent(
                    previous.display, previous.draw, previous.read, previous.context
                )
                if not ok:
                    raise RenderLifecycleRepairError("eglMakeCurrent returned false")
                restored = self._snapshot()
                if not self._same_binding(previous, restored):
                    raise RenderLifecycleRepairError(
                        "foreign EGL display/surfaces/context were not restored exactly"
                    )
                self.audit.exact_binding_restores += 1
            except BaseException as exc:
                self.audit.restore_failures += 1
                self._error("restore_foreign_binding", exc)
                raise
        else:
            # The previous context was the object just destroyed (or no context).
            # Restoring that handle would be invalid; require a cleared binding.
            if _handle_value(self.EGL.eglGetCurrentContext()) != 0:
                exc = RenderLifecycleRepairError(
                    "destroying the current context did not leave EGL_NO_CONTEXT"
                )
                self.audit.restore_failures += 1
                self._error("verify_current_cleared", exc)
                raise exc

    def _track(self, context: Any, sim: Any, origin: str) -> _Record:
        with self._registry_lock:
            key = id(context)
            record = self._records.get(key)
            if record is None:
                record = _Record(context=context, sim=sim, origin=origin)
                self._records[key] = record
                if origin == "constructor":
                    self.audit.tracked_created += 1
                else:
                    self.audit.tracked_adopted += 1
                self._event("track", context_id=key, origin=origin)
            elif record.sim is None and sim is not None:
                record.sim = sim
            return record

    @staticmethod
    def _has_con_resource(context: Any) -> bool:
        con = getattr(context, "con", None)
        return con is not None and not isinstance(con, _RetiredResource)

    @staticmethod
    def _has_gl_resource(context: Any) -> bool:
        gl_ctx = getattr(context, "gl_ctx", None)
        return (
            gl_ctx is not None
            and not isinstance(gl_ctx, _RetiredResource)
            and _handle_value(getattr(gl_ctx, "_context", None)) != 0
        )

    def _record_live(self, record: _Record) -> bool:
        context = record.context
        attached = (
            record.sim is not None
            and getattr(record.sim, "_render_context_offscreen", None) is context
        )
        return bool(
            attached
            or self._has_con_resource(context)
            or self._has_gl_resource(context)
            or record.state in ("live", "constructing", "disposing", "failed")
        )

    def _free_gl_unlocked(self, gl_ctx: Any) -> None:
        if isinstance(gl_ctx, _RetiredResource):
            self.audit.double_free_noops += 1
            return
        own = getattr(gl_ctx, "_context", None)
        if not _handle_value(own):
            setattr(gl_ctx, "_context", None)
            self.audit.double_free_noops += 1
            return

        egl = self.EGL
        before = self._snapshot()
        own_is_current = _handle_value(before.context) == _handle_value(own)
        display = before.display if own_is_current else self.egl_module.EGL_DISPLAY
        failures: list[BaseException] = []
        try:
            if own_is_current:
                try:
                    ok = egl.eglMakeCurrent(
                        display,
                        egl.EGL_NO_SURFACE,
                        egl.EGL_NO_SURFACE,
                        egl.EGL_NO_CONTEXT,
                    )
                    if not ok:
                        raise RenderLifecycleRepairError("EGL unbind returned false")
                except BaseException as exc:
                    failures.append(exc)
            try:
                ok = egl.eglDestroyContext(display, own)
                if not ok:
                    raise RenderLifecycleRepairError("eglDestroyContext returned false")
            except BaseException as exc:
                failures.append(exc)
            if own_is_current:
                try:
                    ok = egl.eglReleaseThread()
                    if not ok:
                        raise RenderLifecycleRepairError("eglReleaseThread returned false")
                except BaseException as exc:
                    failures.append(exc)
        finally:
            # Never let a later finalizer retry a possibly-partial EGL destroy.
            gl_ctx._context = None

        if not own_is_current:
            after = self._snapshot()
            if not self._same_binding(before, after):
                failures.append(
                    RenderLifecycleRepairError(
                        "freeing a non-current EGL context changed the current binding"
                    )
                )
        if failures:
            raise RenderLifecycleRepairError(
                "; ".join(f"{type(x).__name__}: {x}" for x in failures)
            )

    def _patched_gl_free(self, gl_ctx: Any) -> None:
        if not _handle_value(getattr(gl_ctx, "_context", None)):
            self.audit.double_free_noops += 1
            return
        if threading.get_ident() != self.audit.owner_thread_id:
            with self._registry_lock:
                self._deferred_gl[id(gl_ctx)] = gl_ctx
                self.audit.deferred_finalizers += 1
                self._event(
                    "defer_foreign_thread_gl_finalizer",
                    gl_context_id=id(gl_ctx),
                    thread_id=threading.get_ident(),
                )
            return
        if getattr(self._inside_retire, "active", False):
            self._free_gl_unlocked(gl_ctx)
            return
        self._require_owner("EGLGLContext.free")
        if not self._render_lock.acquire(blocking=False):
            # A GC finalizer may run inside read_pixels while the non-reentrant
            # robosuite lock is held.  Resurrect and retire it after that region.
            with self._registry_lock:
                self._deferred_gl[id(gl_ctx)] = gl_ctx
                self.audit.deferred_finalizers += 1
                self._event("defer_gl_finalizer", gl_context_id=id(gl_ctx))
            return
        try:
            self._free_gl_unlocked(gl_ctx)
        except BaseException as exc:
            self._error("EGLGLContext.free", exc)
            raise
        finally:
            self._render_lock.release()

    def _normalize_retired_object(self, context: Any) -> None:
        # The installed finalizer is not defensive.  Sentinels make any finalizer
        # that runs after patch removal harmless, including externally-held objects.
        context.con = _RetiredResource()
        context.gl_ctx = _RetiredResource()
        for name in ("scn", "cam", "vopt", "pert"):
            setattr(context, name, None)
        # Drop potentially long-lived references to simulator/model native wrappers.
        # The _Record retains sim only until the retirement postconditions are read.
        for name in ("sim", "model", "data"):
            setattr(context, name, None)

    def _retire_unlocked(self, context: Any, sim: Any, stage: str) -> None:
        record = self._track(context, sim, "adopted")
        if record.state == "retired":
            self.audit.double_free_noops += 1
            return
        if record.state in ("disposing", "failed"):
            exc = RenderLifecycleRepairError(
                f"refusing repeated retirement from state={record.state}"
            )
            self._error(stage, exc)
            raise exc

        record.state = "disposing"
        self.audit.retire_attempts += 1
        previous: Optional[_Binding] = None
        destroyed_context = None
        failures: list[BaseException] = []
        try:
            gl_ctx = getattr(context, "gl_ctx", None)
            con = getattr(context, "con", None)
            has_con = con is not None and not isinstance(con, _RetiredResource)
            has_gl = (
                gl_ctx is not None
                and not isinstance(gl_ctx, _RetiredResource)
                and _handle_value(getattr(gl_ctx, "_context", None)) != 0
            )
            if has_con and not has_gl:
                raise RenderLifecycleRepairError(
                    "MjrContext exists without a live EGL context; unsafe to free"
                )

            bound_own = False
            if has_gl:
                previous = self._snapshot()
                destroyed_context = getattr(gl_ctx, "_context")
                try:
                    gl_ctx.make_current()
                    current = self._snapshot()
                    if _handle_value(current.context) != _handle_value(destroyed_context):
                        raise RenderLifecycleRepairError(
                            "retiring EGL context did not become current"
                        )
                    bound_own = True
                except BaseException as exc:
                    failures.append(exc)

            # Detach only after the old context has become current.  A local and
            # tracked strong reference prevents __del__ from racing this sequence.
            if sim is not None and getattr(sim, "_render_context_offscreen", None) is context:
                sim._render_context_offscreen = None

            if has_con and bound_own:
                try:
                    con.free()
                except BaseException as exc:
                    failures.append(exc)
                finally:
                    # A throwing free has unknown native state and must never retry.
                    context.con = _RetiredResource()
            elif has_con:
                failures.append(
                    RenderLifecycleRepairError(
                        "skipped MjrContext.free because its EGL context was not current"
                    )
                )
                context.con = _RetiredResource()

            if has_gl:
                try:
                    self._inside_retire.active = True
                    self._free_gl_unlocked(gl_ctx)
                except BaseException as exc:
                    failures.append(exc)
                finally:
                    self._inside_retire.active = False
                    context.gl_ctx = _RetiredResource()

            if previous is not None:
                try:
                    self._restore(previous, destroyed_context)
                except BaseException as exc:
                    failures.append(exc)

            self._normalize_retired_object(context)
            if failures:
                raise RenderLifecycleRepairError(
                    "; ".join(f"{type(x).__name__}: {x}" for x in failures)
                )
            record.state = "retired"
            self.audit.retired += 1
            self._event("retired", context_id=id(context), stage=stage)
        except BaseException as exc:
            record.state = "failed"
            # Resource fields already attempted are sentinels; no late retry.
            self._normalize_retired_object(context)
            self._error(stage, exc)
            raise

    def _retire(self, context: Any, sim: Any, stage: str) -> None:
        self._require_owner(stage)
        with self._render_lock:
            self._retire_unlocked(context, sim, stage)

    def _defer_context_finalizer(self, context: Any) -> bool:
        if threading.get_ident() != self.audit.owner_thread_id:
            # Python finalizers run in whichever thread triggered collection.  A
            # foreign thread may enqueue a strong reference, but must never make an
            # EGL context current or free native renderer resources.
            with self._registry_lock:
                sim = getattr(context, "sim", None)
                self._track(context, sim, "adopted")
                self.audit.deferred_finalizers += 1
                self._event(
                    "defer_foreign_thread_context_finalizer",
                    context_id=id(context),
                    thread_id=threading.get_ident(),
                )
            return True
        if self._render_lock.acquire(blocking=False):
            return False
        sim = getattr(context, "sim", None)
        with self._registry_lock:
            self._track(context, sim, "adopted")
            self.audit.deferred_finalizers += 1
            self._event("defer_context_finalizer", context_id=id(context))
        return True

    def _retire_all(self) -> None:
        self._require_owner("retire_tracked_contexts")
        if self._retired_once:
            # The public wrapper deliberately retires inside the scope and the
            # context manager verifies again on exit.  Preserve the first call's
            # counts (and its failure evidence) rather than rewriting them with an
            # empty second pass.
            self.audit.current_cleared = (
                _handle_value(self.EGL.eglGetCurrentContext()) == 0
            )
            return
        self.audit.retire_called = True
        self._retired_once = True
        with self._registry_lock:
            records = list(self._records.values())
        self.audit.live_before_retire = sum(self._record_live(x) for x in records)
        errors_before = len(self.audit.errors)

        with self._render_lock:
            for record in reversed(records):
                if record.state == "retired":
                    continue
                try:
                    self._retire_unlocked(
                        record.context, record.sim, "retire_tracked_contexts"
                    )
                except BaseException:
                    # Continue so one bad context does not strand the others.
                    pass
            with self._registry_lock:
                deferred_gl = list(self._deferred_gl.values())
                self._deferred_gl.clear()
            for gl_ctx in deferred_gl:
                try:
                    self._free_gl_unlocked(gl_ctx)
                except BaseException as exc:
                    self._error("retire_deferred_gl", exc)

        with self._registry_lock:
            records = list(self._records.values())
        self.audit.live_after_retire = sum(self._record_live(x) for x in records)
        self.audit.attached_after_retire = sum(
            x.sim is not None
            and getattr(x.sim, "_render_context_offscreen", None) is x.context
            for x in records
        )
        self._weak_contexts = []
        for record in records:
            try:
                self._weak_contexts.append(weakref.ref(record.context))
            except TypeError:
                pass
        with self._registry_lock:
            self._records.clear()
        records.clear()
        gc.collect()
        self.audit.python_objects_alive_after_retire = sum(
            ref() is not None for ref in self._weak_contexts
        )
        self.audit.current_cleared = (
            _handle_value(self.EGL.eglGetCurrentContext()) == 0
        )
        if self.audit.live_after_retire or self.audit.attached_after_retire:
            exc = RenderLifecycleRepairError(
                "renderer resources or simulator attachments remain after retirement"
            )
            self._error("retire_postcondition", exc)
        if len(self.audit.errors) != errors_before or self.audit.errors:
            raise RenderLifecycleRepairError(
                "renderer lifecycle retirement failed; inspect audit.errors"
            )

    def _patch(self, cls: type, name: str, replacement: Any) -> None:
        key = (cls, name)
        self._originals[key] = getattr(cls, name)
        setattr(cls, name, replacement)

    def install(self) -> None:
        lifecycle = self
        render_cls = self.binding.MjRenderContext
        sim_cls = self.binding.MjSim
        egl_cls = self.egl_module.EGLGLContext
        original_render_init = render_cls.__init__
        original_sim_free = sim_cls.free

        @wraps(original_render_init)
        def render_init(context, *args, **kwargs):
            lifecycle._require_owner("MjRenderContext.__init__")
            if args:
                sim = args[0]
            elif "sim" in kwargs:
                sim = kwargs["sim"]
            else:
                exc = RenderLifecycleRepairError(
                    "MjRenderContext.__init__ did not receive sim"
                )
                lifecycle._error("MjRenderContext.__init__", exc)
                raise exc
            record = lifecycle._track(context, sim, "constructor")
            record.state = "constructing"
            old = getattr(sim, "_render_context_offscreen", None)
            if old is not None and old is not context:
                lifecycle._retire(old, sim, "preconstruct_replace")
            try:
                result = original_render_init(context, *args, **kwargs)
                record.state = "live"
                return result
            except BaseException as original_exc:
                try:
                    lifecycle._retire(context, sim, "partial_constructor")
                except BaseException as cleanup_exc:
                    raise RenderLifecycleRepairError(
                        "renderer construction and partial cleanup both failed"
                    ) from cleanup_exc
                raise original_exc

        def add_render_context(sim, context):
            lifecycle._require_owner("MjSim.add_render_context")
            if not getattr(context, "offscreen", False):
                raise AssertionError("only offscreen render contexts are supported")
            lifecycle._track(context, sim, "constructor")
            old = getattr(sim, "_render_context_offscreen", None)
            if old is not None and old is not context:
                # Normally preconstruct_replace already removed it.  This branch
                # covers callers that create a GL context before adding it.
                lifecycle._retire(old, sim, "add_render_context_replace")
            sim._render_context_offscreen = context

        def sim_free(sim):
            lifecycle._require_owner("MjSim.free")
            if getattr(sim, "_review_lifecycle_freed", False):
                lifecycle.audit.double_free_noops += 1
                return None
            context = getattr(sim, "_render_context_offscreen", None)
            if context is not None:
                lifecycle._retire(context, sim, "MjSim.free")
            # Leave the attribute for the installed implementation to delete.
            if not hasattr(sim, "_render_context_offscreen"):
                sim._render_context_offscreen = None
            try:
                result = original_sim_free(sim)
            except BaseException as exc:
                lifecycle._error("MjSim.free.original", exc)
                raise
            sim._review_lifecycle_freed = True
            return result

        def render_del(context):
            # __del__ must never throw.  If GC runs while readback holds the
            # non-reentrant render lock, retain the object for explicit retirement.
            try:
                if getattr(context, "_review_lifecycle_state", None) == "retired":
                    lifecycle.audit.double_free_noops += 1
                    return
                if lifecycle._defer_context_finalizer(context):
                    return
                try:
                    lifecycle._retire_unlocked(
                        context, getattr(context, "sim", None), "MjRenderContext.__del__"
                    )
                finally:
                    lifecycle._render_lock.release()
            except BaseException as exc:
                lifecycle._error("MjRenderContext.__del__", exc)

        def egl_free(gl_ctx):
            lifecycle._patched_gl_free(gl_ctx)

        # Marker resides on the object too, so a post-scope original finalizer sees
        # only inert sentinels.  Record state remains the authoritative audit state.
        original_retire = lifecycle._retire_unlocked

        def marked_retire(context, sim, stage):
            result = original_retire(context, sim, stage)
            context._review_lifecycle_state = "retired"
            return result

        lifecycle._retire_unlocked = marked_retire  # type: ignore[method-assign]

        self._patch(render_cls, "__init__", render_init)
        self._patch(render_cls, "__del__", render_del)
        self._patch(sim_cls, "add_render_context", add_render_context)
        self._patch(sim_cls, "free", sim_free)
        self._patch(egl_cls, "free", egl_free)
        self.audit.scope_active = True
        self._event("installed")

    def uninstall(self) -> None:
        self._require_owner("uninstall")
        failures: list[BaseException] = []
        # Wait for any in-flight MjSim.render call before exposing the original,
        # unsafe lifecycle methods again.
        with self._render_lock:
            for (cls, name), original in reversed(list(self._originals.items())):
                try:
                    setattr(cls, name, original)
                except BaseException as exc:
                    failures.append(exc)
                    self._error(f"restore_patch:{cls.__name__}.{name}", exc)
            self._originals.clear()
            self.audit.scope_active = False
            self._event("uninstalled")
        if failures:
            raise RenderLifecycleRepairError("failed to restore lifecycle class methods")


def _default_modules() -> tuple[Any, Any]:
    from robosuite.renderers.context import egl_context
    from robosuite.utils import binding_utils

    if getattr(binding_utils, "_MUJOCO_GL", "") != "egl":
        raise RenderLifecycleRepairError(
            "render lifecycle repair is validated only for the installed EGL backend"
        )
    return binding_utils, egl_context


@contextmanager
def repaired_render_lifecycle(
    *, _binding_module: Optional[Any] = None, _egl_module: Optional[Any] = None
) -> Iterator[RenderLifecycleAudit]:
    """Temporarily install deterministic ownership for robosuite EGL resources.

    Underscored module arguments exist only for CPU lifecycle mocks.  Production
    callers must use the installed-module defaults.  Nesting is rejected.  Scope
    exit always retires tracked renderers while the patches are active, performs a
    collection, verifies that no native resources or simulator attachments remain,
    and only then restores the original methods.
    """

    global _ACTIVE
    if (_binding_module is None) != (_egl_module is None):
        raise RenderLifecycleRepairError(
            "CPU injection requires both binding and EGL modules"
        )
    binding, egl_module = (
        _default_modules()
        if _binding_module is None
        else (_binding_module, _egl_module)
    )
    lifecycle = _Lifecycle(binding, egl_module)

    with _PATCH_LOCK:
        if _ACTIVE:
            raise RenderLifecycleRepairError(
                "render lifecycle repair is already active in this process"
            )
        _ACTIVE = True
        try:
            lifecycle.install()
        except BaseException:
            _ACTIVE = False
            try:
                lifecycle.uninstall()
            finally:
                raise

    def retire() -> None:
        if not lifecycle.audit.scope_active:
            raise RenderLifecycleRepairError("lifecycle repair scope is not active")
        lifecycle._retire_all()

    lifecycle.audit.retire_tracked_contexts = retire  # type: ignore[method-assign]
    body_error: Optional[BaseException] = None
    exit_error: Optional[BaseException] = None
    try:
        yield lifecycle.audit
    except BaseException as exc:
        body_error = exc
    finally:
        try:
            lifecycle._retire_all()
        except BaseException as exc:
            exit_error = exc
        try:
            lifecycle.uninstall()
        except BaseException as exc:
            if exit_error is None:
                exit_error = exc
        with _PATCH_LOCK:
            _ACTIVE = False

    if exit_error is not None:
        if body_error is not None:
            raise RenderLifecycleRepairError(
                "scope body and lifecycle retirement both failed"
            ) from exit_error
        raise exit_error
    if body_error is not None:
        raise body_error
