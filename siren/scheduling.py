import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from types import TracebackType
from typing import Any


class Priority(IntEnum):
    FINAL = 0
    PREVIEW = 1


class PreviewRejectedError(Exception):
    code = "rejected"

    def __init__(self) -> None:
        super().__init__(self.code)


class PreviewSupersededError(PreviewRejectedError):
    code = "superseded"


class PreviewPreemptedError(PreviewRejectedError):
    code = "preempted"


@dataclass(eq=False)
class _Waiter:
    priority: Priority
    session_id: str | None
    future: asyncio.Future[None] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class InferenceGate:
    """One GPU slot shared by final and preview transcriptions.

    Final waiters always run before preview waiters. A final request entering
    the gate rejects every queued preview, and a preview rejects the queued
    preview it replaces (same session_id, or any other preview without one).
    The slot is handed straight to the next waiter on release, so no caller
    can barge past the queue.

    `async with gate:` acquires at FINAL priority, which keeps the gate a
    drop-in replacement for the asyncio.Semaphore(1) it replaced.
    """

    def __init__(self) -> None:
        self._held = False
        self._waiters: list[_Waiter] = []

    def locked(self) -> bool:
        return self._held

    def queued(self, priority: Priority | None = None) -> int:
        return sum(
            1
            for waiter in self._waiters
            if priority is None or waiter.priority == priority
        )

    async def acquire(
        self,
        priority: Priority = Priority.FINAL,
        *,
        session_id: str | None = None,
        abandon: asyncio.Future[Any] | None = None,
    ) -> bool:
        """Wait for the slot; return False if `abandon` finishes first.

        A queued preview raises PreviewSupersededError or PreviewPreemptedError
        when a newer preview or a final request displaces it.
        """
        if priority == Priority.FINAL:
            self._reject_previews(PreviewPreemptedError, lambda _: True)
        else:
            self._reject_previews(
                PreviewSupersededError,
                lambda waiter: waiter.session_id == session_id,
            )

        if not self._held:
            self._held = True
            return True

        waiter = _Waiter(priority, session_id)
        self._waiters.append(waiter)
        try:
            await asyncio.wait(
                [waiter.future] if abandon is None else [waiter.future, abandon],
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            self._withdraw(waiter)
            raise
        if waiter.future.done():
            waiter.future.result()
            if abandon is not None and abandon.done():
                self.release()
                return False
            if priority == Priority.PREVIEW:
                if self.queued(Priority.FINAL) > 0:
                    self.release()
                    raise PreviewPreemptedError()
                if any(
                    pending.priority == Priority.PREVIEW
                    and pending.session_id == session_id
                    for pending in self._waiters
                ):
                    self.release()
                    raise PreviewSupersededError()
            return True
        self._withdraw(waiter)
        return False

    def release(self) -> None:
        if not self._held:
            raise RuntimeError("InferenceGate released while not held")
        next_waiter = self._next_waiter()
        if next_waiter is None:
            self._held = False
            return
        self._waiters.remove(next_waiter)
        next_waiter.future.set_result(None)

    @asynccontextmanager
    async def slot(
        self,
        priority: Priority = Priority.FINAL,
        *,
        session_id: str | None = None,
        abandon: asyncio.Future[Any] | None = None,
    ) -> AsyncGenerator[bool]:
        """Hold the slot for the block; yields False if `abandon` won the wait."""
        held = await self.acquire(priority, session_id=session_id, abandon=abandon)
        try:
            yield held
        finally:
            if held:
                self.release()

    async def __aenter__(self) -> None:
        await self.acquire(Priority.FINAL)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def _withdraw(self, waiter: _Waiter) -> None:
        if waiter in self._waiters:
            self._waiters.remove(waiter)
        if not waiter.future.done():
            waiter.future.cancel()
        elif not waiter.future.cancelled() and waiter.future.exception() is None:
            self.release()

    def _next_waiter(self) -> _Waiter | None:
        pending = [waiter for waiter in self._waiters if not waiter.future.done()]
        if not pending:
            return None
        return min(pending, key=lambda waiter: waiter.priority)

    def _reject_previews(
        self,
        error: type[PreviewRejectedError],
        matches: Callable[[_Waiter], bool],
    ) -> None:
        rejected = [
            waiter
            for waiter in self._waiters
            if waiter.priority == Priority.PREVIEW and matches(waiter)
        ]
        for waiter in rejected:
            self._waiters.remove(waiter)
            if not waiter.future.done():
                waiter.future.set_exception(error())
