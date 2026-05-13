from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Awaitable, Coroutine

from starlette.websockets import WebSocket, WebSocketDisconnect

from .logger import logger


async def cancel_tasks(tasks: set[asyncio.Task[Any]], *, timeout: float = 10.0) -> None:
    if not tasks:
        return

    pending = {task for task in tasks if not task.done()}
    for task in pending:
        task.cancel()

    if pending:
        done, still_pending = await asyncio.wait(pending, timeout=timeout)
        for task in done:
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning("Background task failed during shutdown: %s", exc)

        for task in still_pending:
            logger.warning("Background task did not stop within %.1f seconds", timeout)

    tasks.clear()


async def close_websockets(websockets: set[WebSocket], *, code: int = 1001) -> None:
    while websockets:
        websocket = websockets.pop()
        try:
            await websocket.close(code=code)
        except (RuntimeError, WebSocketDisconnect):
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("WebSocket cleanup failed: %s", exc)


async def drain_queue(queue: asyncio.Queue[Any], *, timeout: float = 2.0) -> None:
    try:
        await asyncio.wait_for(queue.join(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("Async queue did not drain within %.1f seconds", timeout)
    except asyncio.CancelledError:
        raise

    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        else:
            queue.task_done()


@dataclass(slots=True)
class AppLifecycleState:
    shutdown_event: asyncio.Event = field(default_factory=asyncio.Event)
    background_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    websockets: set[WebSocket] = field(default_factory=set)
    queues: set[asyncio.Queue[Any]] = field(default_factory=set)
    executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=4, thread_name_prefix="hrbot"))

    def create_task(self, coro: Coroutine[Any, Any, Any], *, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro, name=name)
        self.background_tasks.add(task)
        task.add_done_callback(self._discard_task)
        return task

    def register_websocket(self, websocket: WebSocket) -> None:
        self.websockets.add(websocket)

    def unregister_websocket(self, websocket: WebSocket) -> None:
        self.websockets.discard(websocket)

    def register_queue(self, queue: asyncio.Queue[Any]) -> asyncio.Queue[Any]:
        self.queues.add(queue)
        return queue

    async def run_blocking(self, func: Any, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, func, *args)

    async def shutdown(self) -> None:
        self.shutdown_event.set()
        await cancel_tasks(self.background_tasks)
        await close_websockets(self.websockets)
        for queue in list(self.queues):
            await drain_queue(queue)
        self.queues.clear()
        self.executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _discard_task(task: asyncio.Task[Any]) -> None:
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.error("Background task crashed: %s", exc)
