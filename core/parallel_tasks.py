"""Run independent tasks in worker processes while keeping their order."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
import multiprocessing
import os
import pickle
import sys
import threading
import traceback
from typing import Any


def draw_off_screen() -> None:
    """Draw figures without a window system, here and in processes started from here.

    Workers need this because a forked window toolkit is not safe to reuse. Command-line
    scripts need it too: a window system can shift figures by a few pixels, so they would
    depend on which process drew them.
    """

    os.environ["MPLBACKEND"] = "Agg"
    if "matplotlib" in sys.modules:
        sys.modules["matplotlib"].use("Agg")


def _stop_with(parent) -> None:
    parent.join()
    os._exit(1)


def _start_pool_worker() -> None:
    """Also end with the parent process: after a crash there, a worker would wait forever."""

    draw_off_screen()
    threading.Thread(
        target=_stop_with, args=(multiprocessing.parent_process(),), daemon=True).start()


def run_tasks(function: Callable[[Any], Any], tasks: Iterable[Any], workers: int = 1) -> list[Any]:
    """Return ``[function(task) for task in tasks]``, using up to ``workers`` processes.

    ``function`` must be defined at module level. With one worker everything runs in
    this process, so results never depend on the worker count.
    """

    tasks = list(tasks)
    workers = min(int(workers), len(tasks))
    if workers <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_start_pool_worker) as executor:
        return list(executor.map(function, tasks))


def _run_and_send(connection, function, args, kwargs) -> None:
    draw_off_screen()
    try:
        outcome = (True, function(*args, **kwargs))
    except Exception as error:
        error.add_note(f"Raised in a background process:\n{traceback.format_exc()}")
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:
            error = RuntimeError(f"{type(error).__name__}: {error}\n{traceback.format_exc()}")
        outcome = (False, error)
    connection.send(outcome)
    connection.close()


class BackgroundTask:
    """Run ``function(*args, **kwargs)`` in its own process while this one continues.

    With ``background=False`` it runs here, right away. ``result()`` waits, then returns
    the value or raises the error. ``function`` must be defined at module level and may
    itself use :func:`run_tasks`.
    """

    def __init__(self, function: Callable[..., Any], *args: Any, background: bool = True, **kwargs: Any):
        self._process = None
        if not background:
            self._outcome = (True, function(*args, **kwargs))
            return
        self._outcome = None
        self._connection, sender = multiprocessing.Pipe(duplex=False)
        self._process = multiprocessing.Process(
            target=_run_and_send, args=(sender, function, args, kwargs))
        self._process.start()
        sender.close()

    def wait(self) -> None:
        """Wait for the process to end without raising its error."""

        if self._outcome is not None:
            return
        # Ask whether the process is alive instead of waiting for the pipe to close: its own
        # workers hold copies of the pipe, so it can stay open after the process was killed.
        while not self._connection.poll(0.5) and self._process.is_alive():
            pass
        received = None
        with suppress(EOFError):
            if self._connection.poll():
                received = self._connection.recv()
        self._connection.close()
        self._process.join()
        self._outcome = received or (False, RuntimeError(
            f"A background process stopped before it finished (exit code {self._process.exitcode})."))

    def result(self) -> Any:
        self.wait()
        succeeded, value = self._outcome
        if not succeeded:
            raise value
        return value
