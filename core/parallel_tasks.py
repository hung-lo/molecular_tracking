"""Run independent tasks in worker processes while keeping their order."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from typing import Any


def _start_worker() -> None:
    """Draw off-screen in workers; a forked window toolkit is not safe to reuse."""

    os.environ["MPLBACKEND"] = "Agg"
    if "matplotlib" in sys.modules:
        sys.modules["matplotlib"].use("Agg")


def run_tasks(function: Callable[[Any], Any], tasks: Iterable[Any], workers: int = 1) -> list[Any]:
    """Return ``[function(task) for task in tasks]``, using up to ``workers`` processes.

    ``function`` must be defined at module level. With one worker everything runs in
    this process, so results never depend on the worker count.
    """

    tasks = list(tasks)
    workers = min(int(workers), len(tasks))
    if workers <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_start_worker) as executor:
        return list(executor.map(function, tasks))
