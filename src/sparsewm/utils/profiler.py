from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator


@contextlib.contextmanager
def time_block(name: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        print(f"{name}: {elapsed:.3f}s")
