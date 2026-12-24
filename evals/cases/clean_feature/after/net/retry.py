import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def with_retry(call: Callable[[], T], attempts: int = 3, delay: float = 0.5) -> T:
    """Repeat a call that fails to connect, waiting longer each time."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(1, attempts):
        try:
            return call()
        except ConnectionError:
            time.sleep(delay * attempt)
    return call()
