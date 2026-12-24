from collections.abc import Callable

from report.model import Row

_cache: dict[str, list[Row]] = {}


def cached_rows(
    customer: str, month: str, load: Callable[[str, str], list[Row]]
) -> list[Row]:
    """Return a customer's rows for a month, loading them once."""
    if month not in _cache:
        _cache[month] = load(customer, month)
    return _cache[month]
