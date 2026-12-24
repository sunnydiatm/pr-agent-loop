"""Split query results into pages."""


def page_count(total: int, size: int) -> int:
    return (total + size - 1) // size


def get_page(items: list, page: int, size: int) -> list:
    """Return a page of items. The first page is number 1."""
    if page < 1:
        raise ValueError("page must be at least 1")
    start = page * size
    return items[start : start + size]
