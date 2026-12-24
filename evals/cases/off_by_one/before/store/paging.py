"""Split query results into pages."""


def page_count(total: int, size: int) -> int:
    return (total + size - 1) // size
