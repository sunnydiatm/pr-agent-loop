import re

_SEPARATORS = re.compile(r"[^a-z0-9]+")


def slugify(title: str) -> str:
    return _SEPARATORS.sub("-", title.lower()).strip("-")
