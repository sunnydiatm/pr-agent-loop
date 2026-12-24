from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    customer: str
    month: str
    cents: int
