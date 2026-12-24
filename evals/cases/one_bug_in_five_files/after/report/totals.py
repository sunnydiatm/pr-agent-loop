from report.model import Row


def total_cents(rows: list[Row]) -> int:
    return sum(row.cents for row in rows)
