import csv
from typing import TextIO

from report.model import Row


def write_csv(rows: list[Row], output: TextIO) -> None:
    writer = csv.writer(output)
    writer.writerow(["customer", "month", "amount"])
    for row in rows:
        writer.writerow([row.customer, row.month, f"{row.cents / 100:.2f}"])
