import re


def file_name(customer: str, month: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", customer)
    return f"{safe}-{month}.csv"
