from shop.rates import get_rate


def total_in(currency: str, amount: float) -> float:
    """Convert an amount in euros. Raises ValueError for unknown currencies."""
    return round(amount * get_rate(currency), 2)
