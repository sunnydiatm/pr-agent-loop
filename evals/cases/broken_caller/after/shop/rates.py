RATES = {"EUR": 1.0, "USD": 1.1}


def get_rate(currency: str) -> float | None:
    return RATES.get(currency)
