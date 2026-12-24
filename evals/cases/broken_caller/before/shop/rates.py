RATES = {"EUR": 1.0, "USD": 1.1}


def get_rate(currency: str) -> float:
    if currency not in RATES:
        raise ValueError(f"Unknown currency: {currency}")
    return RATES[currency]
