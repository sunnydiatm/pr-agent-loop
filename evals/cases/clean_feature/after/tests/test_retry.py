import pytest

from net.retry import with_retry


def test_returns_after_a_failure():
    results = [ConnectionError(), "ok"]

    def call():
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    assert with_retry(call, delay=0) == "ok"


def test_last_error_is_raised():
    def call():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError, match="down"):
        with_retry(call, attempts=2, delay=0)
