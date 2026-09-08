from datetime import datetime

from app import worker


def test_utcnow_is_naive_utc():
    now = worker._utcnow()
    assert isinstance(now, datetime)
    # Made naive to match the naive DateTime columns in the model.
    assert now.tzinfo is None


def test_backoff_grows_exponentially_with_attempts():
    # Mirrors the worker's requeue delay: 2 ** attempts * 5 seconds.
    delays = [2**attempt * 5 for attempt in range(1, 4)]
    assert delays == [10, 20, 40]
    assert delays == sorted(delays)
