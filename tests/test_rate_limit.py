from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api import deps
from app.core.config import settings


def _context(user_id: int):
    return SimpleNamespace(user=SimpleNamespace(id=user_id))


def test_chat_rate_limit_allows_up_to_limit_then_blocks():
    user_id = 987654
    deps._chat_requests.pop(user_id, None)
    context = _context(user_id)

    for _ in range(settings.MAX_CHAT_REQUESTS_PER_MINUTE):
        assert deps.enforce_chat_rate_limit(context) is context

    with pytest.raises(HTTPException) as exc:
        deps.enforce_chat_rate_limit(context)
    assert exc.value.status_code == 429

    deps._chat_requests.pop(user_id, None)


def test_chat_rate_limit_is_per_user():
    deps._chat_requests.pop(111, None)
    deps._chat_requests.pop(222, None)

    deps.enforce_chat_rate_limit(_context(111))
    # A different user should be unaffected by the first user's usage.
    assert deps.enforce_chat_rate_limit(_context(222))

    deps._chat_requests.pop(111, None)
    deps._chat_requests.pop(222, None)
