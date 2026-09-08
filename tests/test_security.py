from datetime import timedelta

from jose import jwt

from app.core.config import settings
from app.core.security import (
    create_access_token,
    generate_api_key,
    get_password_hash,
    hash_api_key,
    verify_password,
)


def test_password_hash_roundtrip():
    hashed = get_password_hash("s3cret-password")
    assert hashed != "s3cret-password"
    assert verify_password("s3cret-password", hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_generate_api_key_is_prefixed_and_unique():
    key_a = generate_api_key()
    key_b = generate_api_key()
    assert key_a.startswith("kms_")
    assert key_b.startswith("kms_")
    assert key_a != key_b


def test_hash_api_key_is_deterministic_sha256():
    key = "kms_example"
    first = hash_api_key(key)
    assert first == hash_api_key(key)
    assert len(first) == 64  # SHA-256 hex digest
    assert first != hash_api_key("kms_other")


def test_create_access_token_encodes_subject():
    token = create_access_token(subject="42", expires_delta=timedelta(minutes=5))
    payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    assert payload["sub"] == "42"
    assert "exp" in payload
