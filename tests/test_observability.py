from fastapi.testclient import TestClient

from app.core.config import EMBEDDING_DIMENSIONS, settings
from app.main import app

client = TestClient(app)


def test_health_endpoint_is_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_request_id_header_is_echoed():
    response = client.get("/health")
    assert response.headers.get("X-Request-ID")


def test_request_id_header_is_preserved_when_provided():
    response = client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert response.headers.get("X-Request-ID") == "trace-123"


def test_embedding_dimension_matches_registry():
    expected = EMBEDDING_DIMENSIONS.get(
        settings.EMBEDDING_PROVIDER, EMBEDDING_DIMENSIONS["local"]
    )
    assert settings.EMBEDDING_DIMENSION == expected


def test_cors_origins_are_configured_as_list():
    assert isinstance(settings.BACKEND_CORS_ORIGINS, list)
    assert "http://localhost:4200" in settings.BACKEND_CORS_ORIGINS
