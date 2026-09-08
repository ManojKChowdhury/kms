import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_db
from app.core.config import settings
from app.core.database import Base
from app.main import app
from app.models.all_models import ProcessingJob

# Setup isolated test database engine pointing to our running postgres container
SQLALCHEMY_DATABASE_URL = settings.DATABASE_URL.replace("/kms", "/kms_test")
engine = create_engine(SQLALCHEMY_DATABASE_URL)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    # Attempt to create extension and tables in test database
    try:
        from sqlalchemy import text

        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        pytest.skip(f"Test database could not be initialized (Postgres offline?): {e}")
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def db_session():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def override_db(db_session):
    def _get_db():
        return db_session

    app.dependency_overrides[get_db] = _get_db
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "docs" in response.json()


def test_user_flow(client):
    # 1. Register a new user
    email = "test-user@kms.com"
    password = "supersecretpassword"

    reg_response = client.post(
        "/api/v1/auth/register", json={"email": email, "password": password}
    )
    assert reg_response.status_code == 201
    assert reg_response.json()["email"] == email

    # 2. Login user
    login_response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    )
    assert login_response.status_code == 200
    token = login_response.json()["access_token"]
    assert token is not None

    # 3. Retrieve user profile
    headers = {"Authorization": f"Bearer {token}"}
    profile_response = client.get("/api/v1/auth/me", headers=headers)
    assert profile_response.status_code == 200
    assert profile_response.json()["email"] == email


def test_agent_api_key_auth(client):
    # 1. Register user
    email = "agent-owner@kms.com"
    password = "agentownerpassword"
    client.post("/api/v1/auth/register", json={"email": email, "password": password})

    # 2. Login user
    login_res = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    )
    token = login_res.json()["access_token"]
    user_headers = {"Authorization": f"Bearer {token}"}

    # 3. Create Agent API Key
    key_name = "External Agent Tool"
    key_res = client.post(
        "/api/v1/agents/", json={"name": key_name}, headers=user_headers
    )
    assert key_res.status_code == 201
    api_key = key_res.json()["api_key"]
    assert api_key.startswith("kms_")

    # 4. List keys and check presence
    list_res = client.get("/api/v1/agents/", headers=user_headers)
    assert list_res.status_code == 200
    assert any(k["name"] == key_name for k in list_res.json())

    # 5. Access secured documents endpoint using API Key
    agent_headers = {"X-API-Key": api_key}
    doc_res = client.get("/api/v1/documents/", headers=agent_headers)
    assert doc_res.status_code == 200
    assert isinstance(doc_res.json(), list)

    upload_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"Grounded test content", "text/plain")},
        headers=agent_headers,
    )
    assert upload_res.status_code == 403


def test_upload_enqueues_durable_job(client, db_session):
    email = "uploader@kms.com"
    password = "uploader-password"
    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    login = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"A durable knowledge document.", "text/plain")},
        headers=headers,
    )
    assert response.status_code == 201
    assert response.json()["status"] == "pending"
    assert db_session.query(ProcessingJob).count() == 1
