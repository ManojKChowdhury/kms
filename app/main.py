import logging
import uuid

from fastapi import (
    Depends,
    FastAPI,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from jose import JWTError, jwt
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api import deps
from app.api.endpoints.agents import router as agent_router

# Import routers
from app.api.endpoints.auth import router as auth_router
from app.api.endpoints.documents import router as doc_router
from app.core.config import settings
from app.core.database import engine
from app.core.logging_config import configure_logging, request_id_ctx
from app.models.all_models import User
from app.services.websocket_manager import ws_manager

# Setup structured logging with request-id correlation
configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME, openapi_url=f"{settings.API_V1_STR}/openapi.json"
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Assigns a request id per request for log correlation and echoes it back."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = request_id_ctx.set(request_id)
    try:
        response = await call_next(request)
    finally:
        request_id_ctx.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", settings.API_KEY_HEADER_NAME],
)

# Include HTTP API routes
app.include_router(
    auth_router, prefix=f"{settings.API_V1_STR}/auth", tags=["Authentication"]
)
app.include_router(
    doc_router, prefix=f"{settings.API_V1_STR}/documents", tags=["Documents"]
)
app.include_router(
    agent_router, prefix=f"{settings.API_V1_STR}/agents", tags=["AI Agents"]
)


# WebSocket Live Updates Endpoint
@app.websocket("/api/v1/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    token: str | None = Query(None),
    db: Session = Depends(deps.get_db),
):
    """Establishes real-time communication channel. Requires client to pass query param: ?token=<JWT>"""
    if not token:
        logger.warning(
            "Rejected WebSocket connection: No JWT token query parameter provided."
        )
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    try:
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        user_id_str: str = payload.get("sub")
        if not user_id_str:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        user_id = int(user_id_str)
    except (JWTError, ValueError, TypeError) as e:
        logger.warning("Rejected WebSocket connection: Invalid JWT token. Error: %s", e)
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    user = db.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
    if not user:
        logger.warning(
            f"Rejected WebSocket connection: User ID {user_id} not active or not found."
        )
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    # Register socket connection
    await ws_manager.connect(websocket, user.id)
    logger.info(f"WebSocket client connected: User ID {user.id}")

    try:
        while True:
            # Keep socket open and process any client-side messages
            data = await websocket.receive_text()
            # Basic heartbeat logic: client can ping and server pong
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        # Normal client disconnect or network drop
        logger.info("WebSocket client disconnected: User ID %s", user.id)
    except Exception:
        # Unexpected error; log with context so failures are diagnosable
        logger.exception("WebSocket error for User ID %s", user.id)
    finally:
        ws_manager.disconnect(websocket, user.id)


@app.get("/")
def root_endpoint():
    return {
        "message": "Welcome to the AI-Powered Knowledge Management System API",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check():
    """Liveness probe: returns OK if the process is running."""
    return {"status": "ok"}


@app.get("/ready", tags=["Health"])
def readiness_check():
    """Readiness probe: verifies database connectivity before serving traffic."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        logger.exception("Readiness check failed: database unreachable")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable", "database": "unreachable"},
        )
    return {"status": "ready", "database": "ok"}
