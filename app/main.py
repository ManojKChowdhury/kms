import logging

from fastapi import Depends, FastAPI, Query, WebSocket, status
from fastapi.middleware.cors import CORSMiddleware
from jose import jwt
from sqlalchemy.orm import Session

from app.api import deps
from app.api.endpoints.agents import router as agent_router

# Import routers
from app.api.endpoints.auth import router as auth_router
from app.api.endpoints.documents import router as doc_router
from app.core.config import settings
from app.core.database import Base, engine, init_db
from app.models.all_models import User
from app.services.websocket_manager import ws_manager

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Ensure postgres extension and database tables are created on startup
try:
    init_db()
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialized and tables created successfully.")
except Exception as e:
    logger.critical(f"Failed database startup initialization: {e}", exc_info=True)

app = FastAPI(
    title=settings.PROJECT_NAME, openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

# CORS Policy
origins = [
    "http://localhost:4200",  # Angular default local server
    "http://127.0.0.1:4200",
    "http://localhost",
    "http://localhost:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
    except Exception as e:
        logger.warning(f"Rejected WebSocket connection: Invalid JWT token. Error: {e}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    user = db.query(User).filter(User.id == user_id, User.is_active == True).first()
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
    except Exception:
        # Client disconnect or network drop
        pass
    finally:
        ws_manager.disconnect(websocket, user.id)
        logger.info(f"WebSocket client disconnected: User ID {user.id}")


@app.get("/")
def root_endpoint():
    return {
        "message": "Welcome to the AI-Powered Knowledge Management System API",
        "docs": "/docs",
    }
