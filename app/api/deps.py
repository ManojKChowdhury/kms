from collections.abc import Generator

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal
from app.core.security import hash_api_key
from app.models.all_models import AgentKey, User

# Re-use login URL for token requests
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_STR}/auth/login", auto_error=False
)

api_key_scheme = APIKeyHeader(name=settings.API_KEY_HEADER_NAME, auto_error=False)


def get_db() -> Generator[Session]:
    try:
        db = SessionLocal()
        yield db
    finally:
        db.close()


class SecurityContext:
    """Security context holding the resolved identity (User or Agent)."""

    def __init__(
        self, user: User, is_agent: bool = False, agent_key_id: int | None = None
    ):
        self.user = user  # The user requesting, or the owner of the API key
        self.is_agent = is_agent
        self.agent_key_id = agent_key_id


def get_current_identity(
    db: Session = Depends(get_db),
    token: str | None = Depends(oauth2_scheme),
    api_key: str | None = Depends(api_key_scheme),
) -> SecurityContext:

    # 1. Try resolving API Key first (typical for agent scripts)
    if api_key:
        hashed = hash_api_key(api_key)
        db_key = (
            db.query(AgentKey)
            .filter(AgentKey.key_hash == hashed, AgentKey.is_active == True)
            .first()
        )
        if not db_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or inactive API Key",
            )
        # Fetch the owner of this API Key
        owner = (
            db.query(User)
            .filter(User.id == db_key.owner_id, User.is_active == True)
            .first()
        )
        if not owner:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account associated with this API Key is inactive or deleted",
            )
        return SecurityContext(user=owner, is_agent=True, agent_key_id=db_key.id)

    # 2. Try resolving JWT Token (typical for frontend browser session)
    if token:
        try:
            payload = jwt.decode(
                token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
            )
            user_id: str = payload.get("sub")
            if user_id is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Could not validate credentials, subject missing",
                )
        except JWTError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials, invalid token structure",
            )

        user = (
            db.query(User)
            .filter(User.id == int(user_id), User.is_active == True)
            .first()
        )
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found or inactive",
            )
        return SecurityContext(user=user, is_agent=False)

    # 3. Neither provided
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated. Provide a JWT token in Authorization header or an API Key in X-API-Key header",
    )


def get_current_user(context: SecurityContext = Depends(get_current_identity)) -> User:
    """Dependency that specifically guarantees a User object (whether agent or normal user)."""
    return context.user
