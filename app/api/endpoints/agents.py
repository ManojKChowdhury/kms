from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api import deps
from app.core import security
from app.models.all_models import AgentKey, User
from app.schemas.all_schemas import AgentKeyCreate, AgentKeyCreatedOut, AgentKeyOut

router = APIRouter()


@router.post(
    "/", response_model=AgentKeyCreatedOut, status_code=status.HTTP_201_CREATED
)
def create_agent_key(
    key_in: AgentKeyCreate,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Generates a new secure API Key for external AI agents."""
    raw_key = security.generate_api_key()
    hashed_key = security.hash_api_key(raw_key)

    allowed = {"documents:read", "documents:write", "chat"}
    if not set(key_in.scopes).issubset(allowed):
        raise HTTPException(status_code=400, detail="Invalid API key scope")
    db_key = AgentKey(
        name=key_in.name,
        key_hash=hashed_key,
        owner_id=current_user.id,
        scopes=",".join(sorted(set(key_in.scopes))),
    )
    db.add(db_key)
    db.commit()
    db.refresh(db_key)

    # Attach raw key to the output schema to show the user once
    return AgentKeyCreatedOut(
        id=db_key.id,
        name=db_key.name,
        is_active=db_key.is_active,
        created_at=db_key.created_at,
        scopes=sorted(set(key_in.scopes)),
        api_key=raw_key,
    )


@router.get("/", response_model=list[AgentKeyOut])
def list_agent_keys(
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Lists all active and inactive API keys owned by the user."""
    return (
        db.query(AgentKey)
        .filter(AgentKey.owner_id == current_user.id)
        .order_by(AgentKey.created_at.desc())
        .all()
    )


@router.delete("/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def revoke_agent_key(
    key_id: int,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user),
):
    """Revokes (permanently deletes) an agent API Key."""
    db_key = (
        db.query(AgentKey)
        .filter(AgentKey.id == key_id, AgentKey.owner_id == current_user.id)
        .first()
    )
    if not db_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="API Key not found"
        )
    db.delete(db_key)
    db.commit()
    return None
