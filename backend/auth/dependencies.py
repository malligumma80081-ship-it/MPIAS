from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.auth.security import decode_access_token
from backend.database.repositories.user_repository import get_user_by_id
from backend.database.session import get_db

bearer_scheme = HTTPBearer(auto_error=False)
credentials_dependency = Depends(bearer_scheme)
db_dependency = Depends(get_db)

def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = credentials_dependency,
    db: Session = db_dependency
):
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"}
    )

    if credentials is None:
        raise credentials_error

    token = credentials.credentials
    payload = decode_access_token(token)

    if not payload or not payload.get("sub"):
        raise credentials_error

    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError):
        raise credentials_error

    user = get_user_by_id(db, user_id)

    if not user or not user.is_active:
        raise credentials_error

    return user

current_user_dependency = Depends(get_current_user)

def require_roles(*allowed_roles):

    def role_checker(
        current_user=current_user_dependency
    ):
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail="Insufficient permissions."
            )

        return current_user

    return role_checker