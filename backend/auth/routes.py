from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

import backend.auth.schemas.user
from backend.auth.dependencies import get_current_user
from backend.auth.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from backend.database.repositories.user_repository import create_user, get_user_by_email
from backend.database.session import get_db
from backend.middleware.rate_limit import limiter

router = APIRouter(
    prefix="/api/v1/auth",
    tags=["Authentication"]
)

@router.post(
    "/register",
    response_model=backend.auth.schemas.user.UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register(
    data: backend.auth.schemas.user.UserRegister,
    db: Annotated[Session, Depends(get_db)]
):

    if get_user_by_email(db, data.email):
        raise HTTPException(
            status_code=409,
            detail="Email is already registered."
        )

    user = create_user(
        db=db,
        email=data.email,
        full_name=data.full_name,
        hashed_password=hash_password(data.password)
    )

    return user

@router.post(
    "/login",
    response_model=backend.auth.schemas.user.TokenResponse
)
@limiter.limit("5/minute")
def login(
    request: Request,
    data: backend.auth.schemas.user.UserLogin,
    db: Annotated[Session, Depends(get_db)]
):
    user = get_user_by_email(db, data.email)

    if (
        not user
        or not verify_password(data.password, user.hashed_password)
        or not user.is_active
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return backend.auth.schemas.user.TokenResponse(access_token=create_access_token(user.id))
@router.get(
    "/me",
    response_model=backend.auth.schemas.user.UserResponse
)
def get_profile(
    current_user: Annotated[backend.auth.schemas.user.UserResponse, Depends(get_current_user)]
):
    return current_user