from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import UserORM, get_db
from app.services.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
bearer_scheme = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    login: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    login: str = Field(pattern=r"^[a-zA-Z0-9_.-]{3,32}$")
    password: str = Field(min_length=4, max_length=128)
    fullName: Optional[str] = Field(default=None, max_length=120)


def _serialize_user(user: UserORM) -> dict[str, Any]:
    return {
        "id": user.id,
        "login": user.login,
        "fullName": user.full_name,
        "role": user.role,
        "roleLabel": user.role_label,
    }


def _find_user_by_login(db: Session, login_val: str) -> Optional[UserORM]:
    return db.query(UserORM).filter(func.lower(UserORM.login) == login_val.strip().lower()).first()


def seed_default_users(db: Session) -> None:
    defaults = [
        ("testov_iv", "1234", "testov_iv", "contextologist", "Контекстолог"),
        ("sokolov_an", "admin", "sokolov_an", "admin", "Администратор"),
    ]
    for login_val, pwd, full_name, role, role_label in defaults:
        if _find_user_by_login(db, login_val) is None:
            db.add(
                UserORM(
                    login=login_val,
                    password_hash=hash_password(pwd),
                    full_name=full_name,
                    role=role,
                    role_label=role_label,
                    assigned_projects="",
                    status="Активен",
                )
            )
    db.commit()


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> UserORM:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Требуется авторизация",
        )
    payload = decode_access_token(credentials.credentials)
    if payload is None or "uid" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Сессия истекла или токен недействителен",
        )
    user = db.query(UserORM).filter(UserORM.id == int(payload["uid"])).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Пользователь не найден",
        )
    if user.status == "Заблокирован":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Учётная запись заблокирована",
        )
    return user


@router.post("/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    user = _find_user_by_login(db, payload.login)
    if user is None or not verify_password(payload.password, user.password_hash):
        return {"ok": False, "error": "Неверный логин или пароль"}
    if user.status == "Заблокирован":
        return {"ok": False, "error": "Учётная запись заблокирована"}
    token = create_access_token({"sub": user.login, "role": user.role, "uid": user.id})
    return {"ok": True, "token": token, "user": _serialize_user(user)}


@router.post("/register")
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    clean_login = payload.login.strip()
    if _find_user_by_login(db, clean_login) is not None:
        return {"ok": False, "error": "Пользователь с таким логином уже существует"}

    display_name = (payload.fullName or "").strip() or clean_login
    user = UserORM(
        login=clean_login,
        password_hash=hash_password(payload.password),
        full_name=display_name,
        role="contextologist",
        role_label="Контекстолог",
        assigned_projects="",
        status="Активен",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token({"sub": user.login, "role": user.role, "uid": user.id})
    return {"ok": True, "token": token, "user": _serialize_user(user)}


@router.get("/me")
def get_me(current_user: UserORM = Depends(get_current_user)) -> dict[str, Any]:
    return {"ok": True, "user": _serialize_user(current_user)}