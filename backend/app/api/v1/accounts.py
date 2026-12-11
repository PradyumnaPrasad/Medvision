"""Account lifecycle, persistent login throttling and profile management."""

from __future__ import annotations

import secrets
import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from backend.app.auth import (
    COOKIE,
    SESSION_SECONDS,
    current_user,
    hash_password,
    normalize_username,
    secure_cookies,
    token_hash,
    verify_password,
)
from backend.app.db import AuthSession, LoginAttempt, User, get_session

router = APIRouter(prefix="/auth", tags=["accounts"])


class Credentials(BaseModel):
    username: str = Field(max_length=40)
    password: str = Field(min_length=8, max_length=128)


class Signup(Credentials):
    display_name: str = Field(min_length=1, max_length=100)


class Profile(BaseModel):
    display_name: str = Field(min_length=1, max_length=100)
    institution: str = Field(default="", max_length=150)
    professional_title: str = Field(default="", max_length=100)


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class PublicUser(Profile):
    id: str
    username: str


def throttle(session: Session, request: Request, username: str) -> None:
    now = time.time()
    # Use peer address, never spoofable forwarded headers. Single-worker VPS default.
    key = token_hash((request.client.host if request.client else "unknown") + ":" + username)
    old = session.exec(select(LoginAttempt).where(LoginAttempt.created_at < now - 900)).all()
    for attempt in old:
        session.delete(attempt)
    attempts = session.exec(
        select(LoginAttempt).where(LoginAttempt.key == key, LoginAttempt.created_at >= now - 900)
    ).all()
    if len(attempts) >= (30 if username == "signup" else 10):
        session.commit()
        raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
    session.add(LoginAttempt(key=key, created_at=now))
    session.commit()


def new_session(session: Session, response: Response, user: User) -> User:
    now = time.time()
    for old in session.exec(select(AuthSession).where(AuthSession.expires_at <= now)).all():
        session.delete(old)
    token = secrets.token_urlsafe(32)
    session.add(
        AuthSession(token_hash=token_hash(token), user_id=user.id, expires_at=now + SESSION_SECONDS)
    )
    session.commit()
    response.set_cookie(
        COOKIE,
        token,
        httponly=True,
        secure=secure_cookies(),
        samesite="strict",
        max_age=SESSION_SECONDS,
        path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return user


@router.post("/signup", response_model=PublicUser, status_code=201)
def signup(
    body: Signup, request: Request, response: Response, session: Session = Depends(get_session)
):
    username = normalize_username(body.username)
    throttle(session, request, "signup")
    name = body.display_name.strip()
    if not name:
        raise HTTPException(422, "Display name is required.")
    user = User(
        id=secrets.token_hex(16),
        username=username,
        display_name=name,
        password_hash=hash_password(body.password),
        created_at=time.time(),
    )
    session.add(user)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "That username is unavailable.") from None
    return new_session(session, response, user)


@router.post("/login", response_model=PublicUser)
def login(
    body: Credentials, request: Request, response: Response, session: Session = Depends(get_session)
):
    username = normalize_username(body.username)
    throttle(session, request, username)
    user = session.exec(select(User).where(User.username == username)).first()
    # Perform the expensive hash even for unknown users to reduce timing differences.
    encoded = user.password_hash if user else hash_password("unused-dummy-password")
    valid = verify_password(body.password, encoded)
    if not user or not valid:
        raise HTTPException(401, "Incorrect username or password.")
    old = request.cookies.get(COOKIE)
    if old and (record := session.get(AuthSession, token_hash(old))):
        session.delete(record)
    return new_session(session, response, user)


@router.get("/me", response_model=PublicUser)
def me(user: User = Depends(current_user)):
    return user


@router.patch("/profile", response_model=PublicUser)
def profile(
    body: Profile, user: User = Depends(current_user), session: Session = Depends(get_session)
):
    if not body.display_name.strip():
        raise HTTPException(422, "Display name is required.")
    for name, value in body.model_dump().items():
        setattr(user, name, value.strip())
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@router.post("/password", status_code=204)
def password(
    body: PasswordChange,
    response: Response,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect.")
    user.password_hash = hash_password(body.new_password)
    session.add(user)
    for record in session.exec(select(AuthSession).where(AuthSession.user_id == user.id)).all():
        session.delete(record)
    session.commit()
    response.delete_cookie(
        COOKIE, path="/", secure=secure_cookies(), httponly=True, samesite="strict"
    )


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, session: Session = Depends(get_session)):
    token = request.cookies.get(COOKIE)
    if token and (record := session.get(AuthSession, token_hash(token))):
        session.delete(record)
        session.commit()
    response.delete_cookie(
        COOKIE, path="/", secure=secure_cookies(), httponly=True, samesite="strict"
    )
