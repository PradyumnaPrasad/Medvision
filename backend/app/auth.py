"""Opaque, revocable SQLite sessions; no credentials or tokens in browser storage."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time

from fastapi import Depends, HTTPException, Request
from sqlmodel import Session

from backend.app.db import AuthSession, User, get_session

COOKIE = "medvision_session"
SESSION_SECONDS = 60 * 60 * 24 * 7


def normalize_username(value: str) -> str:
    value = value.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,39}", value):
        raise HTTPException(
            422, "Username must be 3-40 letters, numbers, dots, underscores or hyphens."
        )
    return value


def hash_password(password: str) -> str:
    if not 8 <= len(password) <= 128:
        raise HTTPException(422, "Password must contain 8-128 characters.")
    salt = secrets.token_hex(16)
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
    return f"scrypt${salt}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        _, salt, expected = encoded.split("$")
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
        return hmac.compare_digest(digest.hex(), expected)
    except (ValueError, TypeError):
        return False


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def current_user(request: Request, session: Session = Depends(get_session)) -> User:
    token = request.cookies.get(COOKIE, "")
    record = session.get(AuthSession, token_hash(token)) if token else None
    user = session.get(User, record.user_id) if record and record.expires_at > time.time() else None
    if user is None:
        raise HTTPException(401, "Please sign in to continue.")
    return user


def secure_cookies() -> bool:
    return os.getenv("MEDVISION_SECURE_COOKIES", "false").lower() == "true"
