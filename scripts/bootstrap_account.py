"""Create the first account explicitly. Password is read without echo, never committed.

Run: python -m scripts.bootstrap_account --username dhruvaD575 --name "Dhruva D" --claim-legacy
"""

import argparse
import getpass
import secrets
import time

from sqlmodel import Session, select

from backend.app.auth import hash_password, normalize_username
from backend.app.db import AnalysisRecord, User, get_engine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--claim-legacy", action="store_true")
    args = parser.parse_args()
    with Session(get_engine()) as session:
        if session.exec(select(User)).first():
            raise SystemExit("Bootstrap is only allowed before any accounts exist.")
        user = User(
            id=secrets.token_hex(16),
            username=normalize_username(args.username),
            display_name=args.name,
            password_hash=hash_password(getpass.getpass("Password: ")),
            created_at=time.time(),
        )
        session.add(user)
        if args.claim_legacy:
            for record in session.exec(
                select(AnalysisRecord).where(AnalysisRecord.owner_id.is_(None))
            ).all():
                record.owner_id = user.id
                session.add(record)
        session.commit()
    print("First account created. Password stored as a salted hash.")


if __name__ == "__main__":
    main()
