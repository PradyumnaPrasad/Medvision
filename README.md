# MEDVISION

Knowledge-graph anchored vision-reasoning framework for explainable clinical diagnosis (chest X-ray).
**Research prototype for a college major project. Not a certified medical device. Not for clinical use.**

See [PLAN.md](PLAN.md) for the full design and ticket backlog, and [CLAUDE.md](CLAUDE.md) for coding conventions.

## Setup

```bash
uv sync
uv run pytest -q
```

## Run

```bash
uv run uvicorn backend.app.main:app --reload
```

In a second terminal, run `npm ci` then `npm run dev` inside `frontend`.
Open http://127.0.0.1:5173 for the landing page, signup and private workspace.

Accounts use SQLite and salted scrypt password hashes, with revocable HttpOnly
cookie sessions. Images, analyses, feedback and PDF exports are account-scoped.
The concise PDF is an editable, reviewed research draft; the detailed evidence
PDF remains available separately. Registration does not verify credentials.

To create the first account and optionally claim old demo analyses, run
`uv run python -m scripts.bootstrap_account --username YOUR_USERNAME --name "Your Name" --claim-legacy`.
The password is prompted privately and is never stored in the repository.

See [deploy/README.md](deploy/README.md) for the Docker/VPS deployment, HTTPS,
persistent storage and backup procedure. No hosted database service is required.
