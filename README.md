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

## Local-only narration

Report narration uses Meta Llama 3.2 through Ollama, with downloaded weights and
cloud features disabled. No hosted narration clients or API credentials are used.
The VPS runs Ollama on a private internal Docker network without Internet routing;
only the API can reach it. Missing or failed local inference uses the deterministic
local template. Archived report provenance is preserved; upload a new study to
exercise the current model. See the deployment guide for model provisioning.

## Report preparation and score interpretation

The concise editor carries the saved patient reference and clinical context into
the report. Technique and comparison are editable, with explicit missing-information
defaults rather than inferred acquisition details or invented prior examinations.
Its one-page PDF includes clinical information, technique, comparison, findings,
impression and the review record. Saving changed study details invalidates the
previous review; review again before exporting. Excess text is rejected rather
than silently omitted.

New differential scores divide each positive graph-support total by the sum of
positive support across **all candidates**, before selecting the displayed top
candidates. These relative evidence shares are not diagnostic probabilities.
Archived analyses retain their original max-relative scores and display ranks
instead of misleading percentages; the old normalization always made the leader
100%.

Both LLM and template reports run the same citation/claim-rule verifier. The UI
and PDFs show measured checks passed out of checks performed, not an accuracy
percentage. Passing every rule is possible and does not establish clinical
accuracy or report completeness. Archived reports have their checks recomputed
for display without rewriting the original analysis.

To create the first account and optionally claim old demo analyses, run
`uv run python -m scripts.bootstrap_account --username YOUR_USERNAME --name "Your Name" --claim-legacy`.
The password is prompted privately and is never stored in the repository.

See [deploy/README.md](deploy/README.md) for the Docker/VPS deployment, HTTPS,
persistent storage and backup procedure. No hosted database service is required.
