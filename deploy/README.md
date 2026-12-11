# Single-VPS deployment

MEDVISION remains a research prototype, not a certified clinical system. Account
profiles and review acknowledgments do not verify medical credentials or create
legally verified signatures. Do not use identifiable patient data for the demo.

## Architecture

React is built into static assets; Nginx serves the SPA and proxies `/api` to one
FastAPI worker. SQLite, sessions, analysis ownership and report drafts live in
`/app/data/medvision.db`. Uploads and model artifacts also live under `/app/data`.
SQLite uses WAL and a 30-second busy timeout. Keep its volume on a local disk, not
a network share. Do not scale this configuration to multiple hosts.

## First deployment

1. Install Docker + Compose on the VPS. Put your domain behind an existing HTTPS
   reverse proxy (Caddy, Nginx or your hosting panel), forwarding to
   `127.0.0.1:8080`. Preserve the original Host. The containers expose no public
   API/database ports. Enable HTTPS before logging in: cookies are Secure.
2. In the shell, set `MEDVISION_PUBLIC_ORIGIN=https://your-domain.example`.
   This must exactly match the browser origin, without a trailing slash. Export
   it for each Compose invocation or put it in an untracked `.env` file.
3. `docker compose build` then `docker compose up -d`.
4. Provision the generated KG and existing weights/calibration files into the
   data volume. For example, copy the current local `data/kg` and `data/models`
   directories into the running API container with `docker compose cp`. Avoid
   copying local users, demo uploads or the entire database unintentionally.
   Classifier pretrained weights may download at startup when not cached. Allow
   outbound access and enough disk/RAM for PyTorch and the model. Optional
   alignment/retrieval artifacts can be copied later; the app works without them.
5. Restart the API after provisioning: `docker compose restart api`. Check
   `docker compose logs api` and `/api/v1/health` for readiness.
6. Before enabling public access, create the first account interactively:
   `docker compose exec api python -m scripts.bootstrap_account --username YOUR_USERNAME --name "Your Name"`.
   It prompts for a password without echo. `--claim-legacy` assigns any unowned
   analyses to this first account. Never put passwords into images or Git.
7. Verify sign-in, a new study, a second user's isolation, a reviewed concise
   export and persistence across `docker compose restart`.

The built frontend needs no environment secrets. The API's model path is fixed
to this deployment's data directory through the existing configuration. Ollama
at localhost is not reachable from a container by default; the deterministic
template fallback remains available. Configure an internal Ollama endpoint only
if using the optional local LLM, and do not expose Ollama publicly.

## Backups and upgrades

Back up the SQLite database using its online backup API, together with uploads,
calibration and generated KG artifacts. Do not copy only a live `.db` file:
pending writes may be in its WAL sidecar. A simple maintenance backup is to stop
the API and take a snapshot of the entire data volume, then restart it. Store
backups outside the container/volume and restrict access. Test restoration.

Before upgrading, take a backup. Rebuild and recreate containers without removing
volumes. Never run `docker compose down -v` on data you intend to keep. New tables
and the nullable analysis owner column are added automatically; legacy records
remain invisible until explicitly assigned by the bootstrap command.

Public registration is enabled. Login/signup are throttled in SQLite; configure
additional IP rate limits in the outer proxy if exposing this demo widely. The
app has no email verification or self-service password reset. Profile password
changes revoke all sessions. Username is immutable; support recovery manually
through your server administration process. Existing report text is preserved
as an independently editable draft; changing it clears review status in the UI.

## Local development

Use Python 3.11 and `uv sync`; run `uv run uvicorn backend.app.main:app --reload`
and `npm run dev` in `frontend`. Keep `MEDVISION_SECURE_COOKIES` unset/false only
on localhost HTTP. All browser mutations require `X-Medvision-Request: 1`, plus
an allowed Origin. Do not use wildcard credentialed CORS or localStorage tokens.

Tests: `uv run pytest -q -m "not slow"`; API pipeline integration tests are tagged
`slow` and may need downloaded weights. Frontend: `npm run build` and `npm run lint`.
Docker/VPS validation must be run on the target server before claiming deployment.
