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
   Classifier weights are cached at `/home/medvision/.torchxrayvision/models_data`
   in the separate model-cache volume. The Docker image installs CPU-only PyTorch;
   CUDA/GPU packages are not needed. Weights may download when not cached. Allow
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

## Optional local LLM and similar-case retrieval

For hosted narration, set `MEDVISION__LLM__PROVIDER=hosted` and provide
`MEDVISION__LLM__GROQ_API_KEY` and `MEDVISION__LLM__GEMINI_API_KEY` in the
server-only runtime environment. Groq (`openai/gpt-oss-20b`) is tried first;
Gemini (`gemini-3.5-flash-lite`) handles service errors, timeouts and invalid
responses. Both model names can be overridden. Each response is schema-validated
and passes through the existing citation/claim verifier. If both services fail,
the deterministic template keeps the workflow usable. The report source card
identifies which provider produced the accepted narration.

Only derived findings, graph facts and public reference labels are sent over
HTTPS to these providers. X-ray images and patient/study intake are not sent.
Keep API keys out of Git and frontend environment variables. Local development
reads the same nested settings from the ignored `.env` file. Unit tests mock
provider requests; the live smoke test validates the real integration.

The local Ollama service below is optional when using hosted narration. Leave
it stopped to avoid occupying approximately 4 GB of RAM. To use it as a third
fallback, explicitly set `MEDVISION__LLM__OLLAMA_FALLBACK=true` and start it.

Start the isolated Ollama service with
`docker compose --profile llm up -d ollama`. It has no published host port, a
separate model volume, a 6 GB memory ceiling and one request at a time. Download
the configured model with `docker compose exec ollama ollama pull gemma3:4b`.
For reproducible deployments set `MEDVISION_OLLAMA_IMAGE` to the pulled image's
repository digest in the server environment file. The API uses the private
`http://ollama:11434` endpoint; it does not use any host-wide Ollama installation.
CPU generation can be substantially slower than template reports. Timeouts and
invalid output still trigger the fallback, which is explicitly labeled in the UI.

The API accepts nested `MEDVISION__LLM__*` environment overrides, including model,
URL, timeout, output/context limits and CPU thread count. The YAML supplies defaults;
environment values take precedence. Patient/study metadata is never included in
the narration prompt.

Retrieval needs `data/models/alignment.pt` and a populated `data/chroma` index;
source code and historical evaluation reports alone cannot enable it. Rebuild
using the four commands in `scripts/build_alignment.sh`, using the existing
frozen classifier. This trains the small alignment model, not the image classifier.
Copy the resulting checkpoint and index into the persistent data volume, with
ownership 10001:10001, then restart the API. Only public reference embeddings and
labels are indexed; private uploaded studies are not added to that index.
Preserve evaluation provenance when rebuilding and do not describe old metrics
as measurements of a newly trained checkpoint.

Check `/api/v1/health` for `retrieval_ready: true`. Run
`python -m scripts.smoke_test --base YOUR_URL --username YOUR_USER --require-llm --require-retrieval`
to require an actual LLM report and nonempty case/node retrieval in a fresh analysis.
Existing saved analyses keep the report and retrieval results from when they ran;
upload a new study to exercise newly enabled services.

## HTTP testing on port 7000

For a temporary public-IP demo, put the following in a server-only environment
file outside the checkout (never commit it):

```dotenv
MEDVISION_PUBLIC_ORIGIN=http://YOUR_SERVER_IP:7000
MEDVISION_SECURE_COOKIES=false
MEDVISION_BIND_ADDRESS=0.0.0.0
MEDVISION_PORT=7000
```

Use `docker compose -p medvision7000 --env-file ../runtime.env up -d --build`
and permit TCP 7000 in the firewall. HTTP does not encrypt passwords or uploads;
use synthetic/de-identified testing data. An HTTPS deployment should restore
Secure cookies and use the HTTPS origin.

Patient/study details are stored separately from model inputs and appear in
history and PDFs. Saving changed details clears the review acknowledgment.
The concise PDF requires a saved review. Names, age, sex, referral and clinical
context are optional; the workspace requires a study reference before upload.

For a live synthetic workflow check from a development checkout:
`python -m scripts.smoke_test --base http://YOUR_SERVER_IP:7000 --username YOUR_USER`.
The password is prompted without echo. This creates a labeled QA study and a
separate isolation-test account, checks analysis/images/history/feedback, both
PDFs, ownership, review invalidation and logout. PDFs are saved in ignored
`data/preview`. Use `--create-first` only to create the initial account on an
empty deployment. Similar-case retrieval stays disabled until alignment
artifacts are provisioned; report generation falls back to a deterministic
template when an optional LLM is unavailable.

`deploy/backup.py` uses SQLite's online backup API and archives the data volume.
Run it inside the API container with a restricted backup directory mounted at
`/backups`, or copy it to the server and point `--data` at that project's Docker
volume. Stop writes briefly if you need the database and image directory to
represent exactly the same instant. Keep archives outside the data volume and
verify a restored SQLite database with `PRAGMA integrity_check`.
