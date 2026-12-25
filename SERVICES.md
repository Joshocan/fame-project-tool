# FAME external services

FAME talks to two external services at run time:

- **Chroma** — vector store used by the RAG pipelines
- **Ollama** — local LLM runtime (or a hosted client via `fame.judge.*`)

Both are optional locally — you only need them for the pipelines that
use them. Both are shipped as containers via [docker-compose.yml](docker-compose.yml)
so the same setup runs on your laptop and on a cloud host.

## 1. Environment

Copy the sample env into a real one:

```bash
cp .env.example .env
cp fame_web/.env.example fame_web/.env.local
```

Defaults are `http://localhost:8000` for Chroma and
`http://localhost:11434` for Ollama.

## 2. Bring the services up

### Mac (Apple Silicon)

Chroma in Docker; Ollama natively (Docker Ollama has **no Metal / GPU
access** on Mac, ~10× slower on CPU):

```bash
docker compose up -d chroma
brew install ollama
ollama serve                       # in a separate terminal, or launchd
ollama pull llama3.1:8b            # one-time
```

### Linux (cloud, CI, GPU host)

Both in Docker; Ollama is a compose profile so it doesn't accidentally
start on Mac:

```bash
docker compose --profile ollama up -d
docker exec fame-ollama ollama pull llama3.1:8b     # one-time
```

For NVIDIA GPUs, uncomment the `deploy.resources.reservations.devices`
block in `docker-compose.yml`.

### Neither Chroma nor Ollama

Nothing to start — the non-RAG pipelines with a hosted LLM (via
`fame.judge.*` + `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`) don't need
either. Set the API key in `.env` instead.

## 3. Verify from a shell

```bash
python -m fame.services.orchestrator
```

Sample output when everything is up:

```
FAME service check
==================
  [OK  ] Chroma   http://localhost:8000              v2 heartbeat OK (1723...)
  [OK  ] Ollama   http://localhost:11434             reachable, 1 model(s): llama3.1:8b

All requested services reachable.
```

Sample output when Ollama is missing a model:

```
  [OK  ] Ollama   http://localhost:11434             reachable but NO models pulled (try: `ollama pull llama3.1:8b`)
```

Sample output when a service is down:

```
  [FAIL] Chroma   http://localhost:8000              connection refused (is the container/process running?)
```

Flags:

```bash
python -m fame.services.orchestrator --chroma       # check Chroma only
python -m fame.services.orchestrator --ollama       # check Ollama only
python -m fame.services.orchestrator --json         # machine-readable
```

Exit code is `0` iff every requested service is reachable — useful in
CI or pre-run hooks.

## 4. Use from inside a pipeline

```python
from fame.services.orchestrator import ensure_services

# At the top of e.g. scripts/run_ss_rag.py
ensure_services(need_chroma=True, need_ollama=True)
```

Raises `RuntimeError` with an actionable message if a service is
missing.

## 5. Data persistence

Both services write to `./data/` (gitignored):

- `./data/chroma_db/` — Chroma index
- `./data/ollama/` — Ollama model weights (large: single models are
  4–70 GB)

Deleting these directories is safe but forces re-indexing / re-download
of models.

## 6. Cloud deployment

The same `docker-compose.yml` deploys to any Linux VM that has Docker
and (optionally) a GPU. Minimum path:

```bash
git clone <repo>
cd FAME_project_local
docker compose --profile ollama up -d
docker exec fame-ollama ollama pull llama3.1:8b
python -m fame.services.orchestrator
```

For a managed Ollama alternative, point `OLLAMA_URL` at any
OpenAI-compatible endpoint (e.g. together.ai's Ollama-compatible API)
and skip the container.
