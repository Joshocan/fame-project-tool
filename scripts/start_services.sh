#!/usr/bin/env bash
#
# Start the three external services FAME depends on, then print a status
# summary.
#
#   • Chroma  — docker (always in compose)
#   • Ollama  — checked, not started (runs natively on macOS / user's choice)
#   • Neo4j   — docker (opt-in profile in compose)
#
# API keys are picked up by fame_web directly from api_keys/*.txt via the
# health-check fallback. This script does NOT export them into the shell —
# if you want that, `source` the individual key files yourself.
#
# Usage:
#   ./scripts/start_services.sh
#

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

CHROMA_URL="${CHROMA_URL:-http://localhost:8000}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
NEO4J_URL="${NEO4J_HTTP_URL:-http://localhost:7474}"

echo "==> Starting FAME services from $REPO_ROOT"
echo ""

# ---- Chroma (docker) -------------------------------------------------------
echo "[1/3] Chroma"
if docker compose up -d chroma; then
  echo "     started (or already running)"
else
  echo "     ⚠  docker compose failed — is Docker running?"
fi
echo ""

# ---- Ollama (checked, not started) ----------------------------------------
echo "[2/3] Ollama"
if curl -sS --max-time 3 "$OLLAMA_URL/api/tags" >/dev/null; then
  echo "     reachable at $OLLAMA_URL"
else
  echo "     ⚠  not reachable at $OLLAMA_URL"
  echo "        On macOS:  ollama serve   (or: brew services start ollama)"
  echo "        On Linux:  docker compose --profile ollama up -d ollama"
fi
echo ""

# ---- Neo4j (docker, opt-in profile) ---------------------------------------
echo "[3/3] Neo4j"
if docker compose --profile neo4j up -d neo4j; then
  echo "     started (or already running)"
else
  echo "     ⚠  docker compose failed for the neo4j profile"
fi
echo ""

# ---- Status summary via orchestrator --------------------------------------
echo "==> Status"

# Prefer the repo venv if it exists; fall back to python3 on PATH.
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  PY="python3"
fi

PYTHONPATH="$REPO_ROOT" "$PY" -m fame.services.orchestrator || true
