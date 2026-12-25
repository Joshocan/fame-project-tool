#!/usr/bin/env bash
#
# Full dev bootstrap for fame_web:
#   1. Load API keys from api_keys/*.txt into env vars (only if not already set)
#   2. Set FAME_PYTHON and FAME_REPO_ROOT so fame_web's server picks the right paths
#   3. Start Chroma, Neo4j (via docker); check Ollama
#   4. Launch `npm run dev` in fame_web/
#
# Ctrl-C stops npm cleanly; Chroma/Neo4j containers keep running (stop them
# separately with `docker compose down` if you want to).
#
# Usage:
#   ./scripts/bootstrap_web.sh
#

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ---- 1. Load API keys from api_keys/*.txt ---------------------------------

load_key() {
  local var="$1"
  local file="$2"
  local path="$REPO_ROOT/api_keys/$file"
  if [[ -n "${!var:-}" ]]; then
    echo "  $var already set (from environment)"
  elif [[ -f "$path" ]]; then
    # Strip trailing whitespace / newlines. $(<file) does that for the final newline.
    local value
    value="$(<"$path")"
    if [[ -n "$value" ]]; then
      export "$var"="$value"
      echo "  $var loaded from api_keys/$file"
    else
      echo "  api_keys/$file is empty; $var stays unset"
    fi
  else
    echo "  $var not set and no api_keys/$file"
  fi
}

echo "==> Loading API keys"
load_key ANTHROPIC_API_KEY anthropic_key.txt
load_key OPENAI_API_KEY    openai_key.txt
load_key GEMINI_API_KEY    gemini_key.txt
echo ""

# ---- 2. Point fame_web at the right Python + repo root --------------------

if [[ -z "${FAME_PYTHON:-}" ]] && [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  export FAME_PYTHON="$REPO_ROOT/.venv/bin/python"
  echo "==> FAME_PYTHON=$FAME_PYTHON"
fi
export FAME_REPO_ROOT="$REPO_ROOT"
echo "==> FAME_REPO_ROOT=$FAME_REPO_ROOT"
echo ""

# ---- 3. Start services ----------------------------------------------------

./scripts/start_services.sh

# ---- 4. Launch fame_web ---------------------------------------------------

echo ""
echo "==> Starting fame_web (npm run dev)"
cd fame_web
exec npm run dev
