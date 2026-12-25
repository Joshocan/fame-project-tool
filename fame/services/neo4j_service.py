"""Minimal Neo4j service helper.

Neo4j is only needed from Phase 3 onwards (graph projection of trusted
SystemModel / CorrespondenceModel). This module gives you a small CLI:

    python -m fame.services.neo4j_service status
    python -m fame.services.neo4j_service up
    python -m fame.services.neo4j_service down

Under the hood it just delegates to the docker-compose profile at the
repo root — no bespoke stateful server management.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Optional

try:
    import requests
except ImportError:                                     # pragma: no cover
    print("The 'requests' package is required. Install with: pip install requests",
          file=sys.stderr)
    sys.exit(2)


DEFAULT_NEO4J_URL = "http://localhost:7474"


def neo4j_url() -> str:
    return os.getenv("NEO4J_HTTP_URL", DEFAULT_NEO4J_URL).rstrip("/")


def is_running(url: Optional[str] = None, timeout: float = 3.0) -> bool:
    """HTTP probe. Returns True iff Neo4j's root endpoint responds 200."""
    base = (url or neo4j_url())
    try:
        r = requests.get(base + "/", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def status(url: Optional[str] = None) -> str:
    base = (url or neo4j_url())
    return f"Neo4j at {base}: " + ("OK" if is_running(base) else "not reachable")


def _run_compose(*args: str) -> int:
    """Run `docker compose` with the given args. Returns exit code."""
    cmd = ["docker", "compose", *args]
    proc = subprocess.run(cmd)
    return proc.returncode


def start() -> int:
    """Bring Neo4j up via the docker-compose 'neo4j' profile."""
    return _run_compose("--profile", "neo4j", "up", "-d", "neo4j")


def stop() -> int:
    """Stop the Neo4j container (leaves the volume intact)."""
    return _run_compose("stop", "neo4j")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m fame.services.neo4j_service",
        description="Start / stop / probe the Neo4j service via docker compose.",
    )
    ap.add_argument("action", choices=["status", "up", "down"])
    args = ap.parse_args(argv)

    if args.action == "status":
        print(status())
        return 0 if is_running() else 1
    if args.action == "up":
        rc = start()
        if rc != 0:
            return rc
        print(status())
        return 0
    if args.action == "down":
        return stop()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
