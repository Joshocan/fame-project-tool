"""Health checks for the external services + repo state FAME depends on.

Two usage modes:

  1. Programmatic, from inside a pipeline:
        from fame.services.orchestrator import ensure_services
        ensure_services(need_chroma=True, need_ollama=True)

  2. Command-line, for humans or fame_web to consume:
        python -m fame.services.orchestrator            # everything, human table
        python -m fame.services.orchestrator --json     # everything, machine-readable
        python -m fame.services.orchestrator --chroma   # scope to one check
        python -m fame.services.orchestrator --category services

The docker-compose file at the repo root brings up the runtime services
on the default ports. See SERVICES.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json as _json
import os
import shutil
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, List, Optional

try:
    import requests
except ImportError:                                     # pragma: no cover
    print("The 'requests' package is required. Install with: pip install requests",
          file=sys.stderr)
    sys.exit(2)

DEFAULT_CHROMA_URL = "http://localhost:8000"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_NEO4J_URL  = "http://localhost:7474"


def _env_url(name: str, default: str) -> str:
    return os.getenv(name, default).rstrip("/")


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class Check:
    name: str
    category: str          # "services" | "llm_keys" | "python" | "repo"
    reachable: bool        # True = healthy; False = red (or grey if optional)
    detail: str
    optional: bool = False
    url: str = ""          # for services; empty for keys/files
    fix_hint: str = ""     # actionable advice
    extras: dict = field(default_factory=dict)   # e.g. { "models": [...], "count": N }

    @property
    def icon(self) -> str:
        if self.reachable:
            return "OK  "
        return "----" if self.optional else "FAIL"

    def render_row(self) -> str:
        label = f"{self.name:24}"
        if self.url and self.reachable:
            col = f"{self.url}  {self.detail}"
        elif self.url:
            col = f"{self.url}  ({self.detail})"
        else:
            col = self.detail
        return f"  [{self.icon}] {label}  {col}"


def _to_json_dict(c: Check) -> dict:
    return {
        "name": c.name,
        "category": c.category,
        "reachable": c.reachable,
        "detail": c.detail,
        "optional": c.optional,
        "url": c.url,
        "fix_hint": c.fix_hint,
        "extras": c.extras,
    }


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_chroma(url: Optional[str] = None, timeout: float = 3.0) -> Check:
    base = (url or _env_url("CHROMA_URL", DEFAULT_CHROMA_URL))
    for suffix in ("/api/v2/heartbeat", "/api/v1/heartbeat"):
        try:
            r = requests.get(base + suffix, timeout=timeout)
        except requests.exceptions.ConnectionError:
            return Check(
                "Chroma", "services", False,
                "connection refused",
                url=base,
                fix_hint="Start with: docker compose up -d chroma",
            )
        except requests.exceptions.Timeout:
            return Check("Chroma", "services", False, f"timeout after {timeout}s", url=base)
        except Exception as exc:                        # pragma: no cover
            return Check("Chroma", "services", False, f"error: {exc}", url=base)
        if r.status_code == 200:
            api_ver = "v2" if "v2" in suffix else "v1"
            return Check(
                "Chroma", "services", True,
                f"{api_ver} heartbeat OK",
                url=base,
                extras={"api": api_ver},
            )
    return Check("Chroma", "services", False, f"HTTP {r.status_code} on heartbeat", url=base)


def check_ollama(url: Optional[str] = None, timeout: float = 3.0) -> Check:
    base = (url or _env_url("OLLAMA_URL", DEFAULT_OLLAMA_URL))
    try:
        r = requests.get(base + "/api/tags", timeout=timeout)
    except requests.exceptions.ConnectionError:
        return Check(
            "Ollama", "services", False,
            "connection refused",
            url=base,
            fix_hint="Start with: `ollama serve` (Mac native) or docker compose --profile ollama up -d",
        )
    except requests.exceptions.Timeout:
        return Check("Ollama", "services", False, f"timeout after {timeout}s", url=base)
    except Exception as exc:                            # pragma: no cover
        return Check("Ollama", "services", False, f"error: {exc}", url=base)

    if r.status_code != 200:
        return Check("Ollama", "services", False, f"HTTP {r.status_code} on /api/tags", url=base)
    try:
        payload = r.json()
    except Exception:
        return Check("Ollama", "services", False, "reply is not JSON", url=base)

    names = [m.get("name") for m in payload.get("models", []) if m.get("name")]
    if not names:
        return Check(
            "Ollama", "services", True,
            "reachable but NO models pulled",
            url=base,
            fix_hint="Try: `ollama pull llama3.1:8b`",
            extras={"models": []},
        )
    head = ", ".join(names[:3])
    more = f" (+{len(names)-3} more)" if len(names) > 3 else ""
    return Check(
        "Ollama", "services", True,
        f"{len(names)} model(s): {head}{more}",
        url=base,
        extras={"models": names},
    )


def check_neo4j(url: Optional[str] = None, timeout: float = 3.0) -> Check:
    """Optional. Only used from Phase 3 onwards."""
    base = (url or _env_url("NEO4J_HTTP_URL", DEFAULT_NEO4J_URL))
    try:
        r = requests.get(base + "/", timeout=timeout)
    except requests.exceptions.ConnectionError:
        return Check(
            "Neo4j", "services", False,
            "not reachable (optional; needed from Phase 3 onwards for graph projections)",
            url=base,
            optional=True,
            fix_hint="Start with: docker compose --profile neo4j up -d",
        )
    except requests.exceptions.Timeout:
        return Check("Neo4j", "services", False, f"timeout after {timeout}s", url=base, optional=True)
    except Exception as exc:                            # pragma: no cover
        return Check("Neo4j", "services", False, f"error: {exc}", url=base, optional=True)

    if r.status_code == 200:
        version = "unknown"
        try:
            payload = r.json()
            version = payload.get("neo4j_version", "unknown")
        except Exception:
            pass
        return Check(
            "Neo4j", "services", True,
            f"reachable (version: {version})",
            url=base,
            optional=True,
            extras={"version": version},
        )
    return Check("Neo4j", "services", False, f"HTTP {r.status_code}", url=base, optional=True)


# ---- LLM keys (env-var presence only; no billed API calls) ---------------

_LLM_KEYS = [
    ("Anthropic", "ANTHROPIC_API_KEY", "Enables Claude models (claude-opus / claude-sonnet / claude-haiku)."),
    ("OpenAI",    "OPENAI_API_KEY",   "Enables GPT-4.1 / o3 / gpt-4.1-mini."),
    ("Gemini",    "GEMINI_API_KEY",   "Enables Gemini 2.5 Pro / 2.0 Flash Thinking."),
]


def check_llm_key(provider: str, env_var: str, purpose: str) -> Check:
    val = (os.getenv(env_var) or "").strip()
    if val:
        # Show only first + last two chars to confirm it's set without leaking
        redacted = f"{val[:2]}…{val[-2:]}" if len(val) >= 6 else "set"
        return Check(
            provider, "llm_keys", True,
            f"{env_var} set ({redacted}) — {purpose}",
            extras={"env_var": env_var},
        )
    return Check(
        provider, "llm_keys", False,
        f"{env_var} not set — {purpose}",
        optional=True,
        fix_hint=f"Set {env_var} in .env or fame_web/.env.local to enable this provider.",
        extras={"env_var": env_var},
    )


def check_llm_keys() -> List[Check]:
    return [check_llm_key(name, env, purpose) for name, env, purpose in _LLM_KEYS]


# ---- Python side ---------------------------------------------------------

def check_python_interpreter() -> Check:
    ver = ".".join(str(v) for v in sys.version_info[:3])
    return Check(
        "Python interpreter", "python", True,
        f"{sys.executable} ({ver})",
        extras={"version": ver, "path": sys.executable},
    )


def check_fame_package() -> Check:
    spec = importlib.util.find_spec("fame")
    if spec is None:
        return Check(
            "fame package", "python", False,
            "not importable in this interpreter",
            fix_hint="Ensure PYTHONPATH includes the repo root, or install fame as a package.",
        )
    origin = spec.origin or "<namespace package>"
    return Check(
        "fame package", "python", True,
        f"importable at {origin}",
    )


def check_default_prompt(base_dir: Optional[Path] = None) -> Check:
    from fame.utils.dirs import build_paths
    paths = build_paths(base_dir=base_dir)
    candidate = paths.prompts / "core_structure_metamodel_extraction.txt"
    if candidate.exists():
        size = candidate.stat().st_size
        return Check(
            "Default extraction prompt", "repo", True,
            f"{candidate.name} present ({size:,} bytes)",
            extras={"path": str(candidate)},
        )
    return Check(
        "Default extraction prompt", "repo", False,
        f"missing: {candidate}",
        fix_hint="Restore prompts/core_structure_metamodel_extraction.txt — the Phase 1 prompt file.",
    )


def check_vocabularies(base_dir: Optional[Path] = None) -> Check:
    from fame.utils.dirs import build_paths
    paths = build_paths(base_dir=base_dir)
    vocab_dir = paths.base_dir / "config" / "domain_vocabulary"
    if not vocab_dir.exists():
        return Check(
            "Domain vocabularies", "repo", False,
            f"missing directory: {vocab_dir}",
            optional=True,
            fix_hint="Create config/domain_vocabulary/ with one YAML per domain.",
        )
    yamls = sorted([p.name for p in vocab_dir.glob("*.y*ml")])
    if not yamls:
        return Check(
            "Domain vocabularies", "repo", True,
            "directory present but empty",
            optional=True,
            fix_hint="Drop at least one YAML in config/domain_vocabulary/.",
            extras={"count": 0, "files": []},
        )
    return Check(
        "Domain vocabularies", "repo", True,
        f"{len(yamls)} built-in: {', '.join(yamls[:3])}"
        + (f" (+{len(yamls)-3} more)" if len(yamls) > 3 else ""),
        extras={"count": len(yamls), "files": yamls},
    )


def check_running_example(base_dir: Optional[Path] = None) -> Check:
    from fame.utils.dirs import build_paths
    paths = build_paths(base_dir=base_dir)
    re_dir = paths.base_dir / "archive" / "synthetic-running-example"
    if not re_dir.exists():
        return Check(
            "Running example", "repo", False,
            f"directory missing: {re_dir}",
            optional=True,
            fix_hint="The archived synthetic fixture is optional and should be at archive/synthetic-running-example/.",
        )
    systems = sorted(p.name for p in (re_dir / "systems").glob("S*_*") if p.is_dir()) if (re_dir / "systems").exists() else []
    integration = (re_dir / "integration").exists()
    return Check(
        "Running example", "repo", True,
        f"{len(systems)} system(s): {', '.join(systems)}"
        + (", integration bundle present" if integration else ""),
        extras={"systems": systems, "integration": integration},
    )


def check_disk_free(base_dir: Optional[Path] = None, warn_gb: float = 20.0) -> Check:
    from fame.utils.dirs import build_paths
    paths = build_paths(base_dir=base_dir)
    try:
        usage = shutil.disk_usage(str(paths.base_dir))
    except Exception as exc:                            # pragma: no cover
        return Check("Disk free", "python", False, f"error: {exc}", optional=True)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < warn_gb:
        return Check(
            "Disk free", "python", False,
            f"{free_gb:.1f} GB free on {paths.base_dir} (below {warn_gb:.0f} GB threshold)",
            optional=True,
            fix_hint="Free up space; LLM weights and Chroma index need headroom.",
            extras={"free_gb": free_gb},
        )
    return Check(
        "Disk free", "python", True,
        f"{free_gb:.1f} GB free on {paths.base_dir}",
        extras={"free_gb": free_gb},
    )


# ---------------------------------------------------------------------------
# Combined runners
# ---------------------------------------------------------------------------

_ALL_CHECKS: List[Callable[[], Check | List[Check]]] = [
    check_chroma,
    check_ollama,
    check_neo4j,
    check_llm_keys,           # returns a list
    check_python_interpreter,
    check_fame_package,
    check_default_prompt,
    check_vocabularies,
    check_running_example,
    check_disk_free,
]


def check_all() -> List[Check]:
    out: List[Check] = []
    for fn in _ALL_CHECKS:
        try:
            result = fn()
        except Exception as exc:                        # pragma: no cover
            out.append(Check(fn.__name__, "python", False, f"check errored: {exc}"))
            continue
        if isinstance(result, list):
            out.extend(result)
        else:
            out.append(result)
    return out


def ensure_services(*, need_chroma: bool = True, need_ollama: bool = True) -> None:
    """Raise a RuntimeError with actionable messages if any required service
    is not reachable. Meant to be called at the top of a pipeline script."""
    problems: List[str] = []
    if need_chroma:
        s = check_chroma()
        if not s.reachable:
            problems.append(f"Chroma not reachable at {s.url}: {s.detail}\n  {s.fix_hint}")
    if need_ollama:
        s = check_ollama()
        if not s.reachable:
            problems.append(f"Ollama not reachable at {s.url}: {s.detail}\n  {s.fix_hint}")
    if problems:
        raise RuntimeError("\n\n".join(problems))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="python -m fame.services.orchestrator",
        description="Check FAME external services, LLM keys, and repo state.",
    )
    ap.add_argument("--chroma", action="store_true", help="Check Chroma only.")
    ap.add_argument("--ollama", action="store_true", help="Check Ollama only.")
    ap.add_argument("--neo4j",  action="store_true", help="Check Neo4j only.")
    ap.add_argument("--category", choices=["services", "llm_keys", "python", "repo"],
                    help="Limit checks to a single category.")
    ap.add_argument("--json", action="store_true",
                    help="Emit machine-readable JSON instead of the human table.")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    # Legacy narrow flags — one service at a time
    if args.chroma or args.ollama or args.neo4j:
        statuses: List[Check] = []
        if args.chroma: statuses.append(check_chroma())
        if args.ollama: statuses.append(check_ollama())
        if args.neo4j:  statuses.append(check_neo4j())
    else:
        statuses = check_all()

    if args.category:
        statuses = [s for s in statuses if s.category == args.category]

    if args.json:
        print(_json.dumps({
            "checks": [_to_json_dict(s) for s in statuses],
            "summary": {
                "total": len(statuses),
                "healthy": sum(1 for s in statuses if s.reachable),
                "failing_required": sum(1 for s in statuses if not s.reachable and not s.optional),
                "failing_optional": sum(1 for s in statuses if not s.reachable and s.optional),
            },
        }, indent=2))
    else:
        header = "FAME diagnostics"
        print(header)
        print("=" * len(header))
        # Group by category for readable output
        for cat in ("services", "llm_keys", "python", "repo"):
            group = [s for s in statuses if s.category == cat]
            if not group:
                continue
            title = {
                "services": "External services",
                "llm_keys": "LLM API keys",
                "python":   "Python side",
                "repo":     "Repo layout",
            }[cat]
            print(f"\n  {title}")
            for s in group:
                print(s.render_row())
                if s.fix_hint and not s.reachable:
                    print(f"           → {s.fix_hint}")
        print()
        required_bad = [s for s in statuses if not s.reachable and not s.optional]
        if required_bad:
            print(f"❌ {len(required_bad)} REQUIRED check(s) failing.")
        else:
            print("✅ All required checks passing.")

    # Exit code: 0 iff no required check is failing
    return 0 if not any(not s.reachable and not s.optional for s in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
