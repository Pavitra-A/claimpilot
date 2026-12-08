"""Central settings. Values come from environment variables (or a .env file)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DOCS_DIR = PROJECT_ROOT / "data" / "policy_docs"


def _load_dotenv() -> None:
    """Tiny .env loader so we don't need an extra package.

    Reads KEY=VALUE lines from PROJECT_ROOT/.env. Real environment
    variables always win over the file.
    """
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# Which "brain" the agent uses: "mock" (offline, rule-based) or "gemini".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock").lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")

DB_PATH = os.getenv("CLAIMPILOT_DB", str(PROJECT_ROOT / "claimpilot.db"))

# Business guardrails
AUTO_APPROVE_LIMIT = 200_000      # ₹ — above this a senior officer must approve
MIN_CONFIDENCE = 0.70             # below this the claim goes to a human
MAX_AGENT_STEPS = 8               # safety stop for the agent loop
