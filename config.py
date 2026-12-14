import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.resolve()

WORKSPACE_DIR = BASE_DIR / "workspace"
SKILLS_DIR = BASE_DIR / "skills"
# Private assistant state. Kept outside WORKSPACE_DIR so neither the file
# tools nor the sandboxed shell can read or rewrite it.
DATA_DIR = BASE_DIR / "data"

WORKSPACE_DIR.mkdir(exist_ok=True)
SKILLS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

MEMORY_FILE = DATA_DIR / "MEMORY.md"
SUMMARY_FILE = DATA_DIR / "CONTEXT_SUMMARY.md"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def require_groq_api_key() -> str:
    """Return the API key, failing only when a client is actually created."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in the .env file.")
    return GROQ_API_KEY

MODEL = "openai/gpt-oss-120b"

MAX_AGENT_STEPS = 20

MAX_TOOL_OUTPUT = 12_000

KEEP_RECENT_MESSAGES = 12

SUMMARIZE_AFTER_MESSAGES = 20

MAX_SUMMARY_CHARS = 12_000

SANDBOX_IMAGE = os.getenv(
    "SANDBOX_IMAGE",
    "my-hermes-sandbox:latest",
)

SANDBOX_TIMEOUT_SECONDS = 30

SANDBOX_MAX_TIMEOUT_SECONDS = 60
