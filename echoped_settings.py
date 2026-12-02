"""Project paths and OpenAI-compatible API settings."""
from __future__ import annotations

import os
from pathlib import Path

# Edit these three values directly before running the agent.
# Use the provider's API base URL, not the /chat/completions endpoint.
# Never commit your real API key to a public repository.
API_KEY = ""  # Paste your API key here.
BASE_URL = "https://api.bitidea.cn/v1"
MODEL = "gpt-5.4-mini"

BASE_DIR = Path(__file__).resolve().parent


def resolve_project_path(path: str) -> str:
    """Resolve a path relative to the project root."""
    return str((BASE_DIR / Path(path).expanduser()).resolve())

SAM3_CODE_PATH = resolve_project_path(os.getenv("SAM3_CODE_PATH", "sam3_code"))
CONFIG_PATH = resolve_project_path(os.getenv("ECHOPED_CONFIG_PATH", "config/config.yaml"))
CHECKPOINT_PATH = resolve_project_path(os.getenv("ECHOPED_CHECKPOINT_PATH", "weight/EchoPed-SAM3.pt"))
DEFAULT_PAIRS_FILE = resolve_project_path(os.getenv("ECHOPED_PAIRS_FILE", "example_pairs/selected_pairs.txt"))
DEFAULT_PAIRS_BASE_DIR = resolve_project_path(os.getenv("ECHOPED_PAIRS_BASE_DIR", "example_pairs"))
RESULT_DIR = resolve_project_path(os.getenv("ECHOPED_RESULT_DIR", "agent_results"))
