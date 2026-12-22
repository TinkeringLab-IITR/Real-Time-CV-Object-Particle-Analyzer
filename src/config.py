import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

private_root = os.getenv("PRIVATE_ROOT")

PRIVATE_ROOT = Path(private_root).expanduser() if private_root else None


def get_private_path(*parts: str) -> Path:
    if PRIVATE_ROOT is None:
        raise RuntimeError(
            "Set PRIVATE_ROOT in your local .env file."
        )

    return PRIVATE_ROOT.joinpath(*parts)