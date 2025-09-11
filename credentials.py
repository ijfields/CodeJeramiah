from __future__ import annotations

import os
from typing import Dict, Any

from dotenv import load_dotenv
import pathlib

# Get the project root directory (where this file is located)
project_root = pathlib.Path(__file__).parent.absolute()
env_path = project_root / ".env"

load_dotenv(env_path)

IS_BACKTESTING: bool = os.getenv("IS_BACKTESTING", "true").lower() == "true"

TRADIER_CONFIG: Dict[str, Any] = {
    "API_KEY": os.getenv("TRADIER_API_KEY"),
    "ACCOUNT_ID": os.getenv("TRADIER_ACCOUNT_ID"),
}

TRADELOCKER_CONFIG: Dict[str, Any] = {
    "ENVIRONMENT": os.getenv("TRADELOCKER_ENV", "https://demo.tradelocker.com"),
    "USERNAME": os.getenv("TRADELOCKER_USERNAME"),
    "PASSWORD": os.getenv("TRADELOCKER_PASSWORD"),
    "SERVER": os.getenv("TRADELOCKER_SERVER"),
}

POLYGON_CONFIG: Dict[str, Any] = {
    "API_KEY": os.getenv("POLYGON_API_KEY"),
    "IS_PAID_SUBSCRIPTION": os.getenv("POLYGON_IS_PAID_SUBSCRIPTION", "true").lower() == "true",
    "USE_MCP_SERVER": os.getenv("POLYGON_USE_MCP_SERVER", "false").lower() == "true",
    "MCP_SERVER_NAME": "polygon-io",
}


DATA_ROOT: str | None = os.getenv("DATA_ROOT")

