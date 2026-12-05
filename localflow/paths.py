"""Filesystem locations used by LocalFlow."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
# LOCALFLOW_HOME: a separate data folder (config, history, logs) for a dev copy, so it never reads or migrates the
# installed copy's %APPDATA%\LocalFlow
HOME_ENV = "LOCALFLOW_HOME"
_home = os.environ.get(HOME_ENV, "").strip()
DATA_DIR = Path(_home) if _home else Path(os.environ.get("APPDATA", str(Path.home()))) / "LocalFlow"
IS_DEV_HOME = bool(_home)
CONFIG_PATH = DATA_DIR / "config.json"
HISTORY_DB = DATA_DIR / "history.db"
LOG_PATH = DATA_DIR / "localflow.log"
BIN_DIR = PROJECT_DIR / "bin"
MODELS_DIR = PROJECT_DIR / "models"
ASSETS_DIR = PROJECT_DIR / "localflow" / "assets"

DATA_DIR.mkdir(parents=True, exist_ok=True)
