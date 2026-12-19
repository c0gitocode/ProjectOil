"""Central project configuration.

All analysis date ranges, unit constants, and directory paths are defined here.
Date boundaries can be overridden via .env (START_DATE / END_DATE).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------
# Directories
# ---------------------------------------------------------
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CHINA_RAW_DIR = RAW_DIR / "china"
PROCESSED_DIR = DATA_DIR / "processed"
ASSUMPTIONS_DIR = DATA_DIR / "assumptions"
OUTPUTS_DIR = BASE_DIR / "outputs"
DB_PATH = PROCESSED_DIR / "oil_database.db"

for _d in (RAW_DIR, CHINA_RAW_DIR, PROCESSED_DIR, ASSUMPTIONS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# Analysis window (single source of truth; no module hardcodes dates)
# ---------------------------------------------------------
START_DATE = os.getenv("START_DATE", "2018-01-01")
END_DATE = os.getenv("END_DATE", "2026-02-28")
EVENT_DATE = "2022-02-24"          # Invasion of Ukraine (plot marker)
BREAK_DATE = "2022-02-01"          # Structural break month (econometrics)
SENSITIVITY = 0.05                 # +/-5% uncertainty band for currency-share assumptions
BAND_START = BREAK_DATE            # Uncertainty band applies starting from this date

# JODI: minimum fraction of months a country must report to join the constant basket
JODI_REQUIRED_COVERAGE = 0.90

# ---------------------------------------------------------
# Unit constants
# ---------------------------------------------------------
BBL_PER_TONNE = 7.33               # Average crude oil conversion factor (barrels per metric ton)

# ---------------------------------------------------------
# Processed file names (cross-module contract)
# ---------------------------------------------------------
FILES = {
    "jodi": PROCESSED_DIR / "jodi_crude_imports_kbd.csv",
    "eia": PROCESSED_DIR / "us_crude_imports_kbd.csv",
    "epdk": PROCESSED_DIR / "tr_epdk_master.csv",
    "dgcis": PROCESSED_DIR / "india_russia_oil_dgcis.csv",
    "china_imports": PROCESSED_DIR / "china_oil_imports_processed.csv",
    "china_payment": PROCESSED_DIR / "china_petrodollar_petroyuan_kbd.csv",
    "india": PROCESSED_DIR / "india_crude_payment_kbd.csv",
    "global": PROCESSED_DIR / "GLOBAL_PETRODOLLAR_VS_PETROYUAN.csv",
    "zero_global": PROCESSED_DIR / "GLOBAL_ZERO_ASSUMPTION.csv",
    "panel": PROCESSED_DIR / "panel_long.csv",
}

ASSUMPTION_FILES = {
    "china": ASSUMPTIONS_DIR / "china_alt_currency_shares.csv",
    "india": ASSUMPTIONS_DIR / "india_alt_currency_shares.csv",
}


def get_eia_api_key() -> str:
    """Retrieve the EIA API key lazily so imports do not fail when offline."""
    key = os.getenv("EIA_API_KEY")
    if not key:
        raise RuntimeError("EIA_API_KEY not found in .env file.")
    return key