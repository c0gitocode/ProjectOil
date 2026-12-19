"""U.S. EIA API v2: monthly U.S. crude oil imports (KBD)."""
import pandas as pd

from ..config import END_DATE, FILES, START_DATE, get_eia_api_key
from ..logger import get_logger
from .common import atomic_write_csv

log = get_logger(__name__)

# Official monthly Petroleum Supply Monthly (PSM) series. Averaging weekly data across month boundaries
# causes minor date-alignment drift, so weekly is used strictly as a fallback.
MONTHLY_SERIES = "PET.MCRIMUS2.M"
WEEKLY_SERIES = "PET.WCRIMUS2.W"


def _extract_series_values(df: pd.DataFrame) -> pd.Series:
    """Safely extract the numeric value series from a myeia API DataFrame."""
    if df is None or df.empty:
        raise ValueError("EIA API returned empty data.")
    col = "value" if "value" in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if s.empty:
        raise ValueError(f"EIA column '{col}' contains no valid numeric values.")
    return s


def update() -> None:
    from myeia.api import API  # Heavy dependency: import lazily

    log.info("Starting EIA (United States) extraction...")
    eia = API(get_eia_api_key())

    try:
        s = _extract_series_values(eia.get_series(MONTHLY_SERIES, start_date=START_DATE))
        s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    except Exception as e:  # noqa: BLE001 - fall back to weekly series on API failure
        log.warning("Monthly EIA series unavailable (%s); falling back to weekly series.", e)
        w = _extract_series_values(eia.get_series(WEEKLY_SERIES, start_date=START_DATE))
        w.index = pd.to_datetime(w.index)
        s = w.resample("MS").mean().dropna()

    df = s.sort_index().loc[START_DATE:END_DATE].to_frame("US_Imports_KBD")
    df.index.name = "Date"
    atomic_write_csv(df, FILES["eia"])
    log.info("EIA updated: %s (%d months)", FILES["eia"].name, len(df))
