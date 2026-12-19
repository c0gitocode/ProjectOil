"""Econometrics 1 analysis suite.

Methodology framework:
1. Pre- vs. Post-Break Descriptive Comparison:
   - Sample means and Welch two-sample t-test (unequal variances) around BREAK_DATE (2022-02).
2. Multiple OLS with Structural Break & Seasonal Dummies (Interrupted Time Series):
       Y_t = b0 + b1*trend_t + b2*post_t + b3*post_t*(trend_t - t0) + sum(g_m * D_{m,t}) + u_t
   where `post` captures the immediate intercept shift at the break date, `post_trend`
   (centered at t0 to reduce interaction multicollinearity) captures the post-break slope change,
   and `m_2..m_12` are monthly seasonal dummies (January omitted to avoid the dummy variable trap).
   - Reported fit and multicollinearity metrics: R^2, Adjusted R^2, overall ANOVA F-test
     (from classical OLS), and maximum core Variance Inflation Factor (VIF) across
     (`trend`, `post`, `post_trend`).
   - Standard errors use Newey-West HAC (`maxlags = floor(4 * (T / 100)^(2/9))`) to keep
     t-inference valid under heteroskedasticity and autocorrelation without changing OLS slopes.
3. Classical Gauss-Markov Residual Diagnostics (on OLS residuals):
   - Durbin-Watson (DW), Breusch-Godfrey LM autocorrelation test, and Breusch-Pagan
     heteroskedasticity test.
4. Known-Date Structural Break Test:
   - Chow F-test at BREAK_DATE (baseline [const, trend] and seasonally adjusted models).
5. Sensitivity Band Analysis:
   - OLS structural-break coefficient stability across the +/-5% post-2022 assumption band.
6. Customs Price-Discount Mechanism OLS & Cross-Validation:
   - Level Multiple OLS testing whether Russian crude customs discounts (USD/bbl) explain
     China's Russian/sanctioned import shares, plus GACC vs. JODI Pearson r and MAPE checks.
"""
from dataclasses import asdict, dataclass
import inspect
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .config import BREAK_DATE, END_DATE, FILES, OUTPUTS_DIR, START_DATE
from .logger import get_logger, setup_logging

log = get_logger(__name__)

TARGETS = {
    "GLOBAL_PETRODOLLAR": "Global Petrodollar Volume (KBD)",
    "GLOBAL_PETROYUAN": "Global Petroyuan Volume (KBD)",
    "PETROYUAN_SHARE_PCT": "Global Petroyuan Share (%)",
}

ZERO_TARGETS = {
    "CN_Russia_Share_Pct": "China Russian Crude Share — GACC (%)",
    "CN_Strict_Share_Pct": "China Sanctioned Share — Strict: Russia+Iran+Ven (%)",
    "CN_Broad_Share_Pct": "China Sanctioned Share — Broad: +Malaysia+Indonesia (%)",
    "TR_Russia_Share_Pct": "Turkiye Russian Crude Share — EPDK (%)",
    "CN_TR_Sanctioned_Strict_Share_Pct": "Global Covered Share — CN+TR Strict (%)",
    "CN_TR_Sanctioned_Broad_Share_Pct": "Global Covered Share — CN+TR Broad (%)",
    "IN_Russia_Share_Pct": "India Russian Crude Share — DGCIS/JODI, 2021-04+ (%)",
    "Zero_Strict_Share_Pct": "Global Zero-Assumption Share — Strict, 2021-04+ (%)",
    "Zero_Broad_Share_Pct": "Global Zero-Assumption Share — Broad, 2021-04+ (%)",
}


def _legacy_result_kwarg(fn) -> Dict[str, bool]:
    return {"result_object": False} if "result_object" in inspect.signature(fn).parameters else {}


def newey_west_lags(n: int) -> int:
    return max(1, int(np.floor(4 * (max(n, 1) / 100) ** (2 / 9))))


def _calendar_trend(index: pd.DatetimeIndex) -> np.ndarray:
    """Preserve exact calendar month spacing even when observations have gaps."""
    idx = pd.DatetimeIndex(index)
    return ((idx.year - idx[0].year) * 12 + (idx.month - idx[0].month)).astype(float)


def _month_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Create 11 calendar month dummies (January dropped as reference category)."""
    idx = pd.DatetimeIndex(index)
    cats = pd.Categorical(idx.month, categories=list(range(1, 13)))
    months = pd.get_dummies(cats, prefix="m", drop_first=True, dtype=float)
    months.index = idx
    return months.loc[:, (months != 0).any(axis=0)]


def _monthly_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.index).to_period("M").to_timestamp()
    out = out.sort_index()
    return out[~out.index.duplicated(keep="last")]


# ---------------------------------------------------------
# 1. Multiple OLS with Structural Break & Seasonal Dummies
# ---------------------------------------------------------
def design_matrix(index: pd.DatetimeIndex, break_date: str = BREAK_DATE, seasonal: bool = True) -> pd.DataFrame:
    """Build OLS design matrix with centered break-trend interaction and optional month dummies."""
    idx = pd.DatetimeIndex(index)
    t = _calendar_trend(idx)
    bd = pd.Timestamp(break_date)
    post = (idx >= bd).astype(float)
    t0 = float((bd.year - idx[0].year) * 12 + (bd.month - idx[0].month))
    X = pd.DataFrame(
        {"const": 1.0, "trend": t, "post": post, "post_trend": post * np.maximum(0.0, t - t0)},
        index=idx,
    )
    if seasonal:
        X = X.join(_month_dummies(idx))
    return X


def its_regression(y: pd.Series, break_date: str = BREAK_DATE, seasonal: bool = True):
    """Fit Multiple OLS with structural break & seasonal dummies using Newey-West HAC SEs."""
    y = y.dropna()
    X = design_matrix(y.index, break_date, seasonal)
    lags = newey_west_lags(len(y))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags}), lags


def compute_core_vif(
    X: pd.DataFrame,
    core_cols: Tuple[str, ...] = ("trend", "post", "post_trend"),
) -> float:
    """Return the maximum Variance Inflation Factor (VIF) among the core policy regressors."""
    if len(X) <= X.shape[1] + 1:
        return float("nan")
    for col in core_cols:
        if col not in X.columns or np.isclose(X[col].std(ddof=0), 0.0):
            return float("nan")

    vifs: List[float] = []
    for col in core_cols:
        aux_y = X[col].astype(float)
        aux_X = X.drop(columns=[col]).astype(float)
        r2 = float(sm.OLS(aux_y, aux_X).fit().rsquared)
        vifs.append(1.0 / max(1e-12, 1.0 - r2))
    return float(max(vifs))


def residual_diagnostics(y: pd.Series, X: pd.DataFrame, bg_lags: Optional[int] = None) -> Dict[str, float]:
    """Compute classical OLS fit statistics (Adj. R^2, ANOVA F) and Gauss-Markov residual tests."""
    ols = sm.OLS(y, X).fit()
    has_df = len(y) > X.shape[1] + 1

    adj_r2 = float(ols.rsquared_adj) if has_df else float("nan")
    f_stat = float(ols.fvalue) if has_df and np.isfinite(ols.fvalue) else float("nan")
    f_p = float(ols.f_pvalue) if has_df and np.isfinite(ols.f_pvalue) else float("nan")
    dw = float(durbin_watson(ols.resid)) if len(y) > 1 else float("nan")

    max_bg = max(1, len(y) - X.shape[1] - 2)
    lags = min(bg_lags or newey_west_lags(len(y)), max_bg)
    if lags >= 1 and len(y) > X.shape[1] + lags + 1:
        bg_stat, bg_p, _, _ = acorr_breusch_godfrey(ols, nlags=lags, **_legacy_result_kwarg(acorr_breusch_godfrey))
    else:
        bg_stat, bg_p = float("nan"), float("nan")

    if has_df and ols.model.exog.shape[1] >= 2:
        bp_stat, bp_p, _, _ = het_breuschpagan(ols.resid, ols.model.exog)
    else:
        bp_stat, bp_p = float("nan"), float("nan")

    return {
        "adj_r2": adj_r2,
        "f_stat": f_stat,
        "f_p": f_p,
        "dw_stat": dw,
        "bg_lags": int(lags),
        "bg_stat": float(bg_stat),
        "bg_p": float(bg_p),
        "bp_stat": float(bp_stat),
        "bp_p": float(bp_p),
    }


# ---------------------------------------------------------
# 2. Known-Date Structural Break Test (Chow F-Test)
# ---------------------------------------------------------
def chow_test(y: pd.Series, X: pd.DataFrame, split: int) -> Tuple[float, float]:
    """Perform the Chow F-test for parameter stability at a known split index."""
    k, n = X.shape[1], len(y)
    if split <= k or (n - split) <= k:
        return float("nan"), float("nan")
    X1, X2 = X.iloc[:split], X.iloc[split:]
    if np.linalg.matrix_rank(X1) < k or np.linalg.matrix_rank(X2) < k:
        return float("nan"), float("nan")
    rss_p = sm.OLS(y, X).fit().ssr
    rss_u = sm.OLS(y.iloc[:split], X1).fit().ssr + sm.OLS(y.iloc[split:], X2).fit().ssr
    if rss_u <= 0 or n - 2 * k <= 0:
        return float("nan"), float("nan")
    f = ((rss_p - rss_u) / k) / (rss_u / (n - 2 * k))
    return float(f), float(stats.f.sf(f, k, n - 2 * k))


# ---------------------------------------------------------
# 3. Single-Series Analysis & Report Formatting
# ---------------------------------------------------------
@dataclass
class Summary:
    series: str
    n_pre: int
    n_post: int
    mean_pre: float
    mean_post: float
    welch_t: float
    welch_p: float
    ols_level_shift: float
    ols_level_p: float
    ols_slope_change: float
    ols_slope_p: float
    r2: float
    adj_r2: float
    f_stat: float
    f_p: float
    max_core_vif: float
    hac_lags: int
    dw_stat: float
    bg_p: float
    bp_p: float
    chow_f: float
    chow_p: float
    chow_seasonal_f: float
    chow_seasonal_p: float


def _can_fit_ols(X: pd.DataFrame, key_cols: Tuple[str, ...]) -> bool:
    if len(X) <= X.shape[1] + 1:
        return False
    return all(c in X.columns and not np.isclose(X[c].std(ddof=0), 0.0) for c in key_cols)


def analyze(y: pd.Series, name: str, break_date: str = BREAK_DATE) -> Tuple[Summary, List[str]]:
    y = y.dropna().sort_index()
    bd = pd.Timestamp(break_date)
    pre, post = y[y.index < bd], y[y.index >= bd]

    X_level = design_matrix(y.index, break_date, seasonal=True)
    if len(pre) >= 2 and len(post) >= 2 and _can_fit_ols(X_level, ("post", "post_trend")):
        model, lags = its_regression(y, break_date, seasonal=True)
        diag = residual_diagnostics(y, X_level, bg_lags=lags)
        max_vif = compute_core_vif(X_level)
        ols_level_shift = float(model.params["post"])
        ols_level_p = float(model.pvalues["post"])
        ols_slope_change = float(model.params["post_trend"])
        ols_slope_p = float(model.pvalues["post_trend"])
        r2 = float(model.rsquared)
    else:
        log.warning(
            "%s: insufficient sample for Multiple OLS break model (pre=%d, post=%d, k=%d).",
            name,
            len(pre),
            len(post),
            X_level.shape[1],
        )
        lags = 0
        diag = {
            "adj_r2": float("nan"),
            "f_stat": float("nan"),
            "f_p": float("nan"),
            "dw_stat": float("nan"),
            "bg_lags": 0,
            "bg_stat": float("nan"),
            "bg_p": float("nan"),
            "bp_stat": float("nan"),
            "bp_p": float("nan"),
        }
        max_vif = float("nan")
        ols_level_shift = ols_level_p = ols_slope_change = ols_slope_p = r2 = float("nan")

    X_base = sm.add_constant(pd.Series(_calendar_trend(y.index), index=y.index, name="trend"))
    chow_f, chow_p = chow_test(y, X_base, len(pre))
    chow_s_f, chow_s_p = chow_test(y, X_base.join(_month_dummies(y.index)), len(pre))

    if len(pre) >= 2 and len(post) >= 2:
        t_stat, t_p = stats.ttest_ind(pre, post, equal_var=False)
        welch_t, welch_p = float(t_stat), float(t_p)
    else:
        welch_t = welch_p = float("nan")

    mean_pre = float(pre.mean()) if not pre.empty else float("nan")
    mean_post = float(post.mean()) if not post.empty else float("nan")

    s = Summary(
        series=name,
        n_pre=len(pre),
        n_post=len(post),
        mean_pre=mean_pre,
        mean_post=mean_post,
        welch_t=welch_t,
        welch_p=welch_p,
        ols_level_shift=ols_level_shift,
        ols_level_p=ols_level_p,
        ols_slope_change=ols_slope_change,
        ols_slope_p=ols_slope_p,
        r2=r2,
        adj_r2=diag["adj_r2"],
        f_stat=diag["f_stat"],
        f_p=diag["f_p"],
        max_core_vif=max_vif,
        hac_lags=lags,
        dw_stat=diag["dw_stat"],
        bg_p=diag["bg_p"],
        bp_p=diag["bp_p"],
        chow_f=chow_f,
        chow_p=chow_p,
        chow_seasonal_f=chow_s_f,
        chow_seasonal_p=chow_s_p,
    )

    sig = lambda p: "significant" if np.isfinite(p) and p < 0.05 else "not significant"  # noqa: E731
    sample_span = f"{y.index.min():%Y-%m} to {y.index.max():%Y-%m}" if not y.empty else "empty"
    lines = [
        "=" * 84,
        f" {name}",
        "=" * 84,
        f"Sample: {sample_span} | Pre-break: {len(pre)} months, Post-break: {len(post)} months",
        f"Means: pre {mean_pre:.2f} | post {mean_post:.2f} | Welch t={welch_t:.3f} p={welch_p:.4g} ({sig(welch_p)})",
        "",
        f"1) Multiple OLS with Structural Break & Seasonal Dummies (Newey-West HAC, {lags} lags)",
        f"   Level shift (post)         : {s.ols_level_shift:10.3f}  p={s.ols_level_p:.4f} ({sig(s.ols_level_p)})",
        f"   Slope change (post_trend)  : {s.ols_slope_change:10.3f}  p={s.ols_slope_p:.4f} ({sig(s.ols_slope_p)})",
        f"   R^2 / Adjusted R^2         : {s.r2:.4f} / {s.adj_r2:.4f}",
        f"   Overall ANOVA F-test       : F={s.f_stat:.3f}  p={s.f_p:.4g} ({sig(s.f_p)})",
        f"   Max Core VIF (trend/post)  : {s.max_core_vif:.3f}",
        "",
        "2) Classical Gauss-Markov Residual Diagnostics (OLS residuals)",
        f"   Autocorrelation            : DW={s.dw_stat:.3f} | Breusch-Godfrey({diag['bg_lags']}) p={s.bg_p:.4g}",
        f"   Heteroskedasticity         : Breusch-Pagan p={s.bp_p:.4g}",
        "",
        f"3) Chow Structural Break Test ({bd:%Y-%m})",
        f"   Baseline [const, trend]    : F={chow_f:.3f}  p={chow_p:.4g} ({sig(chow_p)})",
        f"   With month dummies         : F={chow_s_f:.3f}  p={chow_s_p:.4g} ({sig(chow_s_p)})",
        "",
    ]
    return s, lines


# ---------------------------------------------------------
# 4. Assumption Sensitivity Band (±5%, Post-2022)
# ---------------------------------------------------------
def sensitivity_robustness(df: pd.DataFrame, break_date: str = BREAK_DATE) -> pd.DataFrame:
    df = df.dropna(subset=["GLOBAL_PETROYUAN", "GLOBAL_PETRODOLLAR", "GLOBAL_TOTAL_KBD"]).sort_index()
    if df.empty:
        return pd.DataFrame()

    scenarios: List[Tuple[str, str, pd.Series]] = []
    if "GLOBAL_PETROYUAN_Low_KBD" in df.columns and "GLOBAL_PETROYUAN_High_KBD" in df.columns:
        scenarios.extend(
            [
                ("Global Petroyuan Volume (KBD)", "Low (-5%)", df["GLOBAL_PETROYUAN_Low_KBD"]),
                ("Global Petroyuan Volume (KBD)", "Baseline", df["GLOBAL_PETROYUAN"]),
                ("Global Petroyuan Volume (KBD)", "High (+5%)", df["GLOBAL_PETROYUAN_High_KBD"]),
            ]
        )
        total = df["GLOBAL_TOTAL_KBD"].replace(0, np.nan)
        scenarios.extend(
            [
                ("Global Petroyuan Share (%)", "Low (-5%)", df["GLOBAL_PETROYUAN_Low_KBD"] / total * 100.0),
                ("Global Petroyuan Share (%)", "Baseline", df["PETROYUAN_SHARE_PCT"]),
                ("Global Petroyuan Share (%)", "High (+5%)", df["GLOBAL_PETROYUAN_High_KBD"] / total * 100.0),
            ]
        )
    if "GLOBAL_PETRODOLLAR_Low_KBD" in df.columns and "GLOBAL_PETRODOLLAR_High_KBD" in df.columns:
        scenarios.extend(
            [
                ("Global Petrodollar Volume (KBD)", "Low (+5% alt)", df["GLOBAL_PETRODOLLAR_Low_KBD"]),
                ("Global Petrodollar Volume (KBD)", "Baseline", df["GLOBAL_PETRODOLLAR"]),
                ("Global Petrodollar Volume (KBD)", "High (-5% alt)", df["GLOBAL_PETRODOLLAR_High_KBD"]),
            ]
        )

    bd = pd.Timestamp(break_date)
    rows = []
    for target_name, scen_name, series in scenarios:
        s = series.dropna()
        if len(s) < 18 or (s.index < bd).sum() < 2 or (s.index >= bd).sum() < 2:
            continue
        lvl, _ = its_regression(s, break_date, seasonal=True)
        rows.append(
            {
                "series": target_name,
                "scenario": scen_name,
                "ols_level_shift": float(lvl.params["post"]),
                "ols_level_p": float(lvl.pvalues["post"]),
                "ols_slope_change": float(lvl.params["post_trend"]),
                "ols_slope_p": float(lvl.pvalues["post_trend"]),
                "r2": float(lvl.rsquared),
                "adj_r2": float(lvl.rsquared_adj),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 5. Cross-Validation (GACC vs. JODI) & Price Discount OLS
# ---------------------------------------------------------
def cross_validate_gacc_jodi(zero_df: pd.DataFrame) -> Dict[str, float]:
    """Cross-validate Chinese customs (GACC) totals against JODI China crude imports."""
    empty = {
        "n": 0,
        "pearson_r": float("nan"),
        "pearson_p": float("nan"),
        "mape_pct": float("nan"),
        "mean_diff_pct": float("nan"),
        "median_abs_diff_pct": float("nan"),
    }
    if zero_df.empty or not {"CN_Total_KBD", "JODI_CN_KBD"} <= set(zero_df.columns):
        return empty

    sub = zero_df.dropna(subset=["CN_Total_KBD", "JODI_CN_KBD"]).copy()
    sub = sub[sub["JODI_CN_KBD"] > 0]
    n = len(sub)
    if n < 2:
        return {**empty, "n": int(n)}

    diff_pct = (sub["CN_Total_KBD"] - sub["JODI_CN_KBD"]) / sub["JODI_CN_KBD"] * 100.0
    abs_diff = diff_pct.abs()
    if np.isclose(sub["CN_Total_KBD"].std(ddof=0), 0.0) or np.isclose(sub["JODI_CN_KBD"].std(ddof=0), 0.0):
        r_val, p_val = float("nan"), float("nan")
    else:
        r_val, p_val = stats.pearsonr(sub["CN_Total_KBD"], sub["JODI_CN_KBD"])

    return {
        "n": int(n),
        "pearson_r": float(r_val),
        "pearson_p": float(p_val),
        "mape_pct": float(abs_diff.mean()),
        "mean_diff_pct": float(diff_pct.mean()),
        "median_abs_diff_pct": float(abs_diff.median()),
    }


def price_discount_regression(
    zero_df: pd.DataFrame,
    break_date: str = BREAK_DATE,
) -> pd.DataFrame:
    """Economic mechanism test: does Russia's customs discount (USD/bbl) drive China's import shares?

    Level Multiple OLS (Newey-West HAC SEs):
        Share_t ~ const + spread_t + trend_t + post_t + post_trend_t + month_dummies
    """
    if zero_df.empty or "CN_Russia_Discount_USD_bbl" not in zero_df.columns:
        return pd.DataFrame()

    df = _monthly_index(zero_df).sort_index()
    bd = pd.Timestamp(break_date)
    targets = (
        ("CN_Russia_Share_Pct", "China Russia Share (%)"),
        ("CN_Strict_Share_Pct", "China Strict Share (%)"),
        ("CN_Broad_Share_Pct", "China Broad Share (%)"),
    )

    rows = []
    for col, label in targets:
        if col not in df.columns:
            continue
        sub = df[[col, "CN_Russia_Discount_USD_bbl"]].dropna().sort_index()
        if len(sub) < 18 or (sub.index < bd).sum() < 2 or (sub.index >= bd).sum() < 2:
            continue
        if np.isclose(sub["CN_Russia_Discount_USD_bbl"].std(ddof=0), 0.0):
            continue

        X_base = design_matrix(sub.index, break_date=break_date, seasonal=True)
        X_lvl = pd.concat(
            [
                X_base[["const"]],
                sub[["CN_Russia_Discount_USD_bbl"]].rename(columns={"CN_Russia_Discount_USD_bbl": "spread"}),
                X_base.drop(columns=["const"]),
            ],
            axis=1,
        )
        if len(X_lvl) <= X_lvl.shape[1] + 1 or np.linalg.matrix_rank(X_lvl) < X_lvl.shape[1]:
            continue
        lags = newey_west_lags(len(sub))
        fit = sm.OLS(sub[col], X_lvl).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

        pre_sp = sub.loc[sub.index < bd, "CN_Russia_Discount_USD_bbl"]
        post_sp = sub.loc[sub.index >= bd, "CN_Russia_Discount_USD_bbl"]
        rows.append(
            {
                "series": label,
                "n_obs": int(len(sub)),
                "mean_discount_pre": float(pre_sp.mean()) if not pre_sp.empty else float("nan"),
                "mean_discount_post": float(post_sp.mean()) if not post_sp.empty else float("nan"),
                "discount_beta": float(fit.params["spread"]),
                "discount_se": float(fit.bse["spread"]),
                "discount_t": float(fit.tvalues["spread"]),
                "discount_p": float(fit.pvalues["spread"]),
                "r2": float(fit.rsquared),
                "adj_r2": float(fit.rsquared_adj),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 6. Pipeline Entry Points
# ---------------------------------------------------------
def run_zero_tests(
    zero_df: Optional[pd.DataFrame] = None,
    break_date: str = BREAK_DATE,
    targets: Dict[str, str] = ZERO_TARGETS,
) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame, List[str]]:
    """Run Econometrics 1 tests on zero-assumption physical series, GACC-JODI validation, and price discount."""
    if zero_df is None:
        z_path = FILES["zero_global"]
        if not z_path.exists():
            return pd.DataFrame(), {}, pd.DataFrame(), []
        df = pd.read_csv(z_path, index_col=0, parse_dates=True).sort_index().loc[START_DATE:END_DATE]
    else:
        df = zero_df.copy().sort_index().loc[START_DATE:END_DATE]

    if df.empty:
        return pd.DataFrame(), {}, pd.DataFrame(), []
    df = df.asfreq("MS")

    summaries, report = [], []
    for col, name in targets.items():
        if col not in df.columns or df[col].dropna().empty:
            continue
        s, lines = analyze(df[col], name, break_date=break_date)
        summaries.append(asdict(s))
        report.extend(lines)

    xval = cross_validate_gacc_jodi(df)
    if xval.get("n", 0) >= 2:
        report.extend(
            [
                "=" * 84,
                " Cross-Validation: GACC vs. JODI China Total Crude Imports",
                "=" * 84,
                f"Overlapping months: {xval['n']} | Pearson r = {xval['pearson_r']:.4f} (p={xval['pearson_p']:.4g}) | "
                f"MAPE = {xval['mape_pct']:.2f}% | Mean diff = {xval['mean_diff_pct']:+.2f}% | "
                f"Median |diff| = {xval['median_abs_diff_pct']:.2f}%",
                "",
            ]
        )

    disc_df = price_discount_regression(df, break_date=break_date)
    if not disc_df.empty:
        report.extend(
            [
                "=" * 84,
                " Price Discount Mechanism OLS: Russia Customs Discount (USD/bbl) -> China Share (%)",
                "=" * 84,
                disc_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
                "",
            ]
        )

    summary_df = pd.DataFrame(summaries)
    if zero_df is None:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        if not summary_df.empty:
            summary_df.to_csv(OUTPUTS_DIR / "econometrics_zero_assumption_summary.csv", index=False)
        if not disc_df.empty:
            disc_df.to_csv(OUTPUTS_DIR / "econometrics_discount_mechanism.csv", index=False)
        if report:
            (OUTPUTS_DIR / "econometrics_zero_assumption_report.txt").write_text("\n".join(report), encoding="utf-8")
            log.info("Zero-assumption econometrics report saved: outputs/econometrics_zero_assumption_report.txt")
    return summary_df, xval, disc_df, report


def run_tests(targets: Dict[str, str] = TARGETS) -> bool:
    path = FILES["global"]
    if not path.exists():
        log.error("Econometrics: %s not found.", path.name)
        return False
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index().loc[START_DATE:END_DATE]
    if df.empty:
        log.error("Econometrics: no data in %s between %s and %s.", path.name, START_DATE, END_DATE)
        return False
    df = df.asfreq("MS")
    if df.isna().all(axis=1).any():
        log.warning("Global series contains calendar gaps (complete-case). Tests run on observed months only.")

    summaries, report = [], []
    for col, name in targets.items():
        if col not in df.columns:
            continue
        s, lines = analyze(df[col], name)
        summaries.append(asdict(s))
        report.extend(lines)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sens_df = sensitivity_robustness(df)
    if not sens_df.empty:
        sens_df.to_csv(OUTPUTS_DIR / "econometrics_sensitivity.csv", index=False)
        report.extend(
            [
                "=" * 84,
                " 4) Assumption Sensitivity Band (+/-5%, Post-2022)",
                "=" * 84,
                sens_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
                "",
            ]
        )

    (OUTPUTS_DIR / "econometrics_report.txt").write_text("\n".join(report), encoding="utf-8")
    pd.DataFrame(summaries).to_csv(OUTPUTS_DIR / "econometrics_summary.csv", index=False)

    _, _, _, zero_lines = run_zero_tests()
    full_print = report + ([""] + zero_lines if zero_lines else [])
    print("\n".join(full_print))
    log.info("Econometrics report saved: outputs/econometrics_report.txt")
    return True


if __name__ == "__main__":
    setup_logging()
    run_tests()
