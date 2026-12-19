import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src import econometrics


def _synthetic_break_series(n: int = 96, break_idx: int = 49, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    post = (t >= break_idx).astype(float)
    seasonal = 40.0 * np.sin(2 * np.pi * dates.month / 12.0)
    y = 1000.0 + 3.0 * t + 300.0 * post + 25.0 * post * (t - break_idx) + seasonal + rng.normal(0, 12.0, n)
    return pd.Series(y, index=dates, name="y")


def test_ols_break_regression_fit_and_vif():
    y = _synthetic_break_series()
    break_date = y.index[49].strftime("%Y-%m-%d")  # 2022-02-01

    model, lags = econometrics.its_regression(y, break_date=break_date)
    assert lags == econometrics.newey_west_lags(len(y))
    assert model.params["post"] == pytest.approx(300.0, abs=30.0)
    assert model.params["post_trend"] == pytest.approx(25.0, abs=2.5)
    assert model.pvalues["post"] < 0.01
    assert model.pvalues["post_trend"] < 0.01

    summary, lines = econometrics.analyze(y, "Synthetic Series", break_date=break_date)
    assert summary.r2 > 0.99
    assert summary.adj_r2 > 0.99
    assert summary.f_stat > 500.0
    assert summary.f_p < 0.001
    assert summary.welch_p < 0.001
    assert np.isfinite(summary.max_core_vif)
    assert summary.max_core_vif < 10.0

    # Verify break-date centering (t - t0) dramatically lowers interaction VIF vs uncentered post * t
    X_centered = econometrics.design_matrix(y.index, break_date=break_date, seasonal=False)
    t = np.arange(len(y), dtype=float)
    post = X_centered["post"].to_numpy()
    X_uncentered = pd.DataFrame(
        {"const": 1.0, "trend": t, "post": post, "post_trend": post * t},
        index=y.index,
    )
    vif_centered = econometrics.compute_core_vif(X_centered)
    vif_uncentered = econometrics.compute_core_vif(X_uncentered)
    assert vif_centered < vif_uncentered
    assert "Overall ANOVA F-test" in "\n".join(lines)


def test_chow_structural_break_test():
    # Series with a real structural break -> Chow F must strongly reject stability
    y_break = _synthetic_break_series()
    X_break = sm.add_constant(
        pd.Series(econometrics._calendar_trend(y_break.index), index=y_break.index, name="trend")
    )
    f_stat, p_val = econometrics.chow_test(y_break, X_break, split=49)
    assert f_stat > 50.0
    assert p_val < 0.001

    # Pure linear trend + iid noise with no break -> Chow F should not reject stability
    rng = np.random.default_rng(21)
    dates = pd.date_range("2018-01-01", periods=96, freq="MS")
    t = np.arange(96, dtype=float)
    y_stable = pd.Series(500.0 + 4.0 * t + rng.normal(0, 15.0, 96), index=dates)
    X_stable = sm.add_constant(pd.Series(t, index=dates, name="trend"))
    _, p_stable = econometrics.chow_test(y_stable, X_stable, split=49)
    assert p_stable > 0.10


def test_residual_diagnostics_autocorrelation_and_heteroskedasticity():
    rng = np.random.default_rng(12)
    n = 96
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)

    # AR(1) autocorrelated errors
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.8 * e[i - 1] + rng.normal(0, 10.0)
    y_ar = pd.Series(500.0 + 2.0 * t + e, index=dates)
    X = econometrics.design_matrix(y_ar.index, "2022-02-01", seasonal=False)
    diag_ar = econometrics.residual_diagnostics(y_ar, X, bg_lags=4)
    assert diag_ar["dw_stat"] < 1.0
    assert diag_ar["bg_p"] < 0.01

    # Strongly heteroskedastic errors (variance grows with trend)
    het_err = rng.normal(0, 1.0 + 0.8 * t, n)
    y_het = pd.Series(500.0 + 2.0 * t + het_err, index=dates)
    diag_het = econometrics.residual_diagnostics(y_het, X, bg_lags=4)
    assert diag_het["bp_p"] < 0.05


def test_analyze_underdetermined_sample_safe():
    dates = pd.date_range("2018-01-01", periods=5, freq="MS")
    y = pd.Series([40000.0, 40500.0, 41000.0, 40200.0, 40800.0], index=dates, name="GLOBAL_PETRODOLLAR")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary, lines = econometrics.analyze(y, "Test 5 months", break_date="2022-02-01")
    assert not any("SingularMatrixWarning" in str(w.category) for w in caught)
    assert np.isnan(summary.ols_level_p)
    assert np.isnan(summary.r2)
    assert np.isnan(summary.adj_r2)
    assert np.isnan(summary.f_p)
    assert np.isnan(summary.max_core_vif)
    assert summary.n_post == 0
    assert "p=nan" in "\n".join(lines)


def test_sensitivity_robustness_bands():
    y = _synthetic_break_series()
    dates = y.index
    post = (dates >= pd.Timestamp("2022-02-01")).astype(float)
    total = np.full(len(dates), 40_000.0)
    py_base = y - 800.0
    py_low = py_base - 150.0 * post
    py_high = py_base + 150.0 * post
    df = pd.DataFrame(
        {
            "GLOBAL_TOTAL_KBD": total,
            "GLOBAL_PETROYUAN": py_base,
            "GLOBAL_PETROYUAN_Low_KBD": py_low,
            "GLOBAL_PETROYUAN_High_KBD": py_high,
            "GLOBAL_PETRODOLLAR": total - py_base,
            "GLOBAL_PETRODOLLAR_Low_KBD": total - py_high,
            "GLOBAL_PETRODOLLAR_High_KBD": total - py_low,
            "PETROYUAN_SHARE_PCT": py_base / total * 100.0,
        },
        index=dates,
    )
    sens = econometrics.sensitivity_robustness(df, break_date="2022-02-01")
    assert len(sens) == 9
    assert list(sens.columns) == [
        "series",
        "scenario",
        "ols_level_shift",
        "ols_level_p",
        "ols_slope_change",
        "ols_slope_p",
        "r2",
        "adj_r2",
    ]
    assert set(sens["series"]) == {
        "Global Petroyuan Volume (KBD)",
        "Global Petroyuan Share (%)",
        "Global Petrodollar Volume (KBD)",
    }
    assert set(sens["scenario"]) == {"Low (-5%)", "Baseline", "High (+5%)", "Low (+5% alt)", "High (-5% alt)"}


def test_price_discount_regression_and_gacc_jodi_xval():
    rng = np.random.default_rng(101)
    dates = pd.date_range("2018-01-01", periods=96, freq="MS")
    bd = pd.Timestamp("2022-02-01")
    t = np.arange(96, dtype=float)
    post = (dates >= bd).astype(float)
    spread = 2.0 + 10.0 * post + 2.5 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 1.0, 96)
    seasonal = 1.5 * np.cos(2 * np.pi * dates.month / 12.0)
    rus_share = 12.0 + 8.0 * post + 0.65 * spread + 0.1 * t + seasonal + rng.normal(0, 0.35, 96)

    cn_tot = 10_000.0 + 200.0 * np.sin(t / 5.0) + rng.normal(0, 30.0, 96)
    jodi_cn = cn_tot * 0.992 + rng.normal(0, 20.0, 96)

    zdf = pd.DataFrame(
        {
            "CN_Total_KBD": cn_tot,
            "JODI_CN_KBD": jodi_cn,
            "CN_Russia_Discount_USD_bbl": spread,
            "CN_Russia_Share_Pct": rus_share,
            "CN_Strict_Share_Pct": rus_share + 4.0,
            "CN_Broad_Share_Pct": rus_share + 8.0,
        },
        index=dates,
    )
    xv = econometrics.cross_validate_gacc_jodi(zdf)
    assert xv["n"] == 96
    assert xv["pearson_r"] > 0.98
    assert xv["mape_pct"] < 2.0

    disc = econometrics.price_discount_regression(zdf, break_date="2022-02-01")
    assert list(disc.columns) == [
        "series",
        "n_obs",
        "mean_discount_pre",
        "mean_discount_post",
        "discount_beta",
        "discount_se",
        "discount_t",
        "discount_p",
        "r2",
        "adj_r2",
    ]
    row = disc[disc["series"].str.contains("Russia Share")].iloc[0]
    assert row["discount_beta"] == pytest.approx(0.65, abs=0.12)
    assert row["discount_p"] < 0.001
