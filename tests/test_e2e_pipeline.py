import sqlite3

import numpy as np
import pandas as pd

import main as pipeline_main
from src import config, econometrics, load, logger, transform, viz


def test_full_pipeline_skip_extract_e2e(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    china_dir = raw_dir / "china"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    for d in (raw_dir, china_dir, proc_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Redirect paths into tmp_path (FILES dict is shared by reference across modules)
    for k, orig in list(config.FILES.items()):
        monkeypatch.setitem(config.FILES, k, proc_dir / orig.name)
    for mod in (config, transform, load, viz, econometrics, logger):
        if hasattr(mod, "OUTPUTS_DIR"):
            monkeypatch.setattr(mod, "OUTPUTS_DIR", out_dir)
    monkeypatch.setattr(logger, "_CONFIGURED", False)
    monkeypatch.setattr(transform, "CHINA_RAW_DIR", china_dir)
    monkeypatch.setattr(load, "DB_PATH", proc_dir / "oil_database.db")

    dates = pd.date_range("2020-01-01", "2024-12-01", freq="MS")
    monkeypatch.setattr(config, "START_DATE", "2020-01-01")
    monkeypatch.setattr(config, "END_DATE", "2024-12-01")
    monkeypatch.setattr(transform, "START_DATE", "2020-01-01")
    monkeypatch.setattr(transform, "END_DATE", "2024-12-01")
    monkeypatch.setattr(econometrics, "START_DATE", "2020-01-01")
    monkeypatch.setattr(econometrics, "END_DATE", "2024-12-01")
    monkeypatch.setattr(viz, "START_DATE", "2020-01-01")
    monkeypatch.setattr(viz, "END_DATE", "2024-12-01")

    rng = np.random.default_rng(123)
    # 1) JODI (JP, DE, KR + IN + CN; CN tests both double-count guard and GACC cross-validation)
    jodi_df = pd.DataFrame(
        {
            "JP": 2500.0 + rng.normal(0, 40, len(dates)),
            "DE": 1700.0 + rng.normal(0, 30, len(dates)),
            "KR": 2800.0 + rng.normal(0, 45, len(dates)),
            "IN": 4500.0 + rng.normal(0, 60, len(dates)),
            "CN": 3250.0 + rng.normal(0, 50, len(dates)),
        },
        index=dates,
    )
    jodi_df.to_csv(config.FILES["jodi"])

    # 2) EIA (US) - legacy column name confirms backwards compatibility for cached CSVs
    pd.DataFrame({"ABD_Ithalat_KBD": 6000.0 + rng.normal(0, 80, len(dates))}, index=dates).to_csv(
        config.FILES["eia"]
    )

    # 3) EPDK (TR) - mixed legacy/new Turkish columns confirm backwards compatibility
    epdk_df = pd.DataFrame(
        {
            "Tarih": dates.strftime("%Y-%m-%d"),
            "TR_Toplam_Ithalat_KBD": 650.0 + rng.normal(0, 15, len(dates)),
            "TR_Rusya_Iskontosu_KBD": [100.0 if i < 25 else np.nan for i in range(len(dates))],
            "TR_Rusya_Ithalat_KBD": [np.nan if i < 25 else 300.0 for i in range(len(dates))],
            "TR_Rusya_Disi_KBD": 350.0,
        }
    )
    epdk_df.to_csv(config.FILES["epdk"], index=False)

    # 4) DGCIS (India)
    dgcis_rows = []
    for d in dates:
        if d >= pd.Timestamp("2021-04-01"):
            ton = "200,000" if d < pd.Timestamp("2022-02-01") else "5,000,000"
            dgcis_rows.append({"Period": d.strftime("%b-%Y"), "Unit": "TON", "Qty": ton})
    pd.DataFrame(dgcis_rows).to_csv(config.FILES["dgcis"], index=False)

    # 5) GACC raw annual China CSVs (post-2022 Russian volume/discount shift + Malaysia)
    for y in range(2020, 2025):
        gacc_rows = []
        for m in range(1, 13):
            is_post = (y, m) >= (2022, 2)
            rus_qty = (8_000_000_000 if is_post else 5_500_000_000) + int(rng.normal(0, 1e8))
            rus_usd = (3_300_000_000 if is_post else 2_900_000_000) + int(rng.normal(0, 4e7))
            sau_qty = 6_500_000_000 + int(rng.normal(0, 1e8))
            sau_usd = 3_900_000_000 + int(rng.normal(0, 4e7))
            gacc_rows.append({"Date of data": f"{y}-{m:02d}", "Trading partner": "Russia", "Quantity": str(rus_qty), "US dollar": str(rus_usd)})
            gacc_rows.append({"Date of data": f"{y}-{m:02d}", "Trading partner": "Saudi Arabia", "Quantity": str(sau_qty), "US dollar": str(sau_usd)})
            if is_post:
                gacc_rows.append({"Date of data": f"{y}-{m:02d}", "Trading partner": "Malaysia", "Quantity": "1200000000", "US dollar": "650000000"})
        pd.DataFrame(gacc_rows).to_csv(china_dir / f"{y}_china.csv", index=False)

    rc = pipeline_main.main(["--skip-extract"])
    assert rc == 0

    # Processed CSV outputs
    for key in ("china_imports", "china_payment", "india", "global", "zero_global", "panel"):
        assert config.FILES[key].exists(), f"Missing output CSV: {key}"

    # SQLite tables and _metadata
    with sqlite3.connect(proc_dir / "oil_database.db") as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {
            "global_petrodollar_petroyuan",
            "global_zero_assumption",
            "panel_long",
            "china_payment",
            "india_analysis",
            "_metadata",
        } <= tables
        assert "tr_master_analysis" not in tables
        global_rows = conn.execute("SELECT COUNT(*) FROM global_petrodollar_petroyuan").fetchone()[0]
        zero_rows = conn.execute("SELECT COUNT(*) FROM global_zero_assumption").fetchone()[0]
        assert global_rows == 60
        assert zero_rows == 60

    # 6 Econometrics 1 reports and summary tables (no panel DiD / event study files)
    for fname in (
        "econometrics_report.txt",
        "econometrics_summary.csv",
        "econometrics_sensitivity.csv",
        "econometrics_zero_assumption_summary.csv",
        "econometrics_zero_assumption_report.txt",
        "econometrics_discount_mechanism.csv",
    ):
        assert (out_dir / fname).exists(), f"Missing econometrics output: {fname}"
    assert not (out_dir / "econometrics_panel_summary.csv").exists()
    assert not (out_dir / "econometrics_panel_event_study.csv").exists()

    sens = pd.read_csv(out_dir / "econometrics_sensitivity.csv")
    assert len(sens) == 9
    assert {"Low (-5%)", "Baseline", "High (+5%)"} <= set(sens["scenario"])

    # 6 English 300 DPI PNG figures (no event study plot)
    for img in (
        "petrodollar_vs_petroyuan_global.png",
        "petroyuan_share_global.png",
        "china_currency_settlement_share.png",
        "india_russian_crude_settlement_share.png",
        "zero_assumption_shares.png",
        "china_russia_discount_vs_share.png",
    ):
        p = out_dir / img
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {img}"
    assert not (out_dir / "panel_did_event_study.png").exists()

    # --only-analysis mode should run cleanly against existing processed CSVs
    rc_only = pipeline_main.main(["--only-analysis"])
    assert rc_only == 0


def test_extract_source_fault_isolation(monkeypatch):
    calls = []

    def fail_src():
        calls.append("fail")
        raise RuntimeError("Network error")

    def ok_src():
        calls.append("ok")

    monkeypatch.setitem(pipeline_main.SOURCES, "jodi", fail_src)
    monkeypatch.setitem(pipeline_main.SOURCES, "eia", ok_src)
    ext_res = pipeline_main._extract_step(["jodi", "eia"])
    assert calls == ["fail", "ok"]
    assert ext_res == {"extract/jodi": False, "extract/eia": True}
