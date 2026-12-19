import numpy as np
import pandas as pd
import pytest

from src import config, transform


def test_assumptions_csv_validity_and_band_start():
    cn_shares = transform.load_shares(config.ASSUMPTION_FILES["china"])
    in_shares = transform.load_shares(config.ASSUMPTION_FILES["india"])
    assert not cn_shares.empty
    assert not in_shares.empty
    assert not cn_shares["source"].str.contains("kaynak eklenmeli", case=False, na=False).any()
    assert not in_shares["source"].str.contains("kaynak eklenmeli", case=False, na=False).any()

    dates = pd.to_datetime(["2020-01-01", "2022-01-01", "2022-02-01", "2024-08-01", "2026-02-01"])
    wide = transform.shares_for_dates(cn_shares, dates)
    assert wide.loc["2020-01-01", "russia"] == pytest.approx(0.0)
    assert wide.loc["2022-02-01", "russia"] == pytest.approx(0.10)
    assert wide.loc["2024-08-01", "russia"] == pytest.approx(0.91)
    assert wide.loc["2024-08-01", "iran"] == pytest.approx(0.92)
    assert wide.loc["2024-08-01", "venezuela"] == pytest.approx(0.50)
    assert wide.loc["2026-02-01", "venezuela"] == pytest.approx(0.05)
    assert wide.loc["2024-08-01", "brazil"] == pytest.approx(0.0)
    assert wide.loc["2024-08-01", "saudi"] == pytest.approx(0.0)

    sc = transform.share_scenarios(wide)
    # Uncertainty band must stay closed before 2022-02 (High == Low == Base)
    assert (sc["_High"].loc["2020-01-01"] == sc[""].loc["2020-01-01"]).all()
    assert (sc["_Low"].loc["2022-01-01"] == sc[""].loc["2022-01-01"]).all()
    assert sc["_High"].loc["2022-02-01", "russia"] == pytest.approx(0.15)
    assert sc["_Low"].loc["2022-02-01", "russia"] == pytest.approx(0.05)


def test_compute_china_imports_and_payment():
    raw = pd.DataFrame(
        [
            {"Date of data": "2021-01", "Trading partner": "World", "Quantity": "999999999", "US dollar": "1"},
            {"Date of data": "2021-01", "Trading partner": "Russia", "Quantity": "1,000,000", "US dollar": "400000"},
            {"Date of data": "2021-01", "Trading partner": "Iran", "Quantity": "500000", "US dollar": "150000"},
            {"Date of data": "2023-01", "Trading partner": "Russia", "Quantity": "2000000", "US dollar": "1000000"},
            {"Date of data": "2023-01", "Trading partner": "Venezuela, RB", "Quantity": "1000000", "US dollar": "400000"},
            {"Date of data": "2023-01", "Trading partner": "Saudi Arabia", "Quantity": "2000000", "US dollar": "1200000"},
        ]
    )
    imp = transform.compute_china_imports(raw)
    world_2021 = imp[(imp["Date"] == "2021-01-01") & (imp["Partner"] == "World")].iloc[0]
    assert world_2021["Quantity_kg"] == pytest.approx(1_500_000.0)
    assert world_2021["KBD"] == pytest.approx(1500.0 * config.BBL_PER_TONNE / 1000.0 / 31.0)

    pay = transform.compute_china_payment(imp, transform.load_shares(config.ASSUMPTION_FILES["china"]))
    assert {"CN_iran_KBD", "CN_venezuela_KBD"} <= set(pay.columns)
    assert pay.loc["2021-01-01", "CN_iran_KBD"] > 0.0
    assert pay.loc["2023-01-01", "CN_venezuela_KBD"] > 0.0
    # Accounting identity: Petroyuan + Petrodollar == Total and cross-symmetry of low/high bands
    assert (pay["China_Petroyuan_KBD"] + pay["China_Petrodollar_KBD"]).tolist() == pytest.approx(
        pay["China_Total_KBD"].tolist(), abs=0.01
    )
    assert (pay["China_Petroyuan_Low_KBD"] + pay["China_Petrodollar_High_KBD"]).tolist() == pytest.approx(
        pay["China_Total_KBD"].tolist(), abs=0.01
    )
    assert pay.loc["2021-01-01", "China_Petroyuan_High_KBD"] == pytest.approx(
        pay.loc["2021-01-01", "China_Petroyuan_Low_KBD"]
    )


def test_compute_dgcis_and_india_bounds():
    dgcis = pd.DataFrame(
        [
            {"Period": "May-2023", "Unit": "TON", "Qty": "1,00,000"},  # Indian comma grouping = 100k tonnes
            {"Period": "May-2023", "Unit": "KGS", "Qty": "5,000,000"},  # 5k tonnes
            {"Period": "Jun-2023", "Unit": "MT", "Qty": "99999999.0"},  # Oversized -> capped at total
        ]
    )
    rus = transform.compute_dgcis_russia_kbd(dgcis)
    expected_may = 105_000.0 * config.BBL_PER_TONNE / 1000.0 / 31.0
    assert rus.loc["2023-05-01"] == pytest.approx(expected_may)

    jodi = pd.DataFrame(
        {"IN": [4000.0, 4200.0, 4300.0, 4100.0]},
        index=pd.to_datetime(["2020-01-01", "2022-05-01", "2023-05-01", "2023-06-01"]),
    )
    ind = transform.compute_india(jodi, rus, transform.load_shares(config.ASSUMPTION_FILES["india"]))
    # In 2020 DGCIS is absent but Alt_Share=0 -> Petroyuan=0, Petrodollar=Total
    assert ind.loc["2020-01-01", "Petroyuan_KBD"] == pytest.approx(0.0)
    assert ind.loc["2020-01-01", "Petrodollar_KBD"] == pytest.approx(4000.0)
    # In 2022-05 Alt_Share > 0 and DGCIS is missing -> must stay NaN (no ffill)
    assert pd.isna(ind.loc["2022-05-01", "Petroyuan_KBD"])
    # In 2023-06 even when Russian volume exceeds total, Petroyuan <= Total and Petrodollar >= 0
    assert ind.loc["2023-06-01", "Petroyuan_KBD"] <= ind.loc["2023-06-01", "Total_Imports_KBD"]
    assert ind.loc["2023-06-01", "Petrodollar_KBD"] >= 0.0


def test_compute_jodi_other_balanced_basket_and_panel_unsorted_index():
    dates = pd.date_range("2022-01-01", periods=10, freq="MS")
    # JP 100% present, DE missing 1 month (9/10=90% -> required, NaN in that month),
    # IE 40% (irregular -> excluded from balanced basket),
    # IN/CN/US/TR excluded to prevent double counting
    jodi = pd.DataFrame(
        {
            "JP": [100.0] * 10,
            "DE": [50.0, 50.0, np.nan, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
            "IE": [20.0, np.nan, np.nan, np.nan, 20.0, np.nan, np.nan, np.nan, 20.0, 20.0],
            "IN": [999.0] * 10,
            "US": [888.0] * 10,
            "TR": [777.0] * 10,
        },
        index=dates,
    )
    other = transform.compute_jodi_other(jodi, required_coverage=0.90)
    assert other.loc[dates[0], "JODI_OTHER_KBD"] == pytest.approx(150.0)  # IE excluded
    assert other.loc[dates[4], "JODI_OTHER_KBD"] == pytest.approx(150.0)  # Fixed basket even when IE reports
    assert pd.isna(other.loc[dates[2], "JODI_OTHER_KBD"])  # DE missing -> NaN

    us = pd.DataFrame({"US_Imports_KBD": [500.0] * 10}, index=dates)
    tr = pd.DataFrame({"TR_Total_Imports_KBD": [200.0] * 10}, index=dates)
    india = pd.DataFrame(
        {
            "Petrodollar_KBD": [300.0] * 10,
            "Petroyuan_KBD": [50.0] * 10,
            "Petroyuan_High_KBD": [60.0] * 10,
            "Petroyuan_Low_KBD": [40.0] * 10,
        },
        index=dates,
    )
    china = pd.DataFrame(
        {
            "China_Petrodollar_KBD": [800.0] * 10,
            "China_Petroyuan_KBD": [200.0] * 10,
            "China_Petroyuan_High_KBD": [220.0] * 10,
            "China_Petroyuan_Low_KBD": [180.0] * 10,
        },
        index=dates,
    )
    panel = transform.compute_panel(jodi, us, tr, india, china, start="2022-01-01", end="2022-10-01")
    regions = set(panel["region"].unique())
    assert {"JP", "DE", "IE", "US", "TR", "IN", "CN"} == regions
    assert panel.duplicated(subset=["Date", "region"]).sum() == 0
    assert panel.loc[panel["region"] == "CN", "petroyuan_share_pct"].iloc[0] == pytest.approx(20.0)


def test_compute_zero_assumption_global_strict_broad_discount_and_no_backfill():
    dates = pd.to_datetime(["2021-01-01", "2021-06-01", "2022-06-01"])
    jodi = pd.DataFrame(
        {
            "JP": [2000.0, 2000.0, 2000.0],
            "IN": [4000.0, 4200.0, 4500.0],
            "CN": [10000.0, 10000.0, 10000.0],
        },
        index=dates,
    )
    us = pd.DataFrame({"US_Imports_KBD": [6000.0, 6000.0, 6000.0]}, index=dates)
    tr = pd.DataFrame(
        {"TR_Total_Imports_KBD": [600.0, 600.0, 700.0], "TR_Russia_Imports_KBD": [100.0, 120.0, 350.0]},
        index=dates,
    )
    # 2021-01 lacks DGCIS -> stays NaN; 2022-06 overflow gets capped at IN_Total
    dgcis_rus = pd.Series([800.0, 9999.0], index=pd.to_datetime(["2021-06-01", "2022-06-01"]))

    kg_per_bbl = 1000.0 / config.BBL_PER_TONNE
    gacc_rows = []
    for d in dates:
        # Russia @ $50/bbl, Malaysia @ $60/bbl, Indonesia @ $55/bbl (excluded from benchmark), Saudi Arabia @ $80/bbl
        gacc_rows.append({"Date": d, "Partner": "Russia", "Quantity_kg": 1000.0 * kg_per_bbl, "USD": 50_000.0, "KBD": 1000.0})
        gacc_rows.append({"Date": d, "Partner": "Iran", "Quantity_kg": 200.0 * kg_per_bbl, "USD": 9_000.0, "KBD": 200.0})
        gacc_rows.append({"Date": d, "Partner": "Venezuela", "Quantity_kg": 100.0 * kg_per_bbl, "USD": 4_500.0, "KBD": 100.0})
        gacc_rows.append({"Date": d, "Partner": "Malaysia", "Quantity_kg": 500.0 * kg_per_bbl, "USD": 30_000.0, "KBD": 500.0})
        gacc_rows.append({"Date": d, "Partner": "Indonesia", "Quantity_kg": 300.0 * kg_per_bbl, "USD": 16_500.0, "KBD": 300.0})
        gacc_rows.append({"Date": d, "Partner": "Saudi Arabia", "Quantity_kg": 1000.0 * kg_per_bbl, "USD": 80_000.0, "KBD": 1000.0})
        gacc_rows.append({"Date": d, "Partner": "World", "Quantity_kg": 3100.0 * kg_per_bbl, "USD": 190_000.0, "KBD": 10_000.0})
    china_imp = pd.DataFrame(gacc_rows)

    z = transform.compute_zero_assumption_global(
        jodi, us, tr, dgcis_rus, china_imp, start="2021-01-01", end="2022-06-01"
    )
    assert pd.isna(z.loc["2021-01-01", "IN_Russia_KBD"])
    assert pd.isna(z.loc["2021-01-01", "Zero_Broad_Share_Pct"])
    assert z.loc["2021-01-01", "CN_Iran_Ven_KBD"] == pytest.approx(300.0)
    assert z.loc["2021-01-01", "CN_Indonesia_KBD"] == pytest.approx(300.0)
    assert z.loc["2021-01-01", "CN_TR_Sanctioned_Strict_KBD"] == pytest.approx(1400.0)
    # CN_Broad = 1300 (Strict) + 500 (MY) + 300 (ID) = 2100; + 100 (TR) = 2200
    assert z.loc["2021-01-01", "CN_TR_Sanctioned_Broad_KBD"] == pytest.approx(2200.0)

    # Price discount check: Benchmark ($80 Saudi only; Iran/Ven/Malaysia/Indonesia excluded) - Russia ($50) = $30/bbl
    assert z.loc["2021-06-01", "CN_Russia_Discount_USD_bbl"] == pytest.approx(30.0)
    assert z.loc["2021-06-01", "GACC_vs_JODI_CN_Diff_Pct"] == pytest.approx(0.0)

    # 2021-06: Strict = 1300 (CN) + 800 (IN) + 120 (TR) = 2220; Broad = +500 (MY) + 300 (ID) = 3020
    assert z.loc["2021-06-01", "Zero_Strict_KBD"] == pytest.approx(2220.0)
    assert z.loc["2021-06-01", "Zero_Broad_KBD"] == pytest.approx(3020.0)

    # 2022-06: IN_Russia_KBD (9999) capped at JODI total (4500)
    assert z.loc["2022-06-01", "IN_Russia_KBD"] == pytest.approx(4500.0)
    assert z.loc["2022-06-01", "Zero_Strict_KBD"] == pytest.approx(1300.0 + 4500.0 + 350.0)
    assert z.loc["2022-06-01", "Zero_Broad_KBD"] == pytest.approx(2100.0 + 4500.0 + 350.0)


def test_legacy_turkish_columns_auto_normalized_in_global_and_zero():
    dates = pd.to_datetime(["2022-01-01", "2022-02-01"])
    jodi = pd.DataFrame({"JP": [2000.0, 2000.0], "IN": [4000.0, 4000.0], "CN": [10000.0, 10000.0]}, index=dates)
    us_legacy = pd.DataFrame({"ABD_Ithalat_KBD": [6000.0, 6100.0]}, index=dates)
    tr_legacy = pd.DataFrame(
        {"TR_Toplam_Ithalat_KBD": [600.0, 650.0], "TR_Rusya_Ithalat_KBD": [120.0, 260.0]},
        index=pd.DatetimeIndex(dates, name="Tarih"),
    )
    india = pd.DataFrame(
        {
            "Petrodollar_KBD": [3900.0, 3800.0],
            "Petrodollar_High_KBD": [3900.0, 3850.0],
            "Petrodollar_Low_KBD": [3900.0, 3750.0],
            "Petroyuan_KBD": [100.0, 200.0],
            "Petroyuan_High_KBD": [100.0, 250.0],
            "Petroyuan_Low_KBD": [100.0, 150.0],
        },
        index=dates,
    )
    china = pd.DataFrame(
        {
            "China_Petrodollar_KBD": [9000.0, 8800.0],
            "China_Petrodollar_High_KBD": [9000.0, 8900.0],
            "China_Petrodollar_Low_KBD": [9000.0, 8700.0],
            "China_Petroyuan_KBD": [1000.0, 1200.0],
            "China_Petroyuan_High_KBD": [1000.0, 1300.0],
            "China_Petroyuan_Low_KBD": [1000.0, 1100.0],
        },
        index=dates,
    )
    g = transform.compute_global(jodi, us_legacy, tr_legacy, india, china, start="2022-01-01", end="2022-02-01")
    assert len(g) == 2
    assert g.loc["2022-02-01", "US_Imports_KBD"] == pytest.approx(6100.0)
    assert g.loc["2022-02-01", "TR_Total_Imports_KBD"] == pytest.approx(650.0)

    kg_per_bbl = 1000.0 / config.BBL_PER_TONNE
    china_imp = pd.DataFrame(
        [
            {"Date": d, "Partner": "Russia", "Quantity_kg": 1000.0 * kg_per_bbl, "USD": 50_000.0, "KBD": 1000.0}
            for d in dates
        ]
        + [{"Date": d, "Partner": "World", "Quantity_kg": 1000.0 * kg_per_bbl, "USD": 50_000.0, "KBD": 10_000.0} for d in dates]
    )
    z = transform.compute_zero_assumption_global(
        jodi, us_legacy, tr_legacy, pd.Series([500.0, 600.0], index=dates), china_imp, start="2022-01-01", end="2022-02-01"
    )
    assert z.loc["2022-02-01", "US_Total_KBD"] == pytest.approx(6100.0)
    assert z.loc["2022-02-01", "TR_Russia_KBD"] == pytest.approx(260.0)
