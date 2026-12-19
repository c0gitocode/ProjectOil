# ProjectOil: Sanctions, Trade Reallocation, and Petroyuan Settlement in Global Crude Oil Markets (2018–2026)

> **An Automated ETL Pipeline and Econometrics 1 Research Framework**  
> **Sample Period:** January 2018 – February 2026 ($N = 98$ months; $49$ pre-invasion, $49$ post-invasion)  
> **Coverage:** China (`GACC`), India (`DGCIS`/`JODI`), Türkiye (`EPDK`), United States (`EIA`), and Balanced `JODI` Economies

---

## Executive Summary

Following the February 2022 invasion of Ukraine, Western financial sanctions, maritime embargoes, and the G7/EU \$60/bbl price cap reshaped global crude oil trade flows and settlement currencies. **ProjectOil** is an automated Python ETL (Extract–Transform–Load) and **Econometrics 1** analysis pipeline structured around two pillars:

1. **Pillar I — Physical Trade Reallocation (Zero-Assumption Pillar):** Quantifies how crude oil imports shifted toward China, India, and Türkiye using strictly official customs and regulatory data (`GACC`, `DGCIS`, `EPDK`, `JODI`, `EIA`) with **zero currency-share assumptions**.
2. **Pillar II — Currency Settlement Shift (Petrodollar vs. Petroyuan Pillar):** Estimates non-USD/non-pegged settlement volumes using milestone-based, literature-backed settlement share schedules documented in [`data/assumptions/SOURCES.md`](data/assumptions/SOURCES.md), bounded by a $\pm 5\%$ post-2022 sensitivity band.

### Headline Empirical Findings (2018–01 to 2026–02)

* **Global Crude Trade Volume Stayed Stable (+1.20%):** Covered imports averaged **38,893.8 KBD** pre-war (2018–01 to 2022–01) and **39,359.0 KBD** post-war (2022–02 to 2026–02). Sanctions reallocated trade routes rather than reducing aggregate physical volume.
* **Zero-Assumption Sanctioned Crude Share More Than Doubled:** Without currency assumptions, the combined share of sanctioned crude imports into China, India, and Türkiye rose from **4.81% to 9.65%** (2.01×, $p = 0.0008$) under the **Strict** definition (Russia + Iran + Venezuela) and from **5.79% to 12.54%** (2.17×, $p = 0.0109$) under the **Broad** definition (including Malaysia STS transshipment flows).
* **Major Bilateral Reallocations:**
  * **India (`DGCIS` / `JODI`):** Russia's share surged from **2.22%** pre-war to **30.55%** post-war (level shift $= +17.11\text{ pp}$, $p < 0.0001$).
  * **Türkiye (`EPDK`):** Russia's share rose from **17.42%** to **43.29%** (level shift $= +16.76\text{ pp}$, $p = 0.0018$).
  * **China (`GACC`):** Direct Russian share rose from **15.45%** to **18.53%** ($+2.41\text{ pp}$, $p = 0.0045$), while the **Broad** sanctioned basket (including Malaysian STS transshipment) expanded from **21.95%** to **28.81%** ($+9.67\text{ pp}$, $p < 0.0001$).
* **Customs Price Discount Mechanism (`USD/bbl`):** Quantity-weighted `GACC` CIF unit values show Russian crude swung from a **+\$0.35/bbl premium** pre-war to an average **-\$5.83/bbl discount** post-war ($\Delta = \$6.19/\text{bbl}$). Controlling for break dummies, trend, and seasonality, each \$10/bbl widening in the Russian discount is associated with a **+1.07 pp** higher Russian share in Chinese imports ($p = 0.0942$).
* **Cross-Validation Accuracy (`GACC` vs. `JODI`):** Across all 98 months, Chinese customs totals align closely with `JODI` China imports: **Pearson $r = 0.9602$** ($p = 5.74 \times 10^{-55}$), **MAPE = 1.12%**, median absolute discrepancy **0.12%**.

---

## 1. System Architecture & Data Sources

Every transformation in [`src/transform.py`](src/transform.py) is a pure, unit-tested function operating in standardized **KBD** (thousand barrels per day; 1 metric tonne = 7.33 barrels using exact calendar days per month). Missing observations are never zero-filled or forward-filled (`ffill` is strictly avoided).

```mermaid
flowchart LR
    subgraph Extract["1. Extract Layer (src/extract/)"]
        JODI["JODI World Database\n(27 Economies, CSV)"]
        EIA["U.S. EIA API v2\n(Monthly + Weekly Fallback)"]
        EPDK["Türkiye EPDK\n(PDF/DOCX/XLSX/ZIP Parser)"]
        DGCIS["India DGCIS Portal\n(Headless Selenium Scraper)"]
        GACC["China Customs GACC\n(HS 2709 Partner Flows & USD)"]
    end

    subgraph Transform["2. Transform Layer (src/transform.py)"]
        UNITS["Unit Normalization\n(KG / Tonnes -> KBD)"]
        BASKET["Balanced Basket Filter\n(>=90% Coverage)"]
        ZERO["Zero-Assumption Engine\n(GLOBAL_ZERO_ASSUMPTION.csv)"]
        PETRO["Currency Block Engine\n(GLOBAL_PETRODOLLAR_VS_PETROYUAN.csv)"]
        PANEL["Long Panel Table\n(panel_long.csv)"]
    end

    subgraph Load["3. Storage Layer (src/load.py)"]
        SQL["SQLite Database\n(oil_database.db, 9 Data Tables)"]
    end

    subgraph Analytics["4. Econometrics 1 & Plots"]
        ECON["src/econometrics.py\n(OLS Break, VIF, DW/BG/BP, Chow, Discount OLS)"]
        VIZ["src/viz.py\n(6 Publication-Grade 300 DPI Figures)"]
    end

    JODI & EIA & EPDK & DGCIS & GACC --> UNITS
    UNITS --> BASKET --> ZERO & PETRO & PANEL
    ZERO & PETRO & PANEL --> SQL
    ZERO & PETRO --> ECON & VIZ
```

### Primary Data Sources

| Source | Institution | Coverage & Granularity | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| **JODI** | Joint Organisations Data Initiative | 27 countries, 2018–01 to 2026–02 (`CRUDEOIL`, `TOTIMPSB`, `KBD`) | Balanced global baseline (`JODI_OTHER_KBD`), India total imports (`IN`), China cross-validation (`JODI_CN_KBD`). |
| **EIA** | U.S. Energy Information Administration | United States, 2018–01 to 2026–02 | Official U.S. crude imports (`US_Imports_KBD`), bounded to `[START_DATE, END_DATE]`, with weekly fallback. |
| **EPDK** | Energy Market Regulatory Authority (Türkiye) | Monthly sector reports (`PDF`, `DOCX`, `XLSX`, `ZIP`) | Türkiye total (`TR_Total_Imports_KBD`) and Russian crude imports (`TR_Russia_Imports_KBD`). |
| **DGCIS** | Directorate General of Commercial Intelligence & Statistics (India) | 2021–04 to 2026–02 (`HS 27090000`) | India physical Russian crude imports (`IN_Russia_KBD`). Pre-2021–04 stays `NaN` in zero-assumption series. |
| **GACC** | General Administration of Customs (China) | Monthly partner-level (`Quantity_kg`, `USD`) | China partner crude imports (`Russia`, `Iran`, `Venezuela`, `Malaysia`, `Saudi Arabia`, `UAE`, `Iraq`, `Oman`, `Brazil`) and CIF unit prices (`USD/bbl`). |

---

## 2. Econometrics 1 Methodology

All statistical tests live in [`src/econometrics.py`](src/econometrics.py) and are deliberately scoped to core **Econometrics 1** theory for full interpretability:

1. **Pre- vs. Post-Break Descriptive Comparison:** Sample means before/after `2022-02` (`BREAK_DATE`) and Welch two-sample $t$-test (unequal variances).
2. **Multiple OLS with Structural Break & Seasonal Dummies:**
   $$Y_t = \beta_0 + \beta_1 \text{Trend}_t + \beta_2 \text{Post}_t + \beta_3 \text{Post}_t (\text{Trend}_t - t_0) + \sum_{m=2}^{12} \gamma_m D_{m,t} + u_t$$
   * `post` ($\beta_2$) measures the immediate level shift at February 2022.
   * `post_trend` ($\beta_3$) measures the post-war change in monthly slope; **centering at $t_0$** drastically reduces multicollinearity between `post` and the interaction term.
   * `m_2..m_12` are 11 monthly seasonal dummies (January omitted to avoid the dummy variable trap).
3. **Model Fit & Multicollinearity Control:** Classical $R^2$, **Adjusted $\bar{R}^2$**, overall **ANOVA $F$-test** (from plain OLS), and **Maximum Core Variance Inflation Factor (`VIF`)** across `trend`, `post`, and `post_trend`.
4. **Classical Gauss-Markov Diagnostics & Robust Inference:**
   * Autocorrelation: **Durbin-Watson (`DW`)** and **Breusch-Godfrey LM (`BG`)**.
   * Heteroskedasticity: **Breusch-Pagan (`BP`)**.
   * Inference uses **Newey-West HAC robust standard errors** ($L = \lfloor 4(T/100)^{2/9} \rfloor$), leaving OLS point estimates $\hat{\beta}$ unchanged while keeping $t$-statistics and $p$-values valid under heteroskedasticity and serial correlation.
5. **Known-Breakpoint Chow $F$-Test:** Tests parameter stability at February 2022 ($H_0$: pre- and post-break regression coefficients are equal) for both baseline `[const, trend]` and seasonally adjusted specifications.
6. **Customs Price Discount OLS & Cross-Validation:** Regresses China's Russian/sanctioned import share on the customs discount ($\text{Spread}_t = P^{\text{Benchmark}}_t - P^{\text{Russia}}_t$) controlling for trend, break dummies, and seasonality; cross-validates `GACC` totals against `JODI` via Pearson $r$ and MAPE.

---

## 3. Empirical Results & Literature-Backed Pillar II

### 3.1 Pillar I: Zero-Assumption Physical Trade Reallocation (2018–01 to 2026–02)

| Zero-Assumption Series | Obs ($N_{\text{pre}}/N_{\text{post}}$) | Pre-War Mean | Post-War Mean | OLS Level Shift (`post`, $p$) | OLS Slope Change (`post_trend`, $p$) | Chow $F$ (`2022-02`, $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **China Russian Share (`GACC`, %)** | 49 / 49 | 15.45% | **18.53%** | **+2.410** (0.0045) | +0.020 (0.5336) | 6.25 (0.0028) |
| **China Strict Share (`Rus+Iran+Ven`, %)** | 49 / 49 | 19.39% | **18.63%** | **+5.500** (0.0001) | **+0.299** (0.0000) | 65.48 (<0.0001) |
| **China Broad Share (`+Malaysia`, %)** | 49 / 49 | 21.95% | **28.81%** | **+9.673** (0.0000) | **+0.365** (0.0000) | 60.08 (<0.0001) |
| **Türkiye Russian Share (`EPDK`, %)** | 49 / 49 | 17.42% | **43.29%** | **+16.757** (0.0018) | +0.357 (0.0946) | 5.69 (0.0047) |
| **Global Covered (`CN+TR Strict`, %)** | 49 / 49 | 5.25% | **5.94%** | **+0.975** (0.0006) | **+0.064** (0.0000) | 38.57 (<0.0001) |
| **Global Covered (`CN+TR Broad`, %)** | 49 / 49 | 5.93% | **8.83%** | **+1.993** (0.0004) | **+0.086** (0.0000) | 34.28 (<0.0001) |
| **India Russian Share (`DGCIS/JODI`, %)** | 10 / 49 | 2.22% | **30.55%** | **+17.112** (0.0000) | -0.006 (0.9937) | 8.70 (0.0005) |
| **Global Zero-Assumption (`Strict`, %)** | 10 / 49 | 4.81% | **9.65%** | **+2.272** (0.0008) | -0.041 (0.6896) | 7.70 (0.0011) |
| **Global Zero-Assumption (`Broad`, %)** | 10 / 49 | 5.79% | **12.54%** | **+2.468** (0.0109) | -0.152 (0.2957) | 7.15 (0.0017) |

*Note:* India and full Global Zero-Assumption series start in `2021-04` (earliest month published on the DGCIS portal).

### 3.2 Customs Price Discount Mechanism (`GACC` Unit Values)

| Dependent Series | Obs ($N$) | Pre-War Mean Spread | Post-War Mean Spread | $\hat{\beta}_{\text{discount}}$ (HAC SE) | $p$-value | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **China Russia Share (%)** | 98 | -\$0.35/bbl (premium) | **+\$5.83/bbl (discount)** | **+0.1070** (0.0639) | 0.0942 | 0.5316 |
| **China Strict Share (%)** | 98 | -\$0.35/bbl (premium) | **+\$5.83/bbl (discount)** | +0.0892 (0.0761) | 0.2415 | 0.6475 |
| **China Broad Share (%)** | 98 | -\$0.35/bbl (premium) | **+\$5.83/bbl (discount)** | +0.0867 (0.1665) | 0.6025 | 0.6772 |

### 3.3 Pillar II: Literature-Backed Petrodollar vs. Petroyuan Block

Official customs data report trade values converted into USD rather than settlement currency. Pillar II therefore pairs physical partner flows with piecewise-constant settlement shares in [`data/assumptions/china_alt_currency_shares.csv`](data/assumptions/china_alt_currency_shares.csv) and [`data/assumptions/india_alt_currency_shares.csv`](data/assumptions/india_alt_currency_shares.csv), calibrated against a 4-tier source reliability hierarchy (232 cited sources, 2022–2026) documented in [`data/assumptions/SOURCES.md`](data/assumptions/SOURCES.md):

* **Bifurcated "Sanctions Wall" Architecture:** Sanction-forced corridors (`China–Russia`, `India–Russia`, `China–Iran / Venezuela / Malaysia–Indonesia STS`) shifted decisively to `CNY`, `RUB`, `RUB-INR`, and closed-loop RMB barter (`ChuXin`), whereas unsanctioned corridors (`Saudi Arabia`, `Brazil`, `Iraq`) remain at a `0%` audited baseline—confirmed by **Aramco 2026 H1/Q3 reports** (zero drawdown on expired Nov 2026 SAMA–PBOC swap; Sep 2026 mBridge exit), **Petrobras 2024–2025 SEC Form 20-F** (USD functional currency), and **CBI/FRBNY `IRAQ2`** (`SOMO` oil proceeds strictly in USD). Unobserved bilateral pilot trades are bounded by the $\pm 5\%$ sensitivity band.
* **Currency Classification & Shadow Dollarization:** **Petrodollar** includes USD, USD-pegged fiat currencies (`AED`, `SAR`, `OMR`), and 1:1 USD-backed stablecoins (**`USDT`**, used by Venezuela's `PDVSA` for ~50% of spot sales in 2024–2025 before the Jan 2026 halt); **Petroyuan / Alternative** covers `CNY`/`RMB`, `RUB`, and bilateral local-currency rails (`RUB-INR`, `MYR-CNY`), including closed-loop RMB pools.
* **Tier 1–2 Primary Sources:** Bank of Russia (`CBR` Q1 2026 BoP & Annual Reports), Russian Ministry of Energy (Sep 2025 crude/product split: `67% CNY + 24% RUB = 91%`), `House Select Committee on the CCP` (2025), `USCC` (Jan & Nov 2026), `TRM Labs` (Nov 2026), `Elliptic`, `Bruegel` (Dec 2026), `Carnegie Endowment` (Jul 2026), `Columbia CGEP`, `Kpler`, `BOFIT`, `OeNB`, `IMK` (Oct 2026), and `Reuters`/`Bloomberg`. Unverified Tier-4 viral claims (`"41% Saudi oil in yuan"`, `"60% Iraq oil in yuan"`) are explicitly excluded.
* **Conservative Lower-Bound Coverage:** Covered imports outside China and India (`JODI_OTHER`, `US`, and `TR`—since `EPDK` publishes volumes without currency invoicing data) are conservatively assigned a `0%` non-USD share.
* **Post-2022 Sensitivity Band ($\pm 5\%$):** [`outputs/econometrics_sensitivity.csv`](outputs/) evaluates `Low (-5%)`, `Baseline`, and `High (+5%)` scenarios across global Petroyuan volume (`KBD`), Petroyuan share (`%`), and Petrodollar volume (`KBD`). Run `python main.py --only-analysis` against your local `data/processed/` cache to regenerate the exact tables under the updated milestone schedules.

---

## 4. Generated Outputs & Visualizations

### Econometric Reports & Tables (`outputs/`)
* `econometrics_report.txt` & `econometrics_summary.csv` — Pillar II OLS break regressions, Adj. $R^2$, ANOVA $F$, VIF, DW/BG/BP diagnostics, Chow tests, and Welch $t$-tests.
* `econometrics_sensitivity.csv` — 9-row $\pm 5\%$ assumption sensitivity band summary (`Low`, `Baseline`, `High`).
* `econometrics_zero_assumption_report.txt` & `econometrics_zero_assumption_summary.csv` — Pillar I zero-assumption econometric battery and `GACC`–`JODI` cross-validation.
* `econometrics_discount_mechanism.csv` — Russian customs discount (`USD/bbl`) OLS regression table.

### Publication Figures (`outputs/*.png`, 300 DPI)
1. `petrodollar_vs_petroyuan_global.png` — Global Petrodollar vs. Petroyuan volume trajectories with $\pm 5\%$ post-2022 uncertainty bands.
2. `petroyuan_share_global.png` — Global Petroyuan share (`%`) of covered crude imports.
3. `china_currency_settlement_share.png` — China crude import currency settlement split (`%`).
4. `india_russian_crude_settlement_share.png` — India's Russian crude settlement breakdown (`USD + AED` vs. `CNY + RUB/INR`).
5. `zero_assumption_shares.png` — National (`CN`, `IN`, `TR`) and global (`Strict` vs. `Broad`) zero-assumption sanctioned crude shares.
6. `china_russia_discount_vs_share.png` — Dual-axis plot of China's Russian crude customs discount (`USD/bbl`) vs. Russian import share (`%`).

---

## 5. Reproducibility & Quick Start

```bash
# 1. Environment setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Add your EIA_API_KEY

# 2. Run pipeline
python main.py                   # Full ETL + Econometrics 1 + 6 Figures
python main.py --sources epdk    # Refresh a specific source and re-run downstream steps
python main.py --skip-extract    # Re-run Transform, SQLite Load, Econometrics, and Plots locally
python main.py --only-analysis   # Re-run Econometrics 1 tests and figures only

# 3. Run offline unit & E2E tests (35 tests)
pytest -v -W default
```

*(Note: Cached legacy Turkish CSV headers in local `tr_epdk_master.csv` and `us_crude_imports_kbd.csv` are normalized automatically on read, so `--skip-extract` remains backwards-compatible.)*

---

## Repository Structure

```text
ProjectOil/
├── main.py                              # CLI entrypoint & pipeline orchestrator
├── requirements.txt                     # Python dependencies
├── data/
│   ├── assumptions/                     # Cited currency-share CSVs + SOURCES.md
│   ├── raw/                             # Cached EPDK reports & GACC annual CSVs
│   └── processed/                       # Standardized KBD CSVs & oil_database.db
├── outputs/                             # Econometrics 1 reports (.txt/.csv) & 6 PNG figures
├── src/
│   ├── config.py                        # Central dates, constants, and file contracts
│   ├── units.py                         # Calendar-aware KG/Tonnes <-> KBD conversions
│   ├── transform.py                     # Pure transformations & Zero-Assumption engine
│   ├── load.py                          # SQLite loader with _metadata table (9 data tables)
│   ├── econometrics.py                  # Econometrics 1 suite (OLS, VIF, DW/BG/BP, Chow, discount)
│   ├── viz.py                           # Matplotlib/Seaborn visualization suite (6 figures)
│   └── extract/                         # Modular extractors (jodi, eia, epdk, dgcis, gacc)
└── tests/                               # 35 offline unit and E2E integration tests
```
