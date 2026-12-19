# ProjectOil: Trade Reallocation and Petroyuan Settlement in Global Crude Oil Markets (2018–2026)

After the February 2022 invasion of Ukraine and the G7/EU \$60/bbl price cap, headlines frequently claimed that global crude oil trade was leaving the US dollar behind. I built ProjectOil to check two separate questions using data from January 2018 to February 2026 (98 months: 49 pre-war, 49 post-war):

1. How much physical crude oil actually shifted toward China, India, and other major buyers in official customs and regulatory data (with zero currency assumptions)?
2. Based on central bank reports, company filings, and trade tracking, how much of that trade is realistically settled in non-USD currencies like yuan or rubles instead of USD or USD-pegged currencies?

Official customs databases (`GACC`, `DGCIS`, `EPDK`, `JODI`, `EIA`) report trade values converted into USD rather than the currency written on the invoice. Because of that, I kept the physical trade analysis completely separate from the currency settlement estimates.

---

## 1. Data Sources & Pipeline

All scripts convert physical quantities to thousand barrels per day (`KBD`) using 7.33 barrels per metric tonne and the exact number of calendar days in each month ([`src/units.py`](src/units.py)). Missing months stay `NaN` rather than being filled with zeros or `ffill()`, since forward-filling monthly trade series introduces artificial autocorrelation.

```mermaid
flowchart LR
    subgraph Extract["Extract (src/extract/)"]
        JODI["JODI CSV\n(27 Countries)"]
        EIA["EIA API v2\n(US Imports)"]
        EPDK["EPDK Reports\n(PDF/DOCX/XLSX/ZIP)"]
        DGCIS["DGCIS Portal\n(Selenium Scraper)"]
        GACC["GACC Customs\n(China Partner Flows)"]
    end

    subgraph Transform["Transform (src/transform.py)"]
        CLEAN["KBD Units &\n90% Balanced JODI Basket"]
        ZERO["Zero-Assumption Series\n(GLOBAL_ZERO_ASSUMPTION.csv)"]
        CURR["Settlement Block Series\n(GLOBAL_PETRODOLLAR_VS_PETROYUAN.csv)"]
    end

    subgraph Output["Storage, Tests & Plots"]
        DB["SQLite\n(oil_database.db)"]
        ECON["Econometrics\n(src/econometrics.py)"]
        VIZ["6 Figures\n(outputs/*.png)"]
    end

    JODI & EIA & EPDK & DGCIS & GACC --> CLEAN
    CLEAN --> ZERO & CURR
    ZERO & CURR --> DB & ECON & VIZ
```

| Source | Coverage | What It Provides |
| :--- | :--- | :--- |
| **JODI** | 27 economies, 2018-01 to 2026-02 | Balanced baseline (`JODI_OTHER_KBD`), India total imports, China cross-check (`JODI_CN_KBD`). |
| **EIA** | United States, 2018-01 to 2026-02 | Monthly U.S. crude imports (`US_Imports_KBD`), with weekly fallback if the monthly series fails. |
| **EPDK** | Türkiye, monthly reports | Total (`TR_Total_Imports_KBD`) and Russian (`TR_Russia_Imports_KBD`) imports parsed from PDF/DOCX/XLSX/ZIP. |
| **DGCIS** | India, 2021-04 to 2026-02 | Physical Russian crude imports (`HS 27090000`). Pre-2021-04 stays `NaN`. |
| **GACC** | China, monthly partner data | Partner-level imports (`Quantity_kg`, `USD`) used for volumes and CIF unit prices (`USD/bbl`). |

Key data-cleaning choices:
* The JODI baseline only includes countries reporting at least 90% of the months so irregular reporters do not cause artificial jumps in the global total.
* Independent cross-validation between Chinese customs (`GACC`) and `JODI` China crude totals across all 98 months yields Pearson $r = 0.9602$ ($p = 5.74 \times 10^{-55}$), `MAPE = 1.12%`, and median absolute difference `0.12%`.
* For China's unsanctioned benchmark unit price, `russia`, `iran`, `venezuela`, `malaysia`, and `indonesia` are excluded so discounted STS-rebranded cargoes do not distort the price spread.

---

## 2. Econometric Model

All statistical checks in [`src/econometrics.py`](src/econometrics.py) use standard OLS and time-series diagnostics:

* **Pre/post comparison:** Sample means before and after February 2022 (`BREAK_DATE`), plus a Welch two-sample $t$-test.
* **Multiple OLS with structural break and seasonal dummies:**
  $$Y_t = \beta_0 + \beta_1 \text{Trend}_t + \beta_2 \text{Post}_t + \beta_3 \text{Post}_t (\text{Trend}_t - t_0) + \sum_{m=2}^{12} \gamma_m D_{m,t} + u_t$$
  * `post` ($\beta_2$) captures the immediate level shift at February 2022 and `post_trend` ($\beta_3$) captures the change in monthly slope. Centering the interaction term at $t_0$ keeps multicollinearity (`VIF`) much lower than using `post * trend`.
  * Eleven monthly dummies (`m_2..m_12`, January omitted) control for seasonality without falling into the dummy variable trap.
* **Fit, multicollinearity, and diagnostics:** The script reports $R^2$, adjusted $\bar{R}^2$, overall ANOVA $F$-test, max core `VIF` (`trend`, `post`, `post_trend`), `Durbin-Watson` and `Breusch-Godfrey` autocorrelation tests, and the `Breusch-Pagan` heteroskedasticity test. Because monthly trade data show autocorrelation and heteroskedasticity, $t$-inference uses Newey-West `HAC` standard errors ($L = \lfloor 4(T/100)^{2/9} \rfloor$) while leaving OLS point estimates unchanged.
* **Structural break test:** Known-date `Chow F-test` at `2022-02` (both baseline and with month dummies).
* **Price discount regression:** Regresses China's Russian/sanctioned import share on the customs discount ($\text{Benchmark} - \text{Russia}$ in `USD/bbl`), controlling for trend, break dummies, and seasonality.

---

## 3. Results

### 3.1 Physical Trade & Price Discount (Zero Assumptions, 2018-01 to 2026-02)

Covered global crude imports stayed roughly flat (+1.2%): averaging `38,894 KBD` before February 2022 and `39,359 KBD` after. Sanctions mainly rerouted barrels rather than cutting total volume.

| Series | Months (Pre/Post) | Pre Mean | Post Mean | OLS Shift (`post`, $p$) | Slope Change (`post_trend`, $p$) | Chow $F$ (`2022-02`, $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| China Russia Share (`GACC`, %) | 49 / 49 | 15.45% | 18.53% | +2.410 (0.0045) | +0.020 (0.5336) | 6.25 (0.0028) |
| China Strict Share (`Rus+Iran+Ven`, %) | 49 / 49 | 19.39% | 18.63% | +5.500 (0.0001) | +0.299 (0.0000) | 65.48 (<0.0001) |
| China Broad Share (`+Malaysia`, %) | 49 / 49 | 21.95% | 28.81% | +9.673 (0.0000) | +0.365 (0.0000) | 60.08 (<0.0001) |
| Türkiye Russia Share (`EPDK`, %) | 49 / 49 | 17.42% | 43.29% | +16.757 (0.0018) | +0.357 (0.0946) | 5.69 (0.0047) |
| Global Covered (`CN+TR Strict`, %) | 49 / 49 | 5.25% | 5.94% | +0.974 (0.0006) | +0.064 (0.0000) | 38.57 (<0.0001) |
| Global Covered (`CN+TR Broad`, %) | 49 / 49 | 5.93% | 8.83% | +1.992 (0.0004) | +0.086 (0.0000) | 34.32 (<0.0001) |
| India Russia Share (`DGCIS/JODI`, %) | 10 / 49 | 2.22% | 30.55% | +17.112 (0.0000) | -0.006 (0.9937) | 8.70 (0.0005) |
| Global Zero-Assumption (`Strict`, %) | 10 / 49 | 4.81% | 9.65% | +2.270 (0.0008) | -0.041 (0.6886) | 7.70 (0.0011) |
| Global Zero-Assumption (`Broad`, %) | 10 / 49 | 5.79% | 12.54% | +2.467 (0.0109) | -0.153 (0.2953) | 7.16 (0.0017) |

*Note:* India and the full global zero-assumption series start in `2021-04`, the earliest month available on the DGCIS portal. [`src/transform.py`](src/transform.py) now also includes Indonesia STS (`CN_Indonesia_KBD`) inside `CN_Broad_KBD` / `Zero_Broad_KBD` (run `python main.py --skip-extract` locally to refresh the `Broad` rows and `zero_assumption_shares.png`).

In Chinese customs data (`GACC`, excluding `russia`, `iran`, `venezuela`, `malaysia`, and `indonesia` from the benchmark basket), Russian crude shifted from a small pre-war premium (`-$0.36/bbl` spread) to an average post-war discount (`+$5.87/bbl`, a `$6.23/bbl` swing). In the level OLS regression (`N = 98`), a `$10/bbl` wider discount corresponds to roughly `+1.00 pp` higher Russian import share in China (`p = 0.1237`, $R^2 = 0.53$, Adj. $\bar{R}^2 = 0.44$).

![Zero-assumption sanctioned crude shares among major buyers and covered global imports](docs/images/zero_assumption_shares.png)

### 3.2 Currency Settlement Findings (`data/assumptions/`)

To estimate non-USD settlement, I paired physical partner volumes with piecewise-constant shares in [`china_alt_currency_shares.csv`](data/assumptions/china_alt_currency_shares.csv) and [`india_alt_currency_shares.csv`](data/assumptions/india_alt_currency_shares.csv). Every assumption is calibrated against primary reports, corporate filings, and trade tracking (full bibliography and methodology in [`data/assumptions/SOURCES.md`](data/assumptions/SOURCES.md)).

The evidence does not show a broad switch away from the dollar. Instead, sanctions split global crude settlement into two groups:

* **Sanction-forced corridors moved away from USD:**
  * Russian oil and product exports reached roughly `67% CNY + 24% RUB` (`91%` non-USD) by September 2025, shifting further toward rubles after June 2024 `MOEX` and `VTB Shanghai` secondary sanctions tightened Chinese bank compliance.
  * Iran–China crude trades around `92%` in RMB through smaller regional banks (`Zhejiang Chouzhou`, `Ping An`) and the closed-loop `ChuXin` domestic accounting pool.
  * India–Russia payments split between USD/UAE dirham (`AED`, counted as USD-pegged) and non-USD channels (`CNY`, `Reliance–Rosneft` RUB via HDFC–Gazprombank, `Nayara` UCO Bank INR, and `IOC` resuming `CNY` in October 2025).
  * Venezuela (`PDVSA`) diverged by asking for roughly `50%` of spot payments in 1:1 USD-pegged `USDT` ("shadow dollarization") after April 2024, before the January 2026 halt and return to USD-based contracts.
* **Unsanctioned corridors stayed anchored to USD (`0%` audited baseline):**
  * **Saudi Arabia:** Aramco's H1/Q3 2026 reports are strictly in USD and USD-pegged SAR; Riyadh did not draw on the 50bn RMB `SAMA–PBOC` swap (expired November 2026) and exited mBridge in September 2026.
  * **Brazil:** Petrobras's 2024–2025 SEC Form 20-F confirms USD functional currency and USD-indexed crude contracts.
  * **Iraq:** `SOMO` crude export proceeds flow in USD into the Federal Reserve Bank of New York `IRAQ2` account; Central Bank of Iraq yuan rules cover only private-sector goods imports from China.
  * Viral March 2026 blog claims (such as "41% of Saudi oil in yuan" or "60% of Iraq oil in yuan") are not backed by primary filings or wire agencies and are excluded.

Because no official dataset breaks down settlement currency cargo by cargo, all post-2022 estimates include a `±5%` sensitivity band (`Low`, `Baseline`, `High`) in `outputs/econometrics_sensitivity.csv`. Türkiye (`EPDK`) is conservatively assigned a `0%` non-USD share here since it does not report invoicing currencies and its impact on the global share is negligible (<1%); Türkiye's physical shift is tracked separately in Section 3.1.

| Series (2018-01 to 2026-02) | Pre Mean | Post Mean | OLS Shift (`post`, $p$) | Slope Change (`post_trend`, $p$) | $R^2$ / Adj. $\bar{R}^2$ | Chow $F$ (`2022-02`, $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global Petrodollar Volume (KBD) | 38,830.14 | 36,652.26 | +1,542.97 (0.0203) | +49.15 (0.0306) | 0.693 / 0.641 | 7.59 (0.0009) |
| Global Petroyuan Volume (KBD) | 63.62 | 2,705.74 | +918.83 (0.0018) | +80.57 (0.0000) | 0.945 / 0.935 | 124.77 (<0.0001) |
| Global Petroyuan Share (%) | 0.16% | 6.84% | +2.385 (0.0014) | +0.201 (0.0000) | 0.944 / 0.935 | 121.60 (<0.0001) |

*Note:* Petrodollar's `post` shift is positive even though its post-war mean is lower because the pre-war downward trend pulls the extrapolated baseline below post-war recovery levels. Across the `±5%` sensitivity band (`Low` to `High`), the Petroyuan share jump stays between `+1.962 pp` ($p = 0.004$) and `+3.469 pp` ($p < 0.001$), and its slope change between `+0.191` and `+0.208 pp/month` ($p < 0.001$). Max core `VIF` is `8.184` across all three series. Because settlement grew gradually from 2022 onward, the **49-month post-war average is `6.84%`**, while monthly readings reached **`~11%`** in late 2024 and early 2026.

![Global Petrodollar vs. Petroyuan crude oil import volumes](docs/images/petrodollar_vs_petroyuan_global.png)

![Global Petroyuan share of covered crude oil imports](docs/images/petroyuan_share_global.png)

![China crude oil import currency settlement split](docs/images/china_currency_settlement_share.png)

---

## 4. Limitations

* Settlement shares in `data/assumptions/` are milestone estimates derived from public reporting and corporate/central bank disclosures, not customs-reported invoicing data.
* The India `DGCIS` portal starts in April 2021, leaving only 10 pre-war months for India and the combined global zero-assumption series.
* Türkiye's `EPDK` reports do not publish payment currency breakdowns, so Türkiye is kept at `0%` non-USD in the settlement model as a conservative lower bound (making global non-USD estimates a floor).

---

## 5. Outputs & Quick Start

Running the pipeline populates `data/processed/` (including `oil_database.db` with 9 data tables) and writes these files to `outputs/`:
* **Reports & tables:** `econometrics_report.txt`, `econometrics_summary.csv`, `econometrics_sensitivity.csv`, `econometrics_zero_assumption_report.txt`, `econometrics_zero_assumption_summary.csv`, `econometrics_discount_mechanism.csv`.
* **Figures:** `petrodollar_vs_petroyuan_global.png`, `petroyuan_share_global.png`, `china_currency_settlement_share.png`, `india_russian_crude_settlement_share.png`, `zero_assumption_shares.png`, `china_russia_discount_vs_share.png`.

```bash
# Setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Add EIA_API_KEY

# Run pipeline
python main.py                   # Full ETL, SQLite load, tests, and plots
python main.py --sources epdk    # Refresh one source and rerun downstream steps
python main.py --skip-extract    # Reuse local raw/cached files (handles legacy Turkish headers)
python main.py --only-analysis   # Rerun econometric tests and plots only

# Run offline tests (35 unit & E2E tests)
pytest -v -W default
```

```text
ProjectOil/
├── main.py                  # Pipeline CLI
├── requirements.txt         # Python dependencies
├── data/
│   ├── assumptions/         # Settlement share CSVs and SOURCES.md
│   ├── raw/                 # Cached EPDK docs and GACC CSVs
│   └── processed/           # Cleaned KBD CSVs and oil_database.db
├── docs/images/             # Selected charts embedded in README
├── outputs/                 # Econometric reports (.txt/.csv) and PNG plots
├── src/
│   ├── config.py            # Dates, constants, file paths
│   ├── units.py             # Calendar-aware unit conversions (KG/Tonnes <-> KBD)
│   ├── transform.py         # Pure transform functions
│   ├── load.py              # SQLite loader
│   ├── econometrics.py      # Econometric tests (OLS, VIF, HAC, Chow)
│   ├── viz.py               # Matplotlib/Seaborn plots
│   └── extract/             # jodi, eia, epdk, dgcis, gacc
└── tests/                   # 35 unit and E2E tests
```
