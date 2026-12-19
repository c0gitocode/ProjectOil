# Alternative Currency Settlement Share Sources & Methodology

Because official customs authorities (`GACC`, `DGCIS`, `EPDK`, `JODI`, `EIA`) report merchandise trade values converted into USD rather than contract invoicing or settlement currency, ProjectOil separates its analysis into two pillars:

- **Pillar I (Zero-Assumption Physical Flows):** Uses strictly reported physical crude oil import quantities (`KBD`) and customs CIF unit values (`USD/bbl`) with zero currency-share assumptions.
- **Pillar II (Petrodollar vs. Petroyuan / Alternative Block):** Applies piecewise-constant, milestone-based settlement shares (`china_alt_currency_shares.csv` and `india_alt_currency_shares.csv`) calibrated against a 38-page multilingual forensic synthesis (232 cited sources, 2022–2026) covering central bank balance-of-payments reports, SEC/corporate filings, sanctions dossiers, forensic tanker/blockchain tracking, and tier-one wire reporting, bounded by a $\pm 5\%$ post-2022 sensitivity band (`BAND_START`).

## 1. Core Finding: The Bifurcated "Sanctions Wall" Architecture

Post-2022 de-dollarization in global crude oil did not produce a uniform "petroyuan revolution." Instead, Western primary and secondary financial sanctions split crude trade into two sharply distinct settlement regimes:

1. **Sanction-Forced Non-USD Corridors (`China–Russia`, `India–Russia`, `China–Iran / Venezuela / Malaysia–Indonesia STS`):** Alternative settlement (`CNY`, `RUB`, `RUB-INR`, and closed-loop RMB barter) became dominant—except where Venezuela pivoted spot flows to 1:1 USD-pegged Tether (`USDT`) in 2024–2025 ("digital shadow dollarization") before the January 2026 halt.
2. **Dollar-Anchored Unsanctioned Corridors (`China–Saudi Arabia`, `China–Brazil`, `China–Iraq`):** Despite swap-line announcements, CIPS expansion, and diplomatic summits, physical crude oil contracts remained overwhelmingly USD-settled (~98%–100%).

## 2. Classification Rule & Five Methodological Guardrails

- **Petrodollar / Dollar-Pegged Block:** Transactions settled in U.S. dollars, strictly USD-pegged fiat currencies (**UAE Dirham `AED`** pegged at 3.6725/USD, **Saudi Riyal `SAR`**, **Omani Rial `OMR`**), or 1:1 USD-backed stablecoins (**`USDT`**, used by Venezuela's `PDVSA` from Q2 2024 onward).
- **Petroyuan / Alternative Block:** Transactions settled in **Chinese Yuan (`CNY`/`RMB`)**, **Russian Ruble (`RUB`)**, or bilateral local-currency rails (`RUB-INR`, `MYR-CNY`), including closed-loop RMB accounting pools (`ChuXin`).

> **Lower-Bound Coverage Note:** Covered imports outside China and India—`JODI_OTHER`, the United States (`US`), and **Türkiye (`TR`)** (since `EPDK` publishes physical volumes without currency invoicing breakdowns)—are conservatively assigned a `0%` non-USD share.

### 4-Tier Source Reliability Hierarchy

1. **Tier 1 (Primary Official & Audited Filings):** Bank of Russia (`CBR`) BoP & Annual Reports, `PBOC`/`CIPS`, `SWIFT`, `IMF COFER`, `BIS`, `U.S. Treasury`/`OFAC`, `USCC`, `House Select Committee on the CCP`, `Saudi Aramco` interim reports, `Petrobras` SEC Form 20-F, `SAMA`, `CBI`, `BCB`.
2. **Tier 2 (Independent Analytics, Forensics & Wire Agencies):** Reuters, Bloomberg, WSJ, FT, Argus Media, Lloyd's List, Kpler, Vortexa, Windward, CREA, TRM Labs, Elliptic, BOFIT, OeNB, Bruegel, Carnegie Endowment, Columbia CGEP, CFR, OSW, AidData, IMK.
3. **Tier 3 (Regional Press & Semi-Official Statements):** Used strictly for local regulatory context (e.g., *Baghdad Today*, *Economic Times*, *Business Standard*, *The Initium*, *Izvestia*, *SberPro*) and cross-checked against Tier 1–2 evidence.
4. **Tier 4 (Excluded Disinformation):** Chinese self-media (*zi-meiti*: `Sohu`, `163.com`, `Toutiao`), crypto portals (`Binance Square`, `BingX`, `Bitcoin.com`), and unverified blogs.

### Five Methodological Guardrails

1. **Pricing vs. Settlement vs. Shadow Dollarization:** USD-priced cargoes settled in `CNY`/`RUB` (e.g., Oct 2025 Indian Oil Corp cargoes adhering to the G7 price cap) count in the Alternative Block; conversely, 1:1 USD-pegged `AED` and `USDT` remain in the Petrodollar Block.
2. **Denominator Separation in Russian Data:** Total goods/services exports (`CBR Q1 2026 BoP`: `62% RUB`, `25% Friendly`, `13% Unfriendly`), Asian exports (`Bloomberg/CBR Nov 2026`: `69% RUB` after June 2024 MOEX/VTB Shanghai sanctions), and **crude oil & petroleum products specifically** (`Russian Ministry of Energy Sep 2025`: `67% CNY + 24% RUB = 91%`, `5% USD`, `1% EUR`) are never conflated.
3. **Swap Signature vs. Actual Drawdown:** Signed swap lines (`SAMA–PBOC` 50bn RMB, `BCB–PBOC` 190bn RMB) are never treated as crude settlement proof. Carnegie (Jul 2026) documents zero drawdown on the Saudi swap (which expired unrenewed in Nov 2026), and Saudi Arabia exited Project mBridge in Sep 2026.
4. **Import vs. Export Distinction:** The Central Bank of Iraq's Feb 2023 and Feb 2026 yuan rules cover solely **private-sector Iraqi goods imports from China**—never `SOMO` crude exports. Similarly, Brazil's Aug 2023 `BRL-CNY` transaction was Eldorado wood pulp, not Petrobras crude.
5. **Exclusion of March–May 2026 Tier-4 Viral Claims:** Viral claims alleging `"41%–45% of Saudi/Middle East oil in yuan"`, `"60% of Iraq oil in yuan"`, and `"45% of Brazil soy in yuan"` are explicitly rejected as Tier-4 citation laundering contradicted by Aramco 2026 H1/Q3 reports, Petrobras Form 20-F, and USCC (Nov 2026).

---

## 3. Corridor-by-Corridor Calibration Notes

### China (`china_alt_currency_shares.csv`)

- **Russia (`russia`: `0.00` pre-war → `0.94` by Jul 2025):**
  - Pre-2022 Russian exports were ~80% USD/EUR. First CNY ESPO option appeared in May 2022; full-year 2022 Russian oil averaged ~15% RUB/CNY vs. 85% USD/EUR. Following the Dec 2022 EU maritime ban / \$60 cap and CNPC long-term ESPO contracts, non-USD crude settlement jumped to `0.75–0.88` in 2023. After US EO 14114 (Dec 2023) and June 2024 MOEX/VTB Shanghai secondary sanctions pushed Chinese banks to tighten compliance, Russia pivoted from yuan-heavy toward a hybrid `CNY + RUB` model (Russian MinEnergy Sep 2025: `67% CNY + 24% RUB = 91%`, `5% USD`, `1% EUR`; `0.94` by Jul 2025 as Asian export receipts hit `60%–69% RUB` alongside legacy ESPO CNY contracts).
- **Iran (`iran`: `0.18` pre-2022 → `0.92` by 2024):**
  - Separated from Venezuela due to divergent 2024–2026 settlement mechanics. Secondary literature (Naderi & Maleki 2024) places RMB settlement at ~18% in 2018 and ~92% by 2024. Forensic leaks (`TRM Labs`, Nov 2026, ~205,000 leaked Iranian trade docs) document migration away from ICBC (`11 → 0` accounts) toward regional banks (`Zhejiang Chouzhou Commercial Bank` ~240 accounts, `Ping An Bank` surging `2% → ~30%`), alongside the `ChuXin` closed-loop domestic RMB accounting pool (~USD 8.4bn in 2024; `WSJ`/`Reuters`). The remaining ~8% reflects illicit USD correspondent clearing noted by U.S. Treasury.
- **Venezuela (`venezuela`: `0.15` pre-2022 → `0.75` Oct 2023 → `0.50` Apr 2024 → `0.05` Jan 2026):**
  - Pre-2024 flows combined Shandong teapot RMB payments, China Development Bank (`CDB`) debt-for-oil physical offset barrels, and PetroChina's Oct 2023 1m bbl `e-CNY` SHPGX trade. Following the April 2024 expiration of US General License 44, `PDVSA` shifted ~50% of spot crude sales to **1:1 USD-pegged Tether (`USDT`)** (classified under Petrodollar as shadow dollarization, lowering `alt_share` to `0.50`). Following December 2025 tanker seizures, the Jan 3, 2026 U.S. operation, and new OFAC licenses (`50C`/`49B`), China's shadow Venezuelan line halted and PDVSA contracts re-integrated into the USD system (`0.05`).
- **Malaysia (`malaysia`: `0.00` → `0.65` in 2024 → `0.55` in Jul 2025) & Indonesia (`indonesia`: `0.00` → `0.35` Jul 2024 → `0.65` Jul 2025):**
  - Official GACC "Malaysian" crude imports reached ~1.3 mbd in 2025 against Malaysia's ~0.535 mbd domestic production; Kpler tracks ~89% of China's Iranian-origin crude moving via ship-to-ship (`STS`) transfers off eastern Malaysia. After Malaysia tightened east-coast STS enforcement in July 2025 (`MMEA` / *Lloyd's List*), shadow transfers shifted to Indonesian waters (`Riau` / `Batam–Kabil`), driving a +USD 6.65bn surge in Indonesian-labeled crude imports to China (~291 kbd). Note: Indonesia and Malaysia are also excluded from China's unsanctioned benchmark unit-price basket in [`src/transform.py`](../../src/transform.py).
- **Saudi Arabia (`saudi`: `0.00`), Brazil (`brazil`: `0.00`), Iraq (`iraq`: `0.00`):**
  - **Saudi Arabia:** Aramco's H1 & Q3 2026 interim filings report revenues, dividends, and USD 4bn Feb 2026 bond issuances strictly in USD/SAR-pegged terms; zero drawdown occurred on the expired Nov 2023 `SAMA–PBOC` 50bn RMB swap, and Riyadh exited Project mBridge in Sep 2026.
  - **Brazil:** Petrobras's 2024–2025 SEC Form 20-F confirms USD functional currency and USD-indexed crude contracts. `USCC` (Nov 2026) documents ~0% RMB share even in Brazilian agriculture exports despite the May 2025 190bn RMB swap renewal.
  - **Iraq:** `SOMO` crude export proceeds deposit strictly in USD into the FRBNY `IRAQ2` account for sovereign creditor immunity. Small oil-for-infrastructure escrow barrels (~100–150 kbd, ~3%–4% of exports) remain USD-priced.
  - *Note:* Any unobserved bilateral pilot flows are captured by the $\pm 5\%$ post-2022 sensitivity band.
- **UAE (`uae`: `0.00` → `0.03`) & Oman (`oman`: `0.00` → `0.02`):**
  - GCC currencies remain USD-pegged (`AED`, `OMR`). UAE receives a conservative `0.02–0.03` reflecting PBOC–CBUAE swap capacity, SHPGX pilot trades, and First Abu Dhabi Bank joining `CIPS` directly in 2025; Oman receives `0.02` for minor Shanghai `INE` spot/hedging deliveries.

### India (`india_alt_currency_shares.csv`)

- **Russia (`russia`: `0.00` pre-war → `0.05` Apr 2022 → `0.10` Jan 2023 → `0.25` Jun 2023 → `0.12` Oct 2023 → `0.35` May 2024 → `0.55` Sep 2025):**
  - Captures India's multi-currency mosaic: early USD/G7-cap cargoes (`2022`), rapid shift to USD-pegged **`AED`** via Dubai traders (`2023 Q1`, counted as Petrodollar), first `CNY` payments by `IOC` and private refiners (`Jun 2023`), New Delhi's political pause holding up 7 cargoes and 6 `Sokol` tankers (`Oct 2023`), `Reliance–Rosneft` direct **`RUB`** settlement via HDFC–Gazprombank (`May 2024`, expanded Dec 2024 to 500 kbd 10-yr deal), `UCO Bank` rupee clearing for sanctioned `Nayara Energy` (`Sep 2025`), and `IOC`'s return to `CNY` settlement (`Oct 2025`). Note: Sberbank's Sep 2026 `"96% RUB-INR"` claim covers direct bilateral banking rails and likely excludes third-country Dubai `AED`/`USD` cargo legs, so `0.55` is maintained conservatively.

---

## 4. Primary References (Tier 1 & Tier 2)

1. **Bank of Russia (CBR).** *Annual Report for 2024* & *Annual Report for 2025*; *Balance of Payments Q1 2026* (`bp_26-1e.pdf`). https://www.cbr.ru/collection/collection/file/64570/bp_26-1e.pdf
2. **Russian Ministry of Energy / Izvestia & Neftegaz.ru.** *2050 Energy Strategy Presentation — Crude & Product Settlement Breakdown* (Sep 2025). https://neftegaz.ru/news/finance/900065-dolya-dollara-v-raschetakh-za-rossiyskuyu-neft-opustilas-do-5/
3. **Saudi Aramco.** *H1 2026 & Q3 2026 Interim Financial Reports* (2026). https://www.aramco.com/-/media/publications/corporate-reports/reports-and-presentations/2026/q3/saudi-aramco-q3-2026-interim-report-english.pdf
4. **Petróleo Brasileiro S.A. (Petrobras).** *Annual Report Form 20-F (FY 2024 & FY 2025)*, U.S. SEC. https://www.sec.gov/Archives/edgar/data/1119639/000129281426002168/pbrform20f_2025.htm
5. **U.S. House Select Committee on the CCP.** *Crude Intentions* (2025). https://chinaselectcommittee.house.gov/sites/evo-subsites/selectcommitteeontheccp.house.gov/files/evo-media-document/crude-intentions_final.pdf
6. **U.S.-China Economic and Security Review Commission (USCC).** *China-Venezuela Fact Sheet* (Jan 2026) & *Chapter 6: China's Bid to Reshape Global Commodities Markets* (Nov 2026). https://www.uscc.gov/sites/default/files/2026-11/Chapter_6--The_Price_of_Everything_Chinas_Bid_to_Reshape_Global_Commodities_Markets.pdf
7. **Carnegie Endowment for International Peace.** *The Hormuz Conflict and the Limits of Renminbi Internationalization* (Jul 2026) & *The Channels of China's Currency Promotion in Gulf Markets* (Jul 2026). https://carnegieendowment.org/research/2026/06/renminbi-internationalization-hormuz-iran-war-limits
8. **Bruegel.** *How Far Has China Got in Building an Alternative Monetary System?* (Dec 2026, WP 36/2026). https://www.bruegel.org/sites/default/files/2026-12/WP%2036%202026_0.pdf
9. **TRM Labs.** *Leaked Documents Shed Light on the Banking Behind Iran-China Trade* (Nov 2026). https://www.trmlabs.com/resources/blog/leaked-documents-shed-light-on-the-banking-behind-iran-china-trade
10. **Elliptic.** *The A7 Leaks: The Role of Crypto in Russian Sanctions Evasion* (2026). https://www.elliptic.co/insights/the-a7-leaks-the-role-of-crypto-in-russian-sanctions-evasion-and-election-interference/
11. **BOFIT (Bank of Finland) & OeNB (Oesterreichische Nationalbank).** *Sanctions Push CBR to Adjust Its Ruble Exchange Rate Policy* (2024) & *Dedollarization Efforts* (Q3 2023).
12. **Columbia University Center on Global Energy Policy (CGEP).** *Q&A: China-Russia Energy Relations* (Feb 2023) & *US Action Threatens Venezuela-China Oil Flows* (2026).
13. **Forbes Middle East.** *China's Push to Expand the Yuan's Role in Gulf Trade* (Dec 1, 2026). https://forbesmiddleeast.com/industry/economy/chinas-push-to-expand-the-yuans-role-in-gulf-trade-1
14. **Reuters, Bloomberg, WSJ, Lloyd's List, Kpler & Economic Times.** Reporting on `MOEX`/`VTB` sanctions, `ChuXin` closed-loop clearing, Malaysia/Indonesia `STS` shifts, `Reliance–Rosneft` RUB contract, `Nayara` UCO Bank INR channel, and `IOC` CNY resumption (2022–2026).
15. **IMK / Macroeconomic Policy Institute & AidData.** *Central in Production, Peripheral in Money?* (Oct 2026) & *China's Oil-Backed Lending in Venezuela* (2025).
