# Alternative Currency Settlement Share Sources & Methodology

Because official customs authorities (`GACC`, `DGCIS`, `EPDK`, `JODI`, `EIA`) report merchandise trade values converted into USD rather than contract invoicing or settlement currency, ProjectOil separates its analysis into two pillars:

- **Pillar I (Zero-Assumption Physical Flows):** Uses strictly reported physical crude oil import quantities (`KBD`) and customs CIF unit values (`USD/bbl`) with zero currency-share assumptions.
- **Pillar II (Petrodollar vs. Petroyuan Block):** Applies piecewise-constant, milestone-based alternative-currency settlement shares (`china_alt_currency_shares.csv` and `india_alt_currency_shares.csv`) derived from central bank reports, policy research institutes, market intelligence providers, and energy-trade reporting, surrounded by a $\pm 5\%$ sensitivity band starting February 2022 (`BAND_START`).

## 1. Classification Rule

- **Petrodollar Block (`USD / USD-Pegged`):** Transactions settled in U.S. dollars or strictly USD-pegged currencies—most notably the **UAE Dirham (`AED`, pegged at 3.6725 AED/USD)** and the **Omani Rial (`OMR`)**.
- **Petroyuan / Alternative Block (`Non-USD, Non-Pegged`):** Transactions settled in **Chinese Yuan (`CNY`/`RMB`)**, **Russian Ruble (`RUB`)**, or bilateral local-currency rails (`RUB-INR`, `BRL-CNY`, `MYR-CNY`).

> **Note on Conservative Lower-Bound Coverage:** Covered crude imports outside China and India—specifically `JODI_OTHER` (balanced basket of reporting economies), the United States (`US`), and **Türkiye (`TR`)**—are conservatively assigned a `0%` non-USD settlement share because `EPDK` reports physical crude import volumes without a currency invoicing breakdown. Global Petroyuan estimates therefore represent a lower-bound measure of non-USD crude settlement across the covered market.

## 2. Country-by-Country Institutional Documentation

### China (`china_alt_currency_shares.csv`)

- **Russia (`russia`: `0.00` pre-war → `0.95` by 2025):**
  - Pre-2022 crude trade was overwhelmingly invoiced and settled in USD/EUR. Following the February 2022 SWIFT exclusions, official Russian and Chinese disclosures documented rapid migration to RUB and CNY across energy contracts (over 80% of bilateral trade by mid-2023, approaching ~92%–95% of Asian non-USD export receipts by 2024–2025).
  - Sources: Bank of Russia Annual Report for 2025 (`cbr.ru`); MERICS *China-Russia Dashboard*; Columbia University Center on Global Energy Policy (CGEP), *Q&A: China-Russia Energy Relations One Year after the Invasion of Ukraine* (Feb 2023); Reuters / Intellinews reporting on Bank of Russia export receipt breakdowns (2023–2025).
- **Iran & Venezuela (`iran_venezuela`: `0.15` pre-2022 → `0.95` by 2025):**
  - China launched RMB-denominated Shanghai INE crude futures in March 2018 alongside renewed U.S. sanctions on Iran and Venezuela. Post-2022, U.S. Treasury assessments note that Chinese payments for Iranian crude are settled "primarily" in RMB through smaller regional banks insulated from USD clearing; independent Shandong ("teapot") refiners similarly settle sanctioned Venezuelan barrels outside the USD system.
  - Sources: U.S. Department of the Treasury; Carnegie Endowment for International Peace, *The Hormuz Conflict and the Limits of Renminbi Internationalization* (Jul 2026); Kpler crude tracking analyses (2023–2026); Columbia University CGEP (2023).
- **Malaysia (`malaysia`: `0.00` pre-2022 → `0.70` by 2025):**
  - Official GACC imports recorded as "Malaysian" crude (~1.3 mbd in 2025) significantly exceed Malaysia's total domestic crude production (~0.54 mbd), reflecting ship-to-ship (STS) transshipment and re-labeling of Iranian and Venezuelan barrels settled primarily in RMB. In parallel, China-Malaysia bilateral local-currency settlement (`MYR-RMB`) exceeded 25% of trade payments by late 2025.
  - Sources: Columbia University CGEP / Kpler STS tracking (2024–2026); Carnegie Endowment for International Peace (Jul 2026); Reuters (2023).
- **Indonesia (`indonesia`: `0.00` pre-2022 → `0.20` by 2025):**
  - Combines the PBoC–Bank Indonesia Local Currency Settlement (`LCS`) / Transaction framework with a documented 2024–2025 surge in Indonesian-labeled STS crude flows entering China (from under 3 kbd to ~291 kbd).
  - Sources: Columbia University CGEP / Kpler (Mar 2026).
- **Brazil (`brazil`: `0.00` pre-2023 → `0.15` by May 2025):**
  - Following the March 2023 China-Brazil local-currency trade agreement and ICBC RMB clearing bank launch in Brazil, both central banks signed a five-year BRL 157 billion (~USD 28 billion) currency swap agreement in May 2025. Non-USD settlement is modeled conservatively as a gradual ramp rather than a full switch of USD-priced Atlantic crude contracts.
  - Sources: Banco Central do Brasil (May 2025); Carnegie Endowment for International Peace (Jul 2026); Reuters (Apr 2023).
- **Saudi Arabia & UAE (`saudi`: `0.00` → `0.02`; `uae`: `0.00` → `0.05`):**
  - Despite the PBoC–SAMA RMB 50 billion swap line (Nov 2023) and pilot RMB energy transactions in the UAE, Gulf currencies remain pegged to the USD and term crude contracts remain overwhelmingly USD-denominated. Carnegie Endowment (Jul 2026), citing PBoC statistics, notes that RMB-settled goods trade across all six GCC countries represented under 10% of bilateral goods trade in 2024 (concentrated in the UAE and Qatar).
  - Sources: S&P Global, *Saudi-China ties and renminbi-based oil trade* (Aug 2024); Carnegie Endowment for International Peace (Jul 2026).
- **Oman & Iraq (`oman`: `0.00` → `0.02`; `iraq`: `0.00`):**
  - DME Oman crude is priced and settled in USD, with only marginal RMB spot hedging/settlement reported by Chinese buyers. Iraqi SOMO crude exports are settled strictly in USD via Federal Reserve Bank of New York accounts.
  - Sources: U.S.-China Economic and Security Review Commission (USCC), *China's Bid to Reshape Global Commodities Markets* (Nov 2026).

### India (`india_alt_currency_shares.csv`)

- **Russia (`russia`: `0.00` pre-2022 → `0.35` by Oct 2025):**
  - Post-invasion Indian purchases of discounted Russian crude initially split across USD, USD-pegged **UAE Dirham (`AED`, classified under Petrodollar)**, RUB, and CNY. State-owned Indian Oil Corp (IOC) began paying in CNY in mid-2023 before New Delhi pushed back in October 2023 amid bilateral border tensions (`0.24` → `0.14`). Private refiners continued using CNY, direct `RUB-INR` banking channels expanded via Sberbank/VTB in 2024–2025, and in October 2025 Reuters reported Russian traders asking state refiners to resume direct yuan settlement as IOC completed renewed CNY cargoes.
  - Sources: Reuters (Jul 2023, Oct 17 2023, Oct 7–8 2025); S&P Global Commodity Insights (Nov 2023).

## 3. Primary References

1. **Bank of Russia (CBR).** *Annual Report for 2025* (Sep 2026). https://www.cbr.ru/collection/collection/file/59814/ar_2025_e.pdf
2. **MERICS (Mercator Institute for China Studies).** *China-Russia Dashboard: A Special Relationship in Facts and Figures.* https://merics.org/en/china-russia-dashboard-facts-and-figures-special-relationship
3. **Downs, E. / Columbia University Center on Global Energy Policy (CGEP).** *Q&A: China-Russia Energy Relations One Year after the Invasion of Ukraine* (Feb 2023) & *Energy Security Briefs* (2026). https://www.energypolicy.columbia.edu/qa-china-russia-energy-relations-one-year-after-the-invasion-of-ukraine/
4. **Carnegie Endowment for International Peace.** *The Hormuz Conflict and the Limits of Renminbi Internationalization* (Jul 2026). https://carnegieendowment.org/research/2026/06/renminbi-internationalization-hormuz-iran-war-limits
5. **U.S.-China Economic and Security Review Commission (USCC).** *Chapter 6: China's Bid to Reshape Global Commodities Markets* (Nov 2026). https://www.uscc.gov/sites/default/files/2026-11/Chapter_6--The_Price_of_Everything_Chinas_Bid_to_Reshape_Global_Commodities_Markets.pdf
6. **S&P Global.** *Saudi-China ties and renminbi-based oil trade* (Aug 2024). https://www.spglobal.com/en/research-insights/special-reports/saudi-china-ties-and-renminbi-based-oil-trade
7. **Kpler / Materia Rinnovabile (citing Columbia CGEP).** *China, Iranian oil (and Venezuelan oil)* (Mar 2026). https://www.renewablematter.eu/en/china-iranian-oil-and-venezuelan-oil
8. **Banco Central do Brasil (BCB) / Agência Brasil.** *Brazilian and Chinese central banks sign currency swap deal* (May 2025). https://agenciabrasil.ebc.com.br/en/economia/noticia/2025-05/brazilian-and-chinese-central-banks-sign-currency-swap-deal
9. **Reuters.** *Indian refiners pay in yuan for Russian oil* (Jul 2023); *As India frowns on paying for Russian oil with yuan* (Oct 2023); *Russian oil traders demand payment from India in yuan* (Oct 2025).
10. **U.S. Department of the Treasury.** Statements and advisories regarding RMB-settled Iranian petroleum transactions (summarized in Carnegie Endowment, Jul 2026).
