# Empirical Dataset Manifest (`data/`)

All empirical benchmarks, examples, and real-data tests in `sfpanel-rs` run against two real public microdata sources committed in this directory (total size ~692 KB, well under the 3 MB repository cap).

## 1. `data/cms_hcris_fy2024_sth.csv`

- **Domain & Role:** Cross-sectional hospital **Cost Frontier** (`y = x'b + v + u`) with heteroskedastic inefficiency determinants (`rural`, `teaching`, `ownership`, `beds`) and state-level cluster-robust inference (`cluster_id`).
- **Primary Source:** Centers for Medicare & Medicaid Services (CMS), Healthcare Cost Report Information System (HCRIS) Hospital Provider Cost Report Public Use File (Form 2552-10), Short-Term Acute Care Hospitals (STH).
- **Vintage:** FY 2024 cost reporting period.
- **Dimensions:** `2,977` observations (hospitals) × `18` columns (zero missing values).
- **Size:** `461,270` bytes (`450` KiB).
- **SHA-256:** `610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3`
- **Key Columns:**
  - `provider_ccn`, `hospital_name`, `state`, `cluster_id`: Hospital identifiers and 55 state/territory cluster IDs.
  - `total_costs`: Total hospital operating costs (USD; mean `$360.4M`).
  - `discharges`, `ip_days`, `alos`, `outpatient_charges`: Inpatient and outpatient service volume outputs.
  - `beds`, `fte`, `salaries`, `wage_fte`: Bed capacity, full-time equivalent staff, total payroll, and average wage per FTE (`wage_fte`, mean `$96,861`).
  - `rural`, `teaching`, `ownership`, `control_code`: Institutional cost-inefficiency determinants (`42.4%` rural, `45.7%` teaching).
- **Empirical Frontier Specification:**
  $$\ln(\text{total\_costs}_i) = \beta_0 + \beta_1 \ln(\text{discharges}_i) + \beta_2 \ln(\text{outpatient\_charges}_i) + \beta_3 \ln(\text{beds}_i) + \beta_4 \ln(\text{wage\_fte}_i) + v_i + u_i$$
  with OLS residual skewness `+1.1864` (positive skewness consistent with cost inefficiency) and $R^2 = 0.8697$.

## 2. `data/chilean.csv`

- **Domain & Role:** Unbalanced **Production Panel Frontier** (`y = x'b + alpha_i + v - u`) exercising Pitt-Lee (1981) RE, Battese-Coelli (1992) time-varying decay, Greene (2005) True Fixed Effects via Chen-Schmidt-Wang (2014) CSN-MLE, Greene True Random Effects via Halton QMC SMLE, Kumbhakar-Lien-Hardaker (2014) 4-component persistent + transient inefficiency, and Karakaplan-Kutlu (2017) endogenous SFA.
- **Primary Source:** Chilean Annual National Industrial Survey (ENIA — *Encuesta Nacional Industrial Anual*, Instituto Nacional de Estadísticas de Chile), standard manufacturing plant production panel (food/manufacturing sample widely used in structural production function and SFA benchmarks, e.g., Levinsohn & Petrin 2003 / Kasahara & Rodríguez 2008 / `prodest`).
- **Vintage:** 1996–2006 annual plant-level panel (11 years).
- **Dimensions:** `2,544` plant-year observations across `497` plants (`406` multi-period plants with $T_i \ge 2$ accounting for `2,453` observations; `91` singleton plants with $T_i = 1$) × `8` columns (zero missing values).
- **Size:** `248,204` bytes (`242` KiB).
- **SHA-256:** `ba3db35eed094522dbdb55332f3bd2ec0299dc903e11773f545356e7582470de`
- **Key Columns:**
  - `idvar`: Unique plant identifier (`497` plants).
  - `timevar`: Survey year (`1996`–`2006`, unbalanced with gaps, $T_i \in [1, 11]$, median $T_i = 4$).
  - `Y`: Log value added / output.
  - `sX`: Log capital stock (state input).
  - `fX1`, `fX2`: Log skilled and unskilled labor inputs (free inputs).
  - `pX`: Log intermediate / electricity input (proxy input).
  - `inv`: Log capital investment (instrument candidate for Karakaplan-Kutlu 2017 endogenous SFA).
- **Empirical Feature:** Pooled OLS residuals exhibit positive skewness (`+0.3855`) driven by unobserved firm heterogeneity $\alpha_i$, whereas within-plant demeaned residuals exhibit negative skewness (`-0.2463`), directly illustrating the econometric necessity of separating firm heterogeneity from production inefficiency via Chen-Schmidt-Wang (2014) TFE, Greene TRE, and KLH (2014).
