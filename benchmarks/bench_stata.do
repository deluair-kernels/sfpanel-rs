* Same-host StataNow 19.5 SE SFA benchmark & parity verification script.
* Runs 7+ timed iterations (compute-only via `timer on`) on:
*   1. Real CMS FY 2024 HCRIS Hospital Cost Frontier (Exponential, N = 2,977)
*   2. Real CMS FY 2024 HCRIS Hospital Cost Frontier (Exponential + uhet, N = 2,977)
*   3. Real Chilean Manufacturing Plant Panel (Pitt-Lee 1981 TN via xtfrontier, ti, N = 2,544)
*   4. Large-Scale 100,000-Row Hospital Cost Frontier (Exponential, N = 100,000)
*
* Invoked by benchmarks/run_benchmarks.py with arguments:
*   args: 1 = path to scale_100k.csv, 2 = n_runs (default 7), 3 = out_csv_path

clear all
set more off
set type double

local scale_csv "`1'"
local n_runs = real("`2'")
if missing(`n_runs') local n_runs = 7
local out_path "`3'"

file open fh using "`out_path'", write replace
file write fh "workload,run,compute_ms,log_lik,b0,b1,b2,b3,b4,p5,p6,p7" _n

* --- 1. CMS FY 2024 Hospital Cost Frontier (Exponential, N = 2,977) ---
import delimited "data/cms_hcris_fy2024_sth.csv", clear
gen double ln_cost = ln(total_costs)
gen double ln_disch = ln(discharges)
gen double ln_op = ln(outpatient_charges)
gen double ln_beds = ln(beds)
gen double ln_wage = ln(wage_fte)

* Warmup
quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential)
forvalues r = 1/`n_runs' {
    timer clear 1
    timer on 1
    quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential)
    timer off 1
    quietly timer list 1
    local ms = r(t1) * 1000
    matrix b = e(b)
    file write fh "cms_exp,`r'," %12.4f (`ms') "," %22.15f (e(ll)) "," ///
        %18.12f (b[1,5]) "," %18.12f (b[1,1]) "," %18.12f (b[1,2]) "," ///
        %18.12f (b[1,3]) "," %18.12f (b[1,4]) "," %18.12f (b[1,7]) "," %18.12f (b[1,6]) ",0" _n
}

* Also record exact OIM, OPG, Robust, Cluster SEs for parity check
foreach v in oim opg robust {
    quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential) vce(`v')
    matrix V = e(V)
    file write fh "cms_exp_se_`v',0,0," %22.15f (e(ll)) "," ///
        %18.12f (sqrt(V[5,5])) "," %18.12f (sqrt(V[1,1])) "," %18.12f (sqrt(V[2,2])) "," ///
        %18.12f (sqrt(V[3,3])) "," %18.12f (sqrt(V[4,4])) "," %18.12f (sqrt(V[7,7])) "," %18.12f (sqrt(V[6,6])) ",0" _n
}
quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential) vce(cluster cluster_id)
matrix V = e(V)
file write fh "cms_exp_se_cluster,0,0," %22.15f (e(ll)) "," ///
    %18.12f (sqrt(V[5,5])) "," %18.12f (sqrt(V[1,1])) "," %18.12f (sqrt(V[2,2])) "," ///
    %18.12f (sqrt(V[3,3])) "," %18.12f (sqrt(V[4,4])) "," %18.12f (sqrt(V[7,7])) "," %18.12f (sqrt(V[6,6])) ",0" _n

* --- 2. CMS FY 2024 Hospital Cost Frontier (Exponential + uhet(rural teaching)) ---
quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential) uhet(rural teaching)
forvalues r = 1/`n_runs' {
    timer clear 1
    timer on 1
    quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential) uhet(rural teaching)
    timer off 1
    quietly timer list 1
    local ms = r(t1) * 1000
    matrix b = e(b)
    file write fh "cms_exp_uhet,`r'," %12.4f (`ms') "," %22.15f (e(ll)) "," ///
        %18.12f (b[1,5]) "," %18.12f (b[1,1]) "," %18.12f (b[1,2]) "," ///
        %18.12f (b[1,3]) "," %18.12f (b[1,4]) "," %18.12f (b[1,9]) "," %18.12f (b[1,7]) "," %18.12f (b[1,8]) _n
}

* --- 3. Chilean Manufacturing Plant Panel (Pitt-Lee 1981 TN via xtfrontier, ti, N = 2,544) ---
import delimited "data/chilean.csv", clear
xtset idvar timevar
quietly xtfrontier y sx fx1 fx2 px, ti
forvalues r = 1/`n_runs' {
    timer clear 1
    timer on 1
    quietly xtfrontier y sx fx1 fx2 px, ti
    timer off 1
    quietly timer list 1
    local ms = r(t1) * 1000
    matrix b = e(b)
    local s2 = exp(b[1,6])
    local g = invlogit(b[1,7])
    local tau_u = ln(`s2' * `g')
    local tau_v = ln(`s2' * (1 - `g'))
    file write fh "chilean_pl_tn,`r'," %12.4f (`ms') "," %22.15f (e(ll)) "," ///
        %18.12f (b[1,5]) "," %18.12f (b[1,1]) "," %18.12f (b[1,2]) "," ///
        %18.12f (b[1,3]) "," %18.12f (b[1,4]) "," %18.12f (`tau_u') "," %18.12f (`tau_v') "," %18.12f (b[1,8]) _n
}

* --- 4. Large-Scale 100,000-Row Hospital Cost Frontier (Exponential, N = 100,000) ---
if "`scale_csv'" != "" & "`scale_csv'" != "none" {
    import delimited "`scale_csv'", clear
    quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential)
    forvalues r = 1/`n_runs' {
        timer clear 1
        timer on 1
        quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential)
        timer off 1
        quietly timer list 1
        local ms = r(t1) * 1000
        matrix b = e(b)
        file write fh "scale_cms_100k,`r'," %12.4f (`ms') "," %22.15f (e(ll)) "," ///
            %18.12f (b[1,5]) "," %18.12f (b[1,1]) "," %18.12f (b[1,2]) "," ///
            %18.12f (b[1,3]) "," %18.12f (b[1,4]) "," %18.12f (b[1,7]) "," %18.12f (b[1,6]) ",0" _n
    }
}

file close fh
